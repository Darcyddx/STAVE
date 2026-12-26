import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stave import llm, llm_chat
from stave.core import save_vectors
from stave.tasks import TASKS, load_split, make_task


def run_base(a, tasks, out):
    cfg = json.loads((ROOT / "configs" / "llm.json").read_text())
    model, tokenizer = llm.load_backbone(a.model, a.model_path)
    for name in tasks:
        hp = cfg[a.model][name]
        task = make_task(name, tokenizer, a.data_root)
        train_set, dev_set, test_set = load_split(a.model, name, task)
        llm.seed_everything(a.seed)
        res = llm.train(model, tokenizer, task, train_set, dev_set, lr=hp["lr"], steps=hp["steps"], K=hp["K"],
                           context_lr_scale=hp["context_lr_scale"], weight_decay=hp["weight_decay"],
                           init_std=hp["init_std"], eval_every=hp["eval_every"], seed=a.seed)
        test = llm.score(model, tokenizer, task, test_set, res["W"])
        write(out, a, name, hp, res, len(train_set), len(dev_set), len(test_set), test["acc"],
              dict(test_preds=test["preds"]))


def run_chat(a, tasks, out):
    cfg = json.loads((ROOT / "configs" / "llm_chat.json").read_text())
    common = cfg["common"]
    model, tokenizer, eos_ids = llm_chat.load_backbone(a.model, a.model_path)
    for name in tasks:
        hp = dict({k: common[k] for k in ("steps", "K", "weight_decay", "eval_every")}, **cfg[a.model][name])
        task = make_task(name, tokenizer, a.data_root)
        train_set, dev_set, test_set = load_split(a.model, name, task)
        if any(len(e.demo_inputs) != hp["num_demos"] for e in train_set):
            raise ValueError(f"split of {name} does not have {hp['num_demos']} demos per training example")
        prompt = llm_chat.ChatPrompt(tokenizer, llm_chat.system_prompt(cfg["instructions"][name],
                                                                             common["format_instruction"]))
        llm.seed_everything(a.seed)
        res = llm_chat.train(model, tokenizer, prompt, train_set, dev_set, lr=hp["lr"], steps=hp["steps"], K=hp["K"],
                                context_lr_scale=hp["context_lr_scale"], weight_decay=hp["weight_decay"],
                                eval_every=hp["eval_every"], seed=a.seed)
        test = llm_chat.evaluate(model, tokenizer, prompt, task, name, test_set, res["W"], eos_ids,
                                    max_new_tokens=common["max_new_tokens"])
        write(out, a, name, hp, res, len(train_set), len(dev_set), len(test_set), test["acc"],
              dict(system_prompt=prompt.system, test_outputs=test["outputs"], test_correct=test["correct"]))


def write(out, a, name, hp, res, n_train, n_dev, n_test, acc, extra):
    record = dict(model=a.model, task=name, seed=a.seed, config=hp, n_train=n_train, n_dev=n_dev, n_test=n_test,
                  best_step=res["best_step"], best_dev_ce=res["best_dev_ce"], test_acc=acc, **extra,
                  history=res["history"], train_seconds=res["seconds"])
    (out / name).mkdir(parents=True, exist_ok=True)
    save_vectors(out / name / "vectors.pt", res["W"], model=a.model, task=name, seed=a.seed)
    (out / name / "record.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(dict(task=name, test_acc=acc, best_step=res["best_step"])), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(llm.BACKBONES) + list(llm_chat.BACKBONES))
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", default="all")
    p.add_argument("--model-path", default=None)
    a = p.parse_args()
    tasks = TASKS if a.tasks == "all" else a.tasks.split(",")
    out = Path(a.out) / a.model
    llm.seed_everything(a.seed)
    (run_chat if a.model in llm_chat.BACKBONES else run_base)(a, tasks, out)
    rows = [json.loads((out / t / "record.json").read_text()) for t in TASKS if (out / t / "record.json").exists()]
    weighted = 100 * sum(r["test_acc"] * r["n_test"] for r in rows) / sum(r["n_test"] for r in rows)
    (out / "summary.json").write_text(json.dumps(dict(model=a.model, seed=a.seed, tasks=len(rows),
                                                      accuracy=weighted), indent=1))
    print(json.dumps(dict(model=a.model, accuracy=weighted, tasks=len(rows))), flush=True)


if __name__ == "__main__":
    main()
