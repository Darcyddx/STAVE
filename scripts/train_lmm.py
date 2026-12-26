import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stave.data.lmm import build
from stave.lmm import LMM, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["llava", "idefics2"])
    p.add_argument("--task", required=True, choices=["vqav2", "okvqa", "coco"])
    p.add_argument("--annotations", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-path", default=None)
    p.add_argument("--cache-dir", default=None)
    a = p.parse_args()
    cfg = json.loads((ROOT / "configs" / "lmm.json").read_text())
    run = dict(cfg["common"], **cfg[a.model][a.task])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = run.get("keep_sources_in_memory", True)
    cache_dir = a.cache_dir or (None if keep else str(out / "cache"))
    rows = build(a.task, a.annotations)["train"]
    model = LMM(a.model, a.task, a.image_root, model_path=a.model_path, dtype=run["dtype"], cache_dir=cache_dir,
                keep_sources_in_memory=keep)
    (out / "config.json").write_text(json.dumps(dict(model=a.model, task=a.task, seed=a.seed, **run), indent=2))
    train(model, rows, out, lr=run["lr"], shots=run["shots"], epochs=run["epochs"], batch_pairs=run["batch_pairs"],
          weight_decay=run["weight_decay"], seed=a.seed)


if __name__ == "__main__":
    main()
