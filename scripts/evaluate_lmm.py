import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stave.core import load_vectors
from stave.data.lmm import build
from stave.lmm import LMM, evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--epoch", type=int, default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--jar", default=None)
    a = p.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    epoch = a.epoch or cfg["epochs"]
    W = load_vectors(run / "epochs" / f"epoch-{epoch}.pt")[0]
    rows = build(cfg["task"], a.annotations)["evaluation"]
    model = LMM(cfg["model"], cfg["task"], a.image_root, model_path=a.model_path, dtype=cfg["dtype"])
    out = run / "eval" / f"epoch-{epoch}"
    result = evaluate(model, rows, W, output=out / "predictions.jsonl", jar=a.jar, beams=cfg["beams"])
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(model=cfg["model"], task=cfg["task"], epoch=epoch, score=result["score"])), flush=True)


if __name__ == "__main__":
    main()
