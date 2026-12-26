import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

SPLITS = Path(__file__).resolve().parents[2] / "splits" / "lmm"
VQAV2_FILES = {
    "train": ("v2_Questions_Train_mscoco.zip", "v2_Annotations_Train_mscoco.zip", 443757),
    "val": ("v2_Questions_Val_mscoco.zip", "v2_Annotations_Val_mscoco.zip", 214354),
}
OKVQA_FILES = {
    "train": ("OpenEnded_mscoco_train2014_questions.json", "mscoco_train2014_annotations.json", 9009),
    "val": ("OpenEnded_mscoco_val2014_questions.json", "mscoco_val2014_annotations.json", 5046),
}
KARPATHY_COUNTS = dict(train=82783, restval=30504, val=5000, test=5000)
DATA_SEED = 3407


def _load_json(path):
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith(".json"))
            return json.loads(z.read(name))
    return json.loads(path.read_text())


def _vqa_records(questions, annotations, split):
    ann = {x["question_id"]: x for x in annotations["annotations"]}
    rows = []
    for q in questions["questions"]:
        a = ann[q["question_id"]]
        answers = [v["answer"] for v in a["answers"]]
        if len(answers) != 10 or a["image_id"] != q["image_id"]:
            raise ValueError(f"unexpected annotation for question {q['question_id']}")
        row = dict(question_id=q["question_id"], image_id=q["image_id"], question=q["question"], answer=answers[0],
                   demo_answer=Counter(answers).most_common(1)[0][0], all_answers=answers,
                   image=f"{split}2014/COCO_{split}2014_{q['image_id']:012d}.jpg")
        rows.append(row)
    return rows


def _check(name, rows, key):
    split = json.loads((SPLITS / f"{name}.json").read_text())
    for part in ("train", "evaluation"):
        got = [r[key] for r in rows[part]]
        if got != split[part]:
            raise ValueError(f"{name} {part} ids differ from splits/lmm/{name}.json")
    return rows


def build_vqav2(raw_dir, n_train=1000, n_eval=10000):
    rows = {}
    for split, (qf, af, expected) in VQAV2_FILES.items():
        records = _vqa_records(_load_json(Path(raw_dir) / qf), _load_json(Path(raw_dir) / af), split)
        if len(records) != expected:
            raise ValueError(f"VQAv2 {split} has {len(records)} questions, expected {expected}")
        perm = np.random.default_rng(DATA_SEED).permutation(len(records))
        rows["train" if split == "train" else "evaluation"] = [records[int(i)] for i in perm[:n_train if split == "train" else n_eval]]
    return _check("vqav2", rows, "question_id")


def build_okvqa(raw_dir, n_train=1000):
    rows = {}
    for split, (qf, af, expected) in OKVQA_FILES.items():
        records = _vqa_records(_load_json(Path(raw_dir) / qf), _load_json(Path(raw_dir) / af), split)
        if len(records) != expected:
            raise ValueError(f"OK-VQA {split} has {len(records)} questions, expected {expected}")
        perm = np.random.default_rng(DATA_SEED).permutation(len(records))
        rows["train" if split == "train" else "evaluation"] = [records[int(i)] for i in (perm[:n_train] if split == "train" else perm)]
    return _check("okvqa", rows, "question_id")


def build_coco(karpathy_json, n_train=1000):
    images = _load_json(karpathy_json)["images"]
    counts = Counter(x["split"] for x in images)
    if dict(counts) != KARPATHY_COUNTS:
        raise ValueError(f"unexpected Karpathy split sizes {dict(counts)}")

    def row(x):
        refs = [s["raw"] for s in x["sentences"]]
        return dict(question_id=x["cocoid"], image_id=x["cocoid"], image=x["filepath"] + "/" + x["filename"],
                    caption=refs[0], references=refs)
    training = [row(x) for x in images if x["split"] == "train"]
    perm = np.random.default_rng(DATA_SEED).permutation(len(training))
    rows = dict(train=[training[int(i)] for i in perm[:n_train]],
                evaluation=[row(x) for x in images if x["split"] == "val"])
    return _check("coco", rows, "image_id")


def build(task, source):
    if task == "vqav2":
        return build_vqav2(source)
    if task == "okvqa":
        return build_okvqa(source)
    if task == "coco":
        return build_coco(source)
    raise ValueError(task)
