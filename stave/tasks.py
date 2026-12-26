# Task definitions and scoring follow Hendel et al. (2023):
# https://github.com/roeehendel/icl_task_vectors
import hashlib
import json
import string
from pathlib import Path

TASKS = [
    "translation_fr_en", "linguistic_present_simple_gerund", "knowledge_country_capital", "algorithmic_next_letter",
    "translation_es_en", "translation_en_fr", "translation_en_es",
    "linguistic_present_simple_past_simple", "linguistic_plural_singular", "linguistic_antonyms",
    "knowledge_person_language", "knowledge_location_continent", "knowledge_location_religion",
    "algorithmic_prev_letter", "algorithmic_list_first", "algorithmic_list_last", "algorithmic_to_upper",
    "algorithmic_to_lower",
]
SPLITS = Path(__file__).resolve().parents[1] / "splits" / "llm"
FAMILY = {"pythia-2.8b": "pythia", "pythia-6.9b": "pythia", "pythia-12b": "pythia", "gpt-j-6b": "gpt-j-6b",
          "llama-7b": "llama-7b", "qwen2.5-7b-instruct": "qwen2.5-7b-instruct",
          "llama-3.1-8b-instruct": "llama-3.1-8b-instruct"}


class Example:
    def __init__(self, demo_inputs, demo_outputs, query, output):
        self.demo_inputs, self.demo_outputs, self.query, self.output = demo_inputs, demo_outputs, query, output


class Task:
    allow_prefix = False

    def compare(self, a, b):
        a, b = a.strip(), b.strip()
        if self.allow_prefix:
            return len(a) > 0 and len(b) > 0 and (a.startswith(b) or b.startswith(a))
        return a == b


class IncrementTask(Task):
    def __init__(self, increment):
        self.values = list(string.ascii_lowercase)
        self.increment = increment

    def output(self, x):
        return self.values[self.values.index(x) + self.increment]


class TokenOperationTask(Task):
    def __init__(self, operation):
        self.operation = operation

    def output(self, x):
        return x.upper() if self.operation == "to_upper" else x.lower()


class ListOperationTask(Task):
    def __init__(self, operation):
        self.operation = operation

    def output(self, x):
        parts = x.split(",")
        return parts[0] if self.operation == "first" else parts[-1]


def _single_token(tokenizer, token):
    return len(tokenizer.tokenize(f"!{token}")) == 2


def _read_mapping(data_root, kind, name):
    path = Path(data_root) / kind / f"{name}.json"
    expected = json.loads((SPLITS / "data_sha256.json").read_text())[f"{kind}/{name}.json"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path} differs from the TV benchmark release")
    return json.loads(path.read_text())


class MappingTask(Task):
    def __init__(self, data_root, kind, name, tokenizer, allow_prefix=False):
        mapping = _read_mapping(data_root, kind, name)
        self.allow_prefix = allow_prefix
        if allow_prefix:
            self.mapping = mapping
        else:
            leading = {f" {k}": f" {v}" for k, v in mapping.items()}
            plain = {k: v for k, v in mapping.items() if _single_token(tokenizer, v)}
            lead = {k: v for k, v in leading.items() if _single_token(tokenizer, v)}
            self.mapping = lead if len(lead) >= 0.7 * len(plain) else plain

    def output(self, x):
        return self.mapping[x]


class TranslationTask(MappingTask):
    LANG = {"en": "eng", "fr": "fra", "it": "ita", "es": "spa"}

    def __init__(self, data_root, name, tokenizer):
        super().__init__(data_root, "translation", name, tokenizer)
        import nltk
        from nltk.corpus import wordnet
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        self.wordnet = wordnet
        self.target_lang = name.split("_")[1]

    def synonyms(self, word):
        lang = self.LANG[self.target_lang]
        out = [word]
        for syn in self.wordnet.synsets(word, lang=lang):
            for lemma in syn.lemmas(lang=lang):
                out.append(lemma.name())
        return out

    def compare(self, a, b):
        a, b = a.strip(), b.strip()
        return len(set(self.synonyms(a)) & set(self.synonyms(b))) > 0


def make_task(name, tokenizer, data_root):
    kind, rest = name.split("_", 1)
    if name == "algorithmic_next_letter":
        return IncrementTask(1)
    if name == "algorithmic_prev_letter":
        return IncrementTask(-1)
    if name in ("algorithmic_to_upper", "algorithmic_to_lower"):
        return TokenOperationTask(rest)
    if name in ("algorithmic_list_first", "algorithmic_list_last"):
        return ListOperationTask(rest.split("_")[1])
    if kind == "translation":
        return TranslationTask(data_root, rest, tokenizer)
    if kind == "linguistic":
        return MappingTask(data_root, "linguistic", rest, tokenizer)
    if kind == "knowledge":
        return MappingTask(data_root, "knowledge", rest, tokenizer, allow_prefix=True)
    raise ValueError(name)


def split_hash(split):
    q = lambda part: [x[0] for x in split[part]]
    payload = [q("train"), q("dev"), q("test"), [x[1] for x in split["test"]]]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:12]


def load_split(backbone, name, task):
    blob = json.loads((SPLITS / f"{FAMILY[backbone]}.json").read_text())["tasks"][name]
    if split_hash(blob) != blob["split_hash"]:
        raise ValueError(f"split file for {name} is corrupted")
    make = lambda item: Example([str(x) for x in item[1]], [str(task.output(x)) for x in item[1]], str(item[0]),
                                str(task.output(item[0])))
    return [make(x) for x in blob["train"]], [make(x) for x in blob["dev"]], [make(x) for x in blob["test"]]


def accuracy(task, predictions, examples):
    preds = [p.strip() for p in predictions]
    gold = [e.output.strip() for e in examples]
    return sum(bool(task.compare(p, g)) for p, g in zip(preds, gold)) / len(gold)
