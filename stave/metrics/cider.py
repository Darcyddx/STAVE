# PTB tokenization and CIDEr follow pycocoevalcap:
# https://github.com/salaniz/pycocoevalcap
import os
import subprocess
import tempfile

PTB_PUNCTUATION = ["''", "'", "``", "`", "-LRB-", "-RRB-", "-LCB-", "-RCB-", ".", "?", "!", ",", ":", "-", "--", "...", ";"]


def default_jar():
    from pycocoevalcap.tokenizer import ptbtokenizer
    return os.path.join(os.path.dirname(ptbtokenizer.__file__), "stanford-corenlp-3.4.1.jar")


def ptb_tokenize(jar, predictions, references):
    jar = jar or default_jar()
    cmd = ["java", "-cp", str(jar), "edu.stanford.nlp.process.PTBTokenizer", "-preserveLines", "-lowerCase"]
    sentences = "\n".join(s.replace("\n", " ") for s in predictions + [r for refs in references for r in refs])
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(sentences.encode())
    cmd.append(f.name)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    lines = proc.communicate(input=sentences.rstrip().encode())[0].decode().split("\n")
    os.remove(f.name)
    lines = [" ".join(w for w in line.rstrip().split(" ") if w not in PTB_PUNCTUATION) for line in lines]
    preds = lines[:len(predictions)]
    refs, start = [], len(predictions)
    for r in references:
        refs.append(lines[start:start + len(r)])
        start += len(r)
    return preds, refs


def cider(predictions, references, jar):
    from pycocoevalcap.cider.cider_scorer import CiderScorer
    if len(predictions) != len(references) or len(predictions) < 2:
        raise ValueError("CIDEr needs one prediction per image and at least two images")
    preds, refs = ptb_tokenize(jar, predictions, references)
    if not any(x.strip() for rs in refs for x in rs):
        raise RuntimeError("the PTB tokenizer returned empty references")
    scorer = CiderScorer(n=4, sigma=6.0)
    for p, r in zip(preds, refs):
        scorer += (p, r)
    score, per_image = scorer.compute_score()
    return dict(n=len(preds), cider=float(score), cider_x100=100 * float(score)), [float(x) for x in per_image]
