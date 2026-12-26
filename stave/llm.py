import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .core import GROUP, assert_frozen, inject, vector_assignment
from .tasks import accuracy

BACKBONES = {
    "pythia-2.8b": "EleutherAI/pythia-2.8b",
    "pythia-6.9b": "EleutherAI/pythia-6.9b",
    "pythia-12b": "EleutherAI/pythia-12b",
    "gpt-j-6b": "EleutherAI/gpt-j-6B",
    "llama-7b": "huggyllama/llama-7b",
}
EXAMPLE_FORMAT = "example:{input}->{output}"
QUERY_FORMAT = "example:{input}->"
SEPARATOR = "\n"
CUE = "->"


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def load_backbone(name, model_path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = model_path or BACKBONES[name]
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map=0).eval()
    assert_frozen(model)
    return model, tokenizer


def render(example, include_demos=True, include_query=True):
    prompt = ""
    if include_demos and example.demo_inputs:
        demos = [EXAMPLE_FORMAT.format(input=x, output=y) for x, y in zip(example.demo_inputs, example.demo_outputs)]
        prompt += SEPARATOR.join(demos) + SEPARATOR
    if include_query:
        prompt += QUERY_FORMAT.format(input=example.query)
    return prompt


def _find_all(text, needle):
    spans, start = [], 0
    while True:
        i = text.find(needle, start)
        if i == -1:
            return spans
        spans.append((i, i + len(needle)))
        start = i + len(needle)


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def build_batch(tokenizer, examples, include_demos):
    prompts = [render(e, include_demos) for e in examples]
    prefixes = [render(e, include_demos, include_query=False) for e in examples]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False, return_offsets_mapping=True)
    ids, mask, offsets = enc["input_ids"], enc["attention_mask"], enc["offset_mapping"]
    B, L = ids.shape
    groups = torch.zeros((B, L), dtype=torch.long)
    targets = torch.empty(B, dtype=torch.long)
    bos = tokenizer.bos_token_id
    for i in range(B):
        real = mask[i].bool().nonzero(as_tuple=True)[0].tolist()
        first_real, last = real[0], L - 1
        bos_col = None
        if bos is not None and int(ids[i, first_real]) == int(bos) and int(offsets[i, first_real, 0]) == 0 \
                and int(offsets[i, first_real, 1]) == 0:
            bos_col = first_real
        first = min(bos_col + 1 if bos_col is not None else first_real, last)
        q_char = len(prefixes[i])
        q_start = next((j for j in real if j != bos_col and int(offsets[i, j, 1]) > q_char), last)
        cues = [(s, e) for s, e in _find_all(prompts[i], CUE) if s >= q_char]
        for j in real:
            if j == bos_col:
                continue
            if j == last:
                groups[i, j] = GROUP["last"]
            elif j == first:
                groups[i, j] = GROUP["first"]
            elif j >= q_start:
                s, e = int(offsets[i, j, 0]), int(offsets[i, j, 1])
                groups[i, j] = GROUP["answer_cue"] if any(s < ce and e > cs for cs, ce in cues) else GROUP["question_text"]
        prompt_ids = _encode(tokenizer, prompts[i])
        full_ids = _encode(tokenizer, prompts[i] + examples[i].output)
        if len(full_ids) > len(prompt_ids) and full_ids[:len(prompt_ids)] == prompt_ids:
            answer = full_ids[len(prompt_ids):]
        else:
            answer = _encode(tokenizer, examples[i].output)
        targets[i] = int(answer[0])
    groups = groups * mask.long()
    return ids, mask, vector_assignment(groups), targets


def last_logits(model, batch, W):
    ids, mask, assignment, _ = batch
    emb = model.get_input_embeddings()
    E = emb(ids.to(emb.weight.device))
    E = inject(E, W, assignment)
    return model(inputs_embeds=E, attention_mask=mask.to(E.device), use_cache=False).logits[:, -1, :].float()


def first_token_loss(model, batch, W):
    logits = last_logits(model, batch, W)
    return F.cross_entropy(logits, batch[3].to(logits.device))


@torch.no_grad()
def score(model, tokenizer, task, examples, W, chunk=32):
    W = W.to(model.get_input_embeddings().weight.device)
    preds, total = [], 0.0
    for start in range(0, len(examples), chunk):
        part = examples[start:start + chunk]
        batch = build_batch(tokenizer, part, include_demos=False)
        logits = last_logits(model, batch, W)
        total += float(F.cross_entropy(logits, batch[3].to(logits.device), reduction="sum"))
        decoded = tokenizer.batch_decode(logits.argmax(dim=-1).unsqueeze(-1).cpu(), skip_special_tokens=True)
        preds.extend(t.split(SEPARATOR)[0] for t in decoded)
    ce = total / max(1, len(examples))
    return dict(acc=accuracy(task, preds, examples), ce=ce, preds=preds)


def lr_at(step, max_steps, base_lr):
    warmup = max(1, max_steps // 20)
    if step < warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(model, tokenizer, task, train_set, dev_set, *, lr, steps, K, context_lr_scale, weight_decay, init_std=0.0,
          eval_every=25, seed):
    emb = model.get_input_embeddings()
    d, device = emb.weight.shape[-1], emb.weight.device
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if init_std > 0:
        init = torch.randn((7, d), generator=gen) * float(init_std)
        readout0, context0 = init[GROUP["last"] - 1], init[GROUP["question_text"] - 1]
    else:
        readout0 = context0 = torch.zeros(d, dtype=torch.float32)
    readout = nn.Parameter(readout0.clone().to(device))
    context = nn.Parameter(context0.clone().to(device))
    groups = [{"params": [readout], "scale": 1.0}, {"params": [context], "scale": float(context_lr_scale)}]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    for g in opt.param_groups:
        g["lr"] = lr * g["scale"]
    W_of = lambda: torch.stack([readout, context], dim=0)
    t0 = time.time()
    with torch.no_grad():
        W0 = W_of().detach()
    ref = score(model, tokenizer, task, dev_set, W0)
    best_ce, best_W, best_step = ref["ce"], W0.cpu().clone(), 0
    history = [dict(step=0, dev_ce=ref["ce"])]
    n = len(train_set)
    for step in range(1, steps + 1):
        new_lr = lr_at(step, steps, lr)
        for g in opt.param_groups:
            g["lr"] = new_lr * g["scale"]
        if K <= n:
            idx = torch.randperm(n, generator=gen)[:K].tolist()
        else:
            idx = torch.randint(low=0, high=n, size=(K,), generator=gen).tolist()
        batch_examples = [train_set[i] for i in idx]
        src = build_batch(tokenizer, batch_examples, include_demos=True)
        tgt = build_batch(tokenizer, batch_examples, include_demos=False)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for batch in (src, tgt):
            loss = first_token_loss(model, batch, W_of())
            loss.backward()
            total += float(loss.detach())
        opt.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                Wc = W_of().detach()
            dev = score(model, tokenizer, task, dev_set, Wc)
            history.append(dict(step=step, loss=total, dev_ce=dev["ce"]))
            print(f"step {step:4d} loss={total:.4f} dev_ce={dev['ce']:.4f}", flush=True)
            if dev["ce"] < best_ce - 1e-5:
                best_ce, best_W, best_step = dev["ce"], Wc.cpu().clone(), step
    return dict(W=best_W, best_step=best_step, best_dev_ce=best_ce, history=history, seconds=time.time() - t0)
