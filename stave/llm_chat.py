import time

import torch
import torch.nn.functional as F
from torch import nn

from .core import GROUP, assert_frozen, inject, vector_assignment
from .llm import lr_at

BACKBONES = {
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
}
CASE_TASKS = ("algorithmic_to_upper", "algorithmic_to_lower")
STRIP = " \t\"'`*_"


def _bf16_safe_triu():
    if getattr(torch.triu, "bf16_safe", False):
        return
    triu = torch.triu

    def safe(x, diagonal=0, **kwargs):
        if x.dtype == torch.bfloat16 and x.is_cuda:
            return triu(x.float(), diagonal=diagonal, **kwargs).to(torch.bfloat16)
        return triu(x, diagonal=diagonal, **kwargs)

    safe.bf16_safe = True
    torch.triu = safe


def load_backbone(name, model_path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = model_path or BACKBONES[name]
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _bf16_safe_triu()
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map=0).eval()
    assert_frozen(model)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    return model, tokenizer, sorted(set(int(x) for x in eos + [tokenizer.eos_token_id]))


def system_prompt(instruction, format_instruction):
    return f"{instruction.strip()} {format_instruction}".strip()


class ChatPrompt:
    def __init__(self, tokenizer, system):
        self.tokenizer, self.system = tokenizer, system
        bos = tokenizer.bos_token_id
        encoded = tokenizer("a", add_special_tokens=True)["input_ids"]
        self.bos_text = tokenizer.bos_token if bos is not None and encoded and encoded[0] == bos else None
        self.system_text = self._apply([dict(role="system", content=system)], False)
        turns = [dict(role="user", content="q"), dict(role="assistant", content="ZQXJ")]
        tail = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=False).split("ZQXJ", 1)[1]
        self.end_of_turn = int(tokenizer.encode(tail, add_special_tokens=False)[0])
        if self.end_of_turn not in tokenizer.all_special_ids:
            raise ValueError(f"end-of-turn token {tail!r} is not a special token")

    def _apply(self, messages, generation_prompt):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt)
        if self.bos_text and text.startswith(self.bos_text):
            text = text[len(self.bos_text):]
        return text

    def render(self, example, include_demos=True):
        system = [dict(role="system", content=self.system)]
        demos = []
        if include_demos:
            for x, y in zip(example.demo_inputs, example.demo_outputs):
                demos += [dict(role="user", content=x.strip()), dict(role="assistant", content=y.strip())]
        query = [dict(role="user", content=example.query.strip())]
        prefix = self._apply(system + demos, False)
        closed = self._apply(system + demos + query, False)
        full = self._apply(system + demos + query, True)
        if not (prefix.startswith(self.system_text) and closed.startswith(prefix) and full.startswith(closed)
                and len(full) > len(closed)):
            raise ValueError("chat template does not render the turns as consecutive spans")
        return full, len(self.system_text), len(prefix), len(closed)


def _answer_ids(tokenizer, prompt, output):
    answer = output.strip()
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt + answer, add_special_tokens=False)
    if len(full_ids) > len(prompt_ids) and full_ids[:len(prompt_ids)] == prompt_ids:
        ids = full_ids[len(prompt_ids):]
    else:
        ids = tokenizer.encode(answer, add_special_tokens=False)
    if not ids:
        raise ValueError(f"empty answer {output!r}")
    return [int(t) for t in ids]


def build_batch(tokenizer, prompt, examples, include_demos):
    parts = [prompt.render(e, include_demos) for e in examples]
    enc = tokenizer([p[0] for p in parts], return_tensors="pt", padding=True, return_token_type_ids=False,
                    return_offsets_mapping=True)
    ids, mask, offsets = enc["input_ids"], enc["attention_mask"], enc["offset_mapping"]
    B, L = ids.shape
    groups = torch.zeros((B, L), dtype=torch.long)
    answers = []
    bos = tokenizer.bos_token_id
    for i in range(B):
        text, system_end, query_start, cue_start = parts[i]
        real = mask[i].bool().nonzero(as_tuple=True)[0].tolist()
        first_real, last = real[0], L - 1
        if not bool(mask[i, last]) or int(offsets[i, last, 0]) < cue_start:
            raise ValueError("the final prompt token is not in the assistant header")
        bos_col = None
        if bos is not None and int(ids[i, first_real]) == int(bos) and int(offsets[i, first_real, 0]) == 0 \
                and int(offsets[i, first_real, 1]) == 0:
            bos_col = first_real
        first = min(bos_col + 1 if bos_col is not None else first_real, last)
        for j in real:
            s, e = int(offsets[i, j, 0]), int(offsets[i, j, 1])
            if j == bos_col:
                continue
            if j == last:
                name = "last"
            elif j == first:
                name = "first"
            elif s >= cue_start:
                name = "answer_cue"
            elif s >= query_start:
                if e > cue_start and e != s:
                    raise ValueError("a token crosses the query turn and the assistant header")
                name = "question_text"
            elif e <= system_end:
                name = "prefix_text"
            else:
                if s < system_end or e > query_start:
                    raise ValueError("a token crosses a demo turn boundary")
                name = "excluded"
            groups[i, j] = GROUP[name]
        answers.append(_answer_ids(tokenizer, text, examples[i].output))
    groups = groups * mask.long()
    return ids, mask, vector_assignment(groups), answers


def answer_loss(model, batch, W, end_of_turn, pad_id):
    ids, mask, assignment, answers = batch
    B, L = ids.shape
    seqs = [list(a) + [int(end_of_turn)] for a in answers]
    T = max(len(s) for s in seqs)
    extra = torch.full((B, T - 1), int(pad_id), dtype=torch.long)
    extra_mask = torch.zeros((B, T - 1), dtype=torch.long)
    targets = torch.full((B, T), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        extra[i, :len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long)
        extra_mask[i, :len(s) - 1] = 1
        targets[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    emb = model.get_input_embeddings()
    device = emb.weight.device
    E = inject(emb(ids.to(device)), W, assignment)
    E = torch.cat([E, emb(extra.to(device)).to(E.dtype)], dim=1)
    attn = torch.cat([mask.to(device), extra_mask.to(device, mask.dtype)], dim=1)
    logits = model(inputs_embeds=E, attention_mask=attn, use_cache=False).logits[:, L - 1:L - 1 + T, :].float()
    targets = targets.to(device)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none",
                         ignore_index=-100).view(B, T)
    valid = (targets != -100).float()
    return ((ce * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)).mean()


def _pad_id(tokenizer):
    return int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)


@torch.no_grad()
def dev_ce(model, tokenizer, prompt, examples, W, chunk=32):
    W = W.to(model.get_input_embeddings().weight.device)
    total = 0.0
    for start in range(0, len(examples), chunk):
        part = examples[start:start + chunk]
        batch = build_batch(tokenizer, prompt, part, include_demos=False)
        total += float(answer_loss(model, batch, W, prompt.end_of_turn, _pad_id(tokenizer))) * len(part)
    return total / max(1, len(examples))


@torch.no_grad()
def generate(model, tokenizer, batch, W, eos_ids, max_new_tokens=32):
    ids, mask, assignment, _ = batch
    emb = model.get_input_embeddings()
    device = emb.weight.device
    E = inject(emb(ids.to(device)), W.to(device), assignment)
    attn = mask.to(device)
    out = model(inputs_embeds=E, attention_mask=attn, use_cache=True)
    past, B = out.past_key_values, E.shape[0]
    stop = sorted(set(int(x) for x in eos_ids))
    stop_t = torch.tensor(stop, dtype=torch.long, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    steps = []
    nxt = out.logits[:, -1, :].float().argmax(dim=-1)
    for _ in range(max_new_tokens):
        steps.append(torch.where(done, torch.full_like(nxt, -1), nxt))
        done = done | torch.isin(nxt, stop_t)
        if bool(done.all()):
            break
        attn = torch.cat([attn, torch.ones((B, 1), dtype=attn.dtype, device=device)], dim=1)
        out = model(inputs_embeds=emb(nxt.unsqueeze(1)), attention_mask=attn, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].float().argmax(dim=-1)
    rows = torch.stack(steps, dim=1).cpu().tolist()
    return [tokenizer.decode([t for t in row if t >= 0 and t not in stop], skip_special_tokens=True) for row in rows]


def normalize(text):
    s = text.strip().split("\n")[0].strip().strip(STRIP)
    if s.endswith("."):
        s = s[:-1]
    return s.strip(STRIP)


def same_answer(task, name, answer, gold):
    answer, gold = answer.strip(), gold.strip()
    if not answer:
        return False
    if name.startswith("translation") and task.compare(answer, gold):
        return True
    if name in CASE_TASKS:
        return answer == gold
    return answer.lower() == gold.lower()


def strict_correct(task, name, output, gold):
    raw = output.strip()
    return "\n" not in raw and same_answer(task, name, normalize(raw), gold)


def evaluate(model, tokenizer, prompt, task, name, examples, W, eos_ids, max_new_tokens=32, chunk=16):
    W = W.to(model.get_input_embeddings().weight.device)
    outputs = []
    for start in range(0, len(examples), chunk):
        batch = build_batch(tokenizer, prompt, examples[start:start + chunk], include_demos=False)
        outputs += generate(model, tokenizer, batch, W, eos_ids, max_new_tokens)
    correct = [bool(strict_correct(task, name, o, e.output)) for o, e in zip(outputs, examples)]
    return dict(acc=sum(correct) / len(examples), outputs=outputs, correct=correct)


def train(model, tokenizer, prompt, train_set, dev_set, *, lr, steps, K, context_lr_scale, weight_decay,
          eval_every=25, seed):
    assert_frozen(model)
    emb = model.get_input_embeddings()
    d, device = emb.weight.shape[-1], emb.weight.device
    pad_id = _pad_id(tokenizer)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    readout = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    context = nn.Parameter(torch.zeros(d, dtype=torch.float32, device=device))
    groups = [{"params": [readout], "scale": 1.0}, {"params": [context], "scale": float(context_lr_scale)}]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    for g in opt.param_groups:
        g["lr"] = lr * g["scale"]
    W_of = lambda: torch.stack([readout, context], dim=0)
    snapshot = lambda: torch.stack([readout.detach(), context.detach()], dim=0)
    t0 = time.time()
    W0 = snapshot()
    ref = dev_ce(model, tokenizer, prompt, dev_set, W0)
    best_ce, best_W, best_step = ref, W0.cpu().clone(), 0
    history = [dict(step=0, dev_ce=ref)]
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
        src = build_batch(tokenizer, prompt, batch_examples, include_demos=True)
        tgt = build_batch(tokenizer, prompt, batch_examples, include_demos=False)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for batch in (src, tgt):
            loss = answer_loss(model, batch, W_of(), prompt.end_of_turn, pad_id)
            loss.backward()
            total += float(loss.detach())
        opt.step()
        if step % eval_every == 0 or step == steps:
            Wc = snapshot()
            ce = dev_ce(model, tokenizer, prompt, dev_set, Wc)
            history.append(dict(step=step, loss=total, dev_ce=ce))
            print(f"step {step:4d} loss={total:.4f} dev_ce={ce:.4f}", flush=True)
            if ce < best_ce - 1e-5:
                best_ce, best_W, best_step = ce, Wc.cpu().clone(), step
    return dict(W=best_W, best_step=best_step, best_dev_ce=best_ce, history=history, seconds=time.time() - t0)
