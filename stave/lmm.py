import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .core import GROUP, STAVEVectors, assert_frozen, inject, seed_everything, stave_delta, vector_assignment
from .metrics.cider import cider
from .metrics.okvqa import okvqa_accuracy
from .metrics.vqa import split_at_stop_words, vqa_accuracy

BACKBONES = {
    "llava": "llava-hf/llava-interleave-qwen-7b-hf",
    "idefics2": "HuggingFaceM4/idefics2-8b-base",
}
# Prompt templates follow the MimIC testbed: https://github.com/Kamichanw/MimIC
LLAVA_INSTRUCTION = "<|im_start|>instruction\nProvide an answer to the question. Use the image to answer.<|im_end|>\n"
IDEFICS2_SEP = "<end_of_outterance>\n"
IDEFICS2_INSTRUCTION = "Instruction: Provide an answer to the question. Use the image to answer." + IDEFICS2_SEP
LLAVA_VQA_STOP = ["\n", "Question", "Answer", "Image", "IMAGE:", "IMAGE: ", "Short"]
IDEFICS2_VQA_STOP = ["\n", "Question", "Answer", "Image", "Short"]
CAPTION_STOP = ["\n", "Caption", "Image", "<", "Short"]


def render_vqa(backbone, row, demos):
    if backbone == "llava":
        def block(x, answered):
            s = "<|im_start|>image\n<image><|im_end|>\n"
            s += "<|im_start|>question\n\n" + x["question"] + "<|im_end|>\n"
            s += "<|im_start|>answer\n"
            if answered:
                s += "\n" + x["demo_answer"] + "<|im_end|>\n"
            return s
        before = LLAVA_INSTRUCTION
        prefix_end = len(before)
        before += "".join(block(d, True) for d in demos)
        text = before + block(row, False)
        return text, prefix_end, len(before), text.rindex("<|im_start|>answer")
    text = IDEFICS2_INSTRUCTION
    prefix_end = len(text)
    for d in demos:
        text += "Image:<image>" + IDEFICS2_SEP + "Question: " + d["question"] + IDEFICS2_SEP
        text += "Answer: " + d["demo_answer"] + IDEFICS2_SEP
    query_start = len(text)
    text += "Image:<image>" + IDEFICS2_SEP + "Question: " + row["question"] + IDEFICS2_SEP
    cue_start = len(text)
    text += "Answer:"
    return text, prefix_end, query_start, cue_start


def render_caption(backbone, row, demos):
    def block(x, answered):
        if backbone == "idefics2":
            s = "Image:<image>" + IDEFICS2_SEP + "Caption:"
            return s + " " + x["caption"] + IDEFICS2_SEP if answered else s
        s = "<|im_start|>image\n<image><|im_end|>\n<|im_start|>caption\n"
        return s + "\n" + x["caption"] + "<|im_end|>\n" if answered else s
    prefix = "".join(block(d, True) for d in demos)
    text = prefix + block(row, False)
    cue = text.rindex("Caption:") if backbone == "idefics2" else text.rindex("<|im_start|>caption")
    return text, len(prefix), cue


def clean_vqa(backbone, raw):
    if backbone == "llava":
        pred = split_at_stop_words(raw.strip(), LLAVA_VQA_STOP).strip()
        return pred.replace("<end_of_outterance>", "").replace("<end_of_outterance", "").split("<end_of_outter")[0].strip()
    return split_at_stop_words(raw, IDEFICS2_VQA_STOP).strip()


def clean_caption(raw):
    return split_at_stop_words(raw, CAPTION_STOP).strip()


class _Captured(Exception):
    pass


class LMM:
    def __init__(self, backbone, task, image_root, model_path=None, dtype="float16", cache_dir=None, keep_sources_in_memory=True):
        self.backbone, self.task = backbone, task
        self.image_root = Path(image_root)
        self.device = torch.device("cuda")
        self.dtype = getattr(torch, dtype)
        path = model_path or BACKBONES[backbone]
        if backbone == "llava":
            from transformers import AutoProcessor, LlavaForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(path)
            self.model = LlavaForConditionalGeneration.from_pretrained(
                path, dtype=self.dtype, attn_implementation="sdpa", low_cpu_mem_usage=True).to(self.device)
            self.processor.patch_size = self.model.config.vision_config.patch_size
            self.processor.vision_feature_select_strategy = self.model.config.vision_feature_select_strategy
            self.processor.num_additional_image_tokens = 0
            self.decoder = self.model.model.language_model
            self.gate_id = None
        else:
            from transformers import AutoTokenizer, Idefics2ForConditionalGeneration, Idefics2ImageProcessor, Idefics2Processor
            self.processor = Idefics2Processor(
                Idefics2ImageProcessor.from_pretrained(path, do_image_splitting=False),
                AutoTokenizer.from_pretrained(path, use_fast=True), image_seq_len=64)
            self.model = Idefics2ForConditionalGeneration.from_pretrained(
                path, dtype=self.dtype, attn_implementation="sdpa", low_cpu_mem_usage=True).to(self.device)
            self.decoder = self.model.model.text_model
            self.gate_id = self.processor.tokenizer.convert_tokens_to_ids(self.processor.fake_image_token)
        self.model.requires_grad_(False)
        self.model.eval()
        assert_frozen(self.model)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self.image_id = self.model.config.image_token_id
        self.embedder = self.model.get_input_embeddings()
        self.d = self.embedder.weight.shape[1]
        self.cache = {}
        self.keep_sources_in_memory = keep_sources_in_memory
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def expand(self, text, per_image):
        if self.backbone == "idefics2":
            fake = self.processor.fake_image_token
            return text.replace("<image>", fake + "<image>" * self.processor.image_seq_len + fake).replace(fake + fake, fake)
        return text.replace("<image>", "<image>" * per_image)

    def encode(self, row, demos):
        from PIL import Image
        if self.task == "coco":
            text, query, cue = render_caption(self.backbone, row, demos)
            prefix = None
        else:
            text, prefix, query, cue = render_vqa(self.backbone, row, demos)
        images = []
        for r in list(demos) + [row]:
            with Image.open(self.image_root / r["image"]) as im:
                images.append(im.convert("RGB"))
        batch = self.processor(text=text, images=images, return_tensors="pt")
        batch = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype) for k, v in batch.items()}
        ids = batch["input_ids"][0]
        n_img = int((ids == self.image_id).sum())
        if n_img % len(images):
            raise RuntimeError("image token count is not a multiple of the image count")
        per_image = n_img // len(images)
        tokens = self.tok(self.expand(text, per_image), return_offsets_mapping=True, add_special_tokens=True)
        if tokens["input_ids"] != ids.tolist():
            raise RuntimeError("processor and tokenizer disagree")
        at = lambda k: len(self.expand(text[:k], per_image))
        groups = torch.zeros_like(batch["input_ids"])
        if self.task == "coco":
            query, cue = at(query), at(cue)
            query_text = []
            for i, (s, e) in enumerate(tokens["offset_mapping"]):
                if s >= query and e > s:
                    if ids[i] == self.image_id:
                        groups[0, i] = GROUP["query_image"]
                    elif self.gate_id is not None and ids[i] == self.gate_id:
                        groups[0, i] = GROUP["image_gate"]
                    else:
                        groups[0, i] = GROUP["answer_cue"] if s >= cue else GROUP["question_text"]
                        query_text.append(i)
            groups[0, query_text[0]] = GROUP["first"]
            groups[0, -1] = GROUP["last"]
            if self.tok.bos_token_id is not None:
                groups[batch["input_ids"] == self.tok.bos_token_id] = GROUP["excluded"]
            target = self.tok(row.get("caption", ""), add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
        else:
            prefix, query, cue = at(prefix), at(query), at(cue)
            for i, (s, e) in enumerate(tokens["offset_mapping"]):
                if e <= prefix:
                    groups[0, i] = GROUP["prefix_text"]
                elif s >= query:
                    if ids[i] == self.image_id:
                        groups[0, i] = GROUP["query_image"]
                    elif self.gate_id is not None and ids[i] == self.gate_id:
                        groups[0, i] = GROUP["image_gate"]
                    else:
                        groups[0, i] = GROUP["answer_cue"] if s >= cue else GROUP["question_text"]
            bos = self.tok.bos_token_id
            first = int(ids[0] == bos) if bos is not None else 0
            groups[0, :first] = GROUP["excluded"]
            groups[0, first] = GROUP["first"]
            groups[0, -1] = GROUP["last"]
            target = self.tok(row.get("answer", ""), add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
        if int((groups == GROUP["query_image"]).sum()) != per_image:
            raise RuntimeError("query image tokens were not found")
        return batch, groups, target

    def cache_key(self, row, demos):
        return json.dumps([self.backbone, self.task, str(row["question_id"]), [str(d["question_id"]) for d in demos]])

    @torch.no_grad()
    def entry(self, row, demos=()):
        key = self.cache_key(row, demos)
        if key in self.cache:
            return self.cache[key]
        keep = self.keep_sources_in_memory or not demos
        path = self.cache_dir / (hashlib.sha256(key.encode()).hexdigest() + ".pt") if self.cache_dir else None
        if path is not None and path.exists():
            value = torch.load(path, map_location="cpu", weights_only=True)
        else:
            batch, groups, target = self.encode(row, demos)
            captured = {}

            def hook(module, args, kwargs):
                captured["E"] = kwargs["inputs_embeds"].detach()
                raise _Captured()
            handle = self.decoder.register_forward_pre_hook(hook, with_kwargs=True)
            try:
                self.model(**batch)
            except _Captured:
                pass
            finally:
                handle.remove()
            value = dict(E=captured["E"].cpu(), groups=groups.cpu(), target=target)
            if path is not None:
                torch.save(value, path)
        if keep:
            self.cache[key] = value
        return value

    def loss(self, entry, W):
        E = inject(entry["E"].to(self.device), W, vector_assignment(entry["groups"].to(self.device)))
        target = torch.tensor(entry["target"], device=self.device)
        inputs = torch.cat([E, self.embedder(target[:-1]).unsqueeze(0)], dim=1)
        attention = torch.ones(inputs.shape[:2], dtype=torch.long, device=self.device)
        hidden = self.decoder(inputs_embeds=inputs, attention_mask=attention, use_cache=False).last_hidden_state
        T = E.shape[1]
        logits = self.model.lm_head(hidden[:, T - 1:T - 1 + len(target)])
        return F.cross_entropy(logits[0].float(), target)

    @torch.no_grad()
    def generate(self, entry, W, beams=3, max_new_tokens=10):
        self.model.eval()
        E = inject(entry["E"].to(self.device), W, vector_assignment(entry["groups"].to(self.device)))
        out = self.model.generate(
            inputs_embeds=E, attention_mask=torch.ones(E.shape[:2], dtype=torch.long, device=self.device),
            num_beams=beams, max_new_tokens=max_new_tokens, length_penalty=0.0, do_sample=False, use_cache=True,
            pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0], skip_special_tokens=True)

    @torch.no_grad()
    def serve(self, row, W, beams=3, max_new_tokens=None):
        self.model.eval()
        max_new_tokens = max_new_tokens or (20 if self.task == "coco" else 10)
        batch, groups, _ = self.encode(row, ())
        delta = stave_delta(W.to(self.device), vector_assignment(groups.to(self.device))).to(self.dtype)
        T = batch["input_ids"].shape[1]
        fired = []

        def hook(module, args, kwargs):
            e = kwargs.get("inputs_embeds")
            if e is not None and e.shape[1] == T:
                kwargs["inputs_embeds"] = e + delta
                fired.append(e.shape[0])
            return args, kwargs
        handle = self.decoder.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            out = self.model.generate(**batch, num_beams=beams, max_new_tokens=max_new_tokens, length_penalty=0.0,
                                      do_sample=False, use_cache=True, pad_token_id=self.tok.pad_token_id,
                                      eos_token_id=self.tok.eos_token_id)
        finally:
            handle.remove()
        if len(fired) != 1:
            raise RuntimeError(f"the update was added {len(fired)} times")
        return self.tok.decode(out[0, T:], skip_special_tokens=True)


def demo_indices(rows, shots, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i, row in enumerate(rows):
        choices = [j for j, x in enumerate(rows) if j != i and x["image_id"] != row["image_id"]]
        out.append(rng.choice(choices, size=shots, replace=False).tolist() if shots else [])
    return out


def warmup_cosine(total):
    warm = max(1, round(0.1 * total))

    def factor(step):
        if step < warm:
            return min((step + 1) / warm, 1.0)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return factor


def train(model, rows, out_dir, *, lr, shots, epochs=5, batch_pairs=4, weight_decay=0.001, seed, log_every=25):
    out_dir = Path(out_dir)
    (out_dir / "epochs").mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    vectors = STAVEVectors(model.d, device=model.device)
    optimizer = torch.optim.AdamW(vectors.parameters(), lr=lr, weight_decay=weight_decay)
    total = math.ceil(len(rows) / batch_pairs) * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total))
    scaler = torch.amp.GradScaler("cuda", enabled=model.dtype == torch.float16, init_scale=128.0)
    demos = demo_indices(rows, shots, seed)
    for i, row in enumerate(rows):
        model.entry(row)
        if shots:
            model.entry(row, [rows[j] for j in demos[i]])
    model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log = open(out_dir / "train_log.jsonl", "a")
    history = []
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(len(rows))
        losses, t0 = [], time.time()
        for start in range(0, len(order), batch_pairs):
            batch = order[start:start + batch_pairs]
            model.decoder.train()
            state = (torch.get_rng_state(), torch.cuda.get_rng_state_all(), random.getstate(), np.random.get_state())
            for attempt in range(9):
                optimizer.zero_grad(set_to_none=True)
                batch_loss = 0.0
                for i in batch:
                    entries = [model.entry(rows[i])]
                    if shots:
                        entries.append(model.entry(rows[i], [rows[j] for j in demos[i]]))
                    for entry in entries:
                        value = model.loss(entry, vectors.matrix()) / len(batch)
                        if not torch.isfinite(value):
                            raise FloatingPointError("nonfinite training loss")
                        scaler.scale(value).backward()
                        batch_loss += value.item()
                scaler.unscale_(optimizer)
                if all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in vectors.parameters()):
                    torch.nn.utils.clip_grad_norm_(vectors.parameters(), 1.0, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    break
                if not scaler.is_enabled() or attempt == 8:
                    raise FloatingPointError("nonfinite gradients after loss-scale retries")
                scaler.step(optimizer)
                scaler.update()
                torch.set_rng_state(state[0])
                torch.cuda.set_rng_state_all(state[1])
                random.setstate(state[2])
                np.random.set_state(state[3])
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step()
            losses.append(batch_loss)
            log.write(json.dumps(dict(epoch=epoch + 1, update=len(losses), lr=lr_now, loss=batch_loss)) + "\n")
            if len(losses) % log_every == 0:
                log.flush()
                print(json.dumps(dict(epoch=epoch + 1, step=len(losses), loss=float(np.mean(losses[-log_every:])))), flush=True)
        model.model.eval()
        record = dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), seconds=time.time() - t0)
        history.append(record)
        torch.save(dict(W=vectors.matrix().detach().cpu(), epoch=epoch + 1, history=history,
                        config=dict(backbone=model.backbone, task=model.task, lr=lr, shots=shots, epochs=epochs,
                                    batch_pairs=batch_pairs, weight_decay=weight_decay, seed=seed)),
                   out_dir / "epochs" / f"epoch-{epoch + 1}.pt")
        print(json.dumps(record), flush=True)
    log.close()
    return vectors.matrix().detach()


@torch.no_grad()
def evaluate(model, rows, W, output=None, jar=None, beams=3):
    W = W.to(model.device)
    max_new_tokens = 20 if model.task == "coco" else 10
    records = []
    model.cache.clear()
    model.cache_dir = None
    for i, row in enumerate(rows):
        entry = model.entry(row)
        raw = model.generate(entry, W, beams=beams, max_new_tokens=max_new_tokens)
        model.cache.pop(model.cache_key(row, ()), None)
        if model.task == "coco":
            records.append(dict(image_id=row["image_id"], raw_output=raw, prediction=clean_caption(raw)))
        elif model.task == "okvqa":
            records.append(dict(question_id=row["question_id"], raw_output=raw, prediction=clean_vqa(model.backbone, raw),
                                score=okvqa_accuracy(raw, row["all_answers"], model.backbone == "idefics2")))
        else:
            pred = clean_vqa(model.backbone, raw)
            records.append(dict(question_id=row["question_id"], raw_output=raw, prediction=pred,
                                score=vqa_accuracy(pred, row["all_answers"])))
        if (i + 1) % 500 == 0:
            print(json.dumps(dict(evaluated=i + 1, total=len(rows))), flush=True)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    if model.task == "coco":
        result, _ = cider([r["prediction"] for r in records], [r["references"] for r in rows], jar)
        result["score"] = result["cider_x100"]
        return result
    return dict(n=len(records), score=100 * float(np.mean([r["score"] for r in records])))
