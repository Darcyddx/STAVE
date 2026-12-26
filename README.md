<div align="center">

<h1>Two Vectors Replace In-Context Demos:<br>Structured Task Adaptation via Embeddings</h1>

<p><b>ICLR 2027</b></p>

<p>
<a href="https://darcyddx.github.io/">Xi Ding</a><sup>1</sup>&nbsp;&nbsp;&nbsp;
<a href="https://naichenshi.github.io/">Naichen Shi</a><sup>2</sup>&nbsp;&nbsp;&nbsp;
<a href="https://jwzhang.netlify.app/">Jiawei Zhang</a><sup>1</sup>
</p>
<p><sup>1</sup>University of Wisconsin&ndash;Madison&nbsp;&nbsp;&nbsp;&nbsp;<sup>2</sup>Northwestern University</p>

<a href="https://arxiv.org/abs/2610.07572"><img src="https://img.shields.io/badge/arXiv-2610.07572-b31b1b.svg" alt="arXiv"></a>
<a href="https://darcyddx.github.io/STAVE/"><img src="https://img.shields.io/badge/Project-Page-1f72b8.svg" alt="Project page"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>

</div>

<p align="center"><img src="assets/method.png" width="100%" alt="STAVE overview"></p>

**STAVE** (Structured Task Adaptation via Embeddings) replaces in-context demos with two task vectors that are added to the input embeddings of a frozen model. A **readout** vector updates the tokens that produce the answer, and a **context** vector updates the other structural token groups of the prompt. Both vectors are trained with answer labels on prompts with and without demos. At test time they are added once at prefill to the demo-free prompt, so inference costs the same as zero-shot.

- **Two vectors per task.** STAVE learns a `2 x d` matrix and nothing else. The backbone stays frozen.
- **Zero-shot inference cost.** No demos in the prompt, no inserted tokens, and no change inside the decoder layers.
- **LMMs and LLMs.** The same method runs on large multimodal models and on text-only language models.

## Installation

```bash
git clone https://github.com/Darcyddx/STAVE.git
cd STAVE
```

The LMM and LLM experiments use separate environments. Install a CUDA build of `torch` first if your platform needs one.

| Models | Python | Requirements |
|---|---|---|
| LMMs | 3.11 | `requirements/lmm.txt` |
| LLMs | 3.10 | `requirements/llm.txt` |

```bash
conda create -n stave-lmm python=3.11 -y
conda activate stave-lmm
pip install -r requirements/lmm.txt
python -m nltk.downloader punkt punkt_tab averaged_perceptron_tagger averaged_perceptron_tagger_eng wordnet
```

The LLM environment is created the same way. COCO evaluation runs the PTB tokenizer shipped with `pycocoevalcap`, which needs Java.

## Data

The repository contains no images and no dataset annotations. `splits/` holds the split definitions, and the loaders check every rebuilt split against them.

| Dataset | Files |
|---|---|
| COCO 2014 images | [`train2014.zip`](http://images.cocodataset.org/zips/train2014.zip), [`val2014.zip`](http://images.cocodataset.org/zips/val2014.zip) |
| VQAv2 | `v2_Questions_{Train,Val}_mscoco.zip`, `v2_Annotations_{Train,Val}_mscoco.zip` from the [VQA website](https://visualqa.org/download.html) |
| OK-VQA v1.1 | `OpenEnded_mscoco_{train,val}2014_questions.json`, `mscoco_{train,val}2014_annotations.json` from the [OK-VQA website](https://okvqa.allenai.org/download.html) |
| COCO captions | `dataset_coco.json` (Karpathy split) from [`caption_datasets.zip`](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip) |
| TV benchmark | the `data/` folder of [roeehendel/icl_task_vectors](https://github.com/roeehendel/icl_task_vectors) |

We use the following layout in the commands below.

```
data/
├── coco2014/             train2014/, val2014/
├── vqav2/                the four VQAv2 zip files
├── okvqa/                the four OK-VQA json files
├── dataset_coco.json
└── tasks/                translation/, linguistic/, knowledge/
```

## Training and evaluation

Each entry in the paper is the mean of three runs with different training seeds, which `--seed` sets. Every entry has one configuration in `configs/`, which the scripts read.

### LMMs: VQAv2, OK-VQA, and COCO captioning

The 1,000 training samples also form the demo pool of the prompts with demos. Evaluation uses the validation items listed in `splits/lmm/`: 10,000 VQAv2 questions, all 5,046 OK-VQA questions, and the 5,000 images of the Karpathy validation split.

```bash
python scripts/train_lmm.py --model idefics2 --task vqav2 \
    --annotations data/vqav2 --image-root data/coco2014 --out runs/lmm/idefics2_vqav2

python scripts/evaluate_lmm.py --run runs/lmm/idefics2_vqav2 \
    --annotations data/vqav2 --image-root data/coco2014
```

`--model` is `llava` (LLaVA-Interleave-7B) or `idefics2` (Idefics2-8B-base), and `--task` is `vqav2`, `okvqa`, or `coco`. Pass `data/okvqa` for OK-VQA and `data/dataset_coco.json` for COCO. Training saves the vectors after every epoch to `<out>/epochs/epoch-<k>.pt`, and `--epoch <k>` evaluates that checkpoint (default: the last one). VQAv2 is scored by VQA accuracy, OK-VQA by VQA accuracy after answer stemming, and COCO by CIDEr.

### LLMs: TV benchmark

```bash
python scripts/train_llm.py --model pythia-2.8b --data-root data/tasks --out runs/llm
```

`--model` is one of `pythia-2.8b`, `pythia-6.9b`, `pythia-12b`, `llama-7b`, `gpt-j-6b`, `qwen2.5-7b-instruct`, and `llama-3.1-8b-instruct`. Every task is trained with its configuration from `configs/llm.json`, or `configs/llm_chat.json` for the two instruction-tuned models. The script keeps the vectors with the lowest development cross-entropy on demo-free prompts, scores them on the test queries, and writes the accuracy over all 18 tasks, weighted by the number of test queries, to `runs/llm/<model>/summary.json`. Use `--tasks` to run a comma-separated subset.

The base LLMs use the prompt format of Hendel et al. (2023) and are scored by the first predicted token. The instruction-tuned LLMs use their official chat templates, with a one-line task instruction in the system turn. Their greedy answer is scored on its first line, after stripping quotes, markdown marks, and a final period. Case is ignored except on the two letter-case tasks, and the translation tasks also accept WordNet synonyms. The translation tasks download the WordNet data through `nltk` on first use.

## Backbones

Weights are downloaded from the Hugging Face Hub. The training and evaluation scripts accept `--model-path` to load a local copy instead.

| Model | Repository |
|---|---|
| LLaVA-Interleave-7B | [`llava-hf/llava-interleave-qwen-7b-hf`](https://huggingface.co/llava-hf/llava-interleave-qwen-7b-hf) |
| Idefics2-8B-base | [`HuggingFaceM4/idefics2-8b-base`](https://huggingface.co/HuggingFaceM4/idefics2-8b-base) |
| Pythia 2.8B / 6.9B / 12B | [`EleutherAI/pythia-*`](https://huggingface.co/EleutherAI/pythia-2.8b) |
| LLaMA 7B | [`huggyllama/llama-7b`](https://huggingface.co/huggyllama/llama-7b) |
| GPT-J 6B | [`EleutherAI/gpt-j-6B`](https://huggingface.co/EleutherAI/gpt-j-6B) |
| Qwen2.5-7B-Instruct | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| Llama-3.1-8B-Instruct | [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |

## Using STAVE

Answer a new question with trained vectors and no demos:

```python
from stave.core import load_vectors
from stave.lmm import LMM

W, _ = load_vectors("runs/lmm/idefics2_vqav2/epochs/epoch-5.pt")
model = LMM("idefics2", "vqav2", image_root="data/coco2014")
print(model.serve({"image": "val2014/COCO_val2014_000000000042.jpg", "question": "What is in this picture?"}, W))
```

The update itself is a few lines in `stave/core.py` and works with any Hugging Face model `lm` that accepts `inputs_embeds`. Label each prompt token with its structural token group (`stave.core.GROUP`, with 0 for BOS, padding, and demo tokens), then add the two vectors:

```python
from stave.core import STAVEVectors, inject, vector_assignment

vectors = STAVEVectors(lm.config.hidden_size, device="cuda")
embeds = inject(lm.get_input_embeddings()(input_ids), vectors.matrix(), vector_assignment(groups))
logits = lm(inputs_embeds=embeds, attention_mask=attention_mask).logits
```

## Repository structure

```
stave/
├── core.py          token groups, readout and context vectors, embedding update
├── lmm.py           prompts, token groups, training, and evaluation for the LMMs
├── llm.py           prompts, token groups, training, and evaluation for the base LLMs
├── llm_chat.py      chat prompts, token groups, training, and evaluation for the instruction-tuned LLMs
├── tasks.py         the 18 text tasks
├── data/            VQAv2, OK-VQA, and COCO builders
└── metrics/         VQA accuracy, OK-VQA stemming, CIDEr
configs/             one configuration per reported entry
splits/              training, validation, and test items
scripts/             training and evaluation entry points
```

## Acknowledgments

The evaluation code follows the [VQA evaluation tools](https://github.com/GT-Vision-Lab/VQA), [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) (OK-VQA stemming), [pycocoevalcap](https://github.com/salaniz/pycocoevalcap) (CIDEr), and [icl_task_vectors](https://github.com/roeehendel/icl_task_vectors) (text tasks). The LMM prompts follow [MimIC](https://github.com/Kamichanw/MimIC). We thank the authors for releasing their code and data.

## Citation

If you find this work useful, please cite:

```bibtex
@article{ding2026two,
  title={Two Vectors Replace In-Context Demos: Structured Task Adaptation via Embeddings},
  author={Ding, Xi and Shi, Naichen and Zhang, Jiawei},
  journal={arXiv preprint arXiv:2610.07572},
  year={2026}
}
```
