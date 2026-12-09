<!-- riboloop:header (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/banners/riboloop.webp" alt="RiboLoop" width="100%"></a>
</p>
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/badges/page.svg" alt="Project page: open" height="24"></a>
  <a href="https://riboloop-demo.hf.space"><img src="https://pa-interp.github.io/riboloop/brand/badges/demo.svg" alt="Demo: try it" height="24"></a>
  <a href="https://arxiv.org/abs/2612.12434"><img src="https://pa-interp.github.io/riboloop/brand/badges/paper.svg" alt="Paper: arXiv" height="24"></a>
  <a href="https://github.com/mbzuai-pai/RiboLoop"><img src="https://pa-interp.github.io/riboloop/brand/badges/code.svg" alt="Code: GitHub" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42"><img src="https://pa-interp.github.io/riboloop/brand/badges/models.svg" alt="Models: Hugging Face" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3"><img src="https://pa-interp.github.io/riboloop/brand/badges/datasets.svg" alt="Datasets: Hugging Face" height="24"></a>
</p>
<!-- /riboloop:header -->

# RiboLoop

RiboLoop models are RNA language models that reuse the same Transformer weights over several recurrent
steps. **Alpha** loops one shared block K times, so a single model runs at any depth. **Beta** loops a
shared Core between a Prelude and a Coda for a fixed T = 5 steps. Both are trained with masked language
modeling on non-coding RNA and give nucleotide- and sequence-level embeddings.

This repository contains the model code for inference. The weights and datasets are available from
[the RiboLoop team on Hugging Face](https://huggingface.co/mbzuai-pai-lab).

This is the main entry point for the RiboLoop release. Start here for inference, and use the companion
repositories for evaluation and interpretation.

| Resource | Contents |
|---|---|
| **RiboLoop** (this repository) | RNA model inference, tokenization, embeddings and masked-nucleotide prediction |
| [RiboLoop-Bench](https://github.com/mbzuai-pai/RiboLoop-Bench) | Seven benchmarks, evaluation protocols and dataset loading |
| [RiboLoop-SAE](https://github.com/mbzuai-pai/RiboLoop-SAE) | Eleven sparse autoencoders, feature extraction, SAE training and concept analysis |
| [SAEFlow](https://github.com/mbzuai-pai/saeflow) | The streaming SAE training library used by RiboLoop-SAE |
| [Models and datasets](https://huggingface.co/mbzuai-pai-lab) | Four foundation models, eleven SAEs, benchmark data, SAE sequences and concepts |

[Models](#models) · [Installation](#installation) · [Quick start](#quick-start) · [Usage](#usage) · [Data](#data) · [Cookbooks](#cookbooks) · [License](#license) · [Citation](#citation) · [Resources](#project-resources)

## Models

| Model | Hugging Face ID | Parameters | Architecture | Hidden size | Depth |
|---|---|---:|---|---:|---|
| Alpha 10M | `mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base` | 9.4M | 1 shared block | 640 | K = 12 by default; trained on K = 4–20 |
| Alpha 100M | `mbzuai-pai-lab/RiboLoop-FM-100M-Alpha-Base` | 99.5M | 1 shared block | 2048 | K = 12 by default; trained on K = 4–16 |
| Beta 33M | `mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base` | 33.7M | Prelude 1, Core 2, Coda 1 blocks | 768 | T = 5 |
| Beta 160M | `mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base` | 158.5M | Prelude 1, Core 6, Coda 1 blocks | 1280 | T = 5 |

All models use a 25-token RNA vocabulary (shared with RNA-FM) and accept up to 1,022 nucleotides. Alpha 10M is
the smallest and fastest; start with it to try things out. Weights load in float32; on a GPU, pass
`dtype=torch.bfloat16` to `from_pretrained` for faster inference.

## Installation

Python 3.10 or newer with PyTorch 2.6 or newer for your hardware, then:

```bash
git clone https://github.com/mbzuai-pai/RiboLoop.git
cd RiboLoop
python -m pip install -e .
```

The models work with transformers 4.57.6 and 5.x.

## Quick start

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

checkpoint = "mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(checkpoint, trust_remote_code=True).eval()

inputs = tokenizer("AUACGUAGGUGACAAGCGUUAGCUUACG", return_tensors="pt")
with torch.inference_mode():
    output = model(**inputs, k=12)
print(output.logits.shape)  # [1, 30, 25]
```

The tokenizer adds `<cls>` and `<eos>` around the sequence and converts T to U.

## Usage

### Embeddings

```python
from riboloop import extract_embeddings

embeddings = extract_embeddings(model, tokenizer, ["ACGUACGU", "GGCAUUGC"], k=12)
embeddings.token_embeddings  # [2, 10, 640]: one vector per token, padded
embeddings.nucleotide_mask  # [2, 10]: True at nucleotides, False at special tokens and padding
embeddings.sequence_embeddings  # [2, 640]: mean over the nucleotides
```

Inputs longer than 1,022 nucleotides are truncated.

### Depth

Alpha takes `k`, the number of recurrent steps, in both `model(...)` and `extract_embeddings(...)`. Without
`k` it runs at its default depth (`model.config.inference_k`, 12). Any `k` runs; the table lists the depths
each model was trained on.

Beta runs at its fixed depth: call `model(**inputs)` and `extract_embeddings(model, tokenizer, sequences)`
without `k`.

### Many sequences

`scripts/inference/extract_embeddings.py` embeds a FASTA file or a text file with one RNA per line and writes
one `.pt` file:

```bash
python scripts/inference/extract_embeddings.py \
  --checkpoint mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base \
  --input sequences.txt \
  --output embeddings.pt
```

The file holds `sequences`, `k`, `token_embeddings` (one `[length, hidden]` tensor per sequence, nucleotides
only) and `sequence_embeddings` (`[sequences, hidden]`). Longer inputs are truncated to their first 1,022
nucleotides, and the script says how many. Run it with `--help` for the batch size, depth, device and maximum
length. `scripts/inference/demo.py --checkpoint <model>` prints the output shapes for one sequence.

### Trained heads

[`mbzuai-pai-lab/RiboLoop-Heads`](https://huggingface.co/mbzuai-pai-lab/RiboLoop-Heads) holds small trained
networks that read these embeddings: secondary structure, function and binding tasks for all four models,
with five training seeds each. `load_head` fetches one by model, group, task and seed, ready to run:

```python
from riboloop.heads import load_head

head = load_head("10M-Alpha", "function", "ncrna_class")  # add seed=44 for another seed
probabilities = head.predict(embeddings.sequence_embeddings)  # [2, 13]
print([head.labels[i] for i in probabilities.argmax(dim=-1)])
```

A head works only with the model it was trained on (`head.model_id`); the Alpha heads were trained at K = 12.
`head(...)` returns the raw outputs and `head.predict(...)` probabilities or values. `head.config` says what the
head reads, what it predicts, what it was trained on and the scores recorded at training. Heads that read one
vector per nucleotide take `embeddings.token_embeddings[i][embeddings.nucleotide_mask[i]]`. `list_heads()` lists
every head, and the card of the heads repository has the table of tasks and scores.

## Data

- [Benchmark datasets](https://github.com/mbzuai-pai/RiboLoop-Bench/blob/main/docs/user/datasets.md): RNAGym,
  RNA-Type, RNA-Scope, RNA-LLM Folding, Stacked 2D, PhyloBench and BindingBench, with the supplied partitions.
- [SAE sequences](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-SAE-Sequence): 1,292,829 training
  windows and 6,387 validation windows for fitting sparse autoencoders on frozen RNA representations.
- [SAE concepts](https://huggingface.co/datasets/mbzuai-pai-lab/RiboLoop-SAE-Concepts): 72 binary and 11 scalar
  concepts with train, validation and test partitions for feature interpretation.

Each dataset card provides fields, sources, terms and a loading example. The code license does not replace
the original data terms.

## Cookbooks

[`cookbooks/`](cookbooks/README.md) has one Jupyter notebook per task, each already run on real RNAs, with the
code to run it on your own sequences:

| Cookbook | What it shows |
|---|---|
| [Embed your RNA](cookbooks/01_embeddings.ipynb) | The four models, embeddings of nucleotides and of whole RNAs, batches, speed, saving to a file |
| [One model at any number of loops](cookbooks/02_loops.ipynb) | Filling in hidden nucleotides, and running RiboLoop-Alpha at any number of loops `k` |
| [Score every mutation, without training](cookbooks/03_mutation_effects.ipynb) | A score for every single-nucleotide change of an RNA, with no head and no mutation data |
| [Use a trained head on your own sequences](cookbooks/04_trained_heads.ipynb) | Finding a head, from a FASTA file to a table, the five seeds, the four models |
| [Predict secondary structure](cookbooks/05_structure.ipynb) | Base-pair maps, dot-bracket strings and the comparison with known structures |
| [Predict what an RNA does](cookbooks/06_function.ipynb) | RNA class, coding potential and the other function heads |
| [Predict protein binding and binding sites](cookbooks/07_interactions.ipynb) | 22 RNA-binding proteins along a transcript, and contacts for every nucleotide |

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE), for non-commercial use; copyright 2026 Jiahao Zhang and Shiyu Jiang.
Code adapted from RNA-FM and dvlt is listed in [NOTICE](NOTICE), with the license texts in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The model weights are released under CC BY-NC 4.0 (see each
Hugging Face card).

<!-- riboloop:citation (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Citation

If you use RiboLoop in your work, please cite the paper ([arXiv:2612.12434](https://arxiv.org/abs/2612.12434)):

```bibtex
@misc{zhang2026riboloop,
  title         = {RiboLoop: A parameter-efficient and interpretable RNA foundation Model},
  author        = {Jiahao Zhang and Shiyu Jiang and Xinyue Xu and Jiayuan Ding and Hao Wang and Mohsen Guizani and Fakhreddine Karray and Le Song and Chenglong Li and Adrian Weller and Yanjun Li and Lijie Hu},
  year          = {2026},
  eprint        = {2612.12434},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.BM},
  url           = {https://arxiv.org/abs/2612.12434}
}
```

<!-- /riboloop:citation -->

<!-- riboloop:resources (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
## Project resources

| Resource | Where |
|---|---|
| Project page | [pa-interp.github.io/riboloop](https://pa-interp.github.io/riboloop/) |
| Demo | [riboloop-demo.hf.space](https://riboloop-demo.hf.space) |
| Paper | [arXiv:2612.12434](https://arxiv.org/abs/2612.12434) |
| Code | [RiboLoop](https://github.com/mbzuai-pai/RiboLoop) (models and inference) · [RiboLoop-Bench](https://github.com/mbzuai-pai/RiboLoop-Bench) (benchmarks) · [RiboLoop-SAE](https://github.com/mbzuai-pai/RiboLoop-SAE) (sparse autoencoders) · [SAEFlow](https://github.com/mbzuai-pai/saeflow) (general SAE training) |
| Models | [Foundation models](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42) · [Sparse autoencoders](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sparse-autoencoders-6b0728d5ab380775445fd420) · [Trained heads](https://huggingface.co/mbzuai-pai-lab/RiboLoop-Heads) |
| Datasets | [Benchmark datasets](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3) · [SAE sequences and concepts](https://huggingface.co/collections/mbzuai-pai-lab/riboloop-sae-datasets-6b0728db37477c9c532573ce) |

<!-- /riboloop:resources -->
