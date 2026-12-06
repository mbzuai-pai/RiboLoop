<!-- riboloop:header (made by the RiboLoop brand kit; change release/pieces.json there, not this block) -->
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/banners/riboloop.webp" alt="RiboLoop" width="100%"></a>
</p>
<p align="center">
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/badges/page.svg" alt="Project page: open" height="24"></a>
  <a href="https://riboloop-demo.hf.space"><img src="https://pa-interp.github.io/riboloop/brand/badges/demo.svg" alt="Demo: try it" height="24"></a>
  <a href="https://pa-interp.github.io/riboloop/"><img src="https://pa-interp.github.io/riboloop/brand/badges/paper.svg" alt="Paper: coming soon" height="24"></a>
  <a href="https://github.com/mbzuai-pai/RiboLoop"><img src="https://pa-interp.github.io/riboloop/brand/badges/code.svg" alt="Code: coming soon" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-foundation-models-6b0728d48b18b4207d600c42"><img src="https://pa-interp.github.io/riboloop/brand/badges/models.svg" alt="Models: coming soon" height="24"></a>
  <a href="https://huggingface.co/collections/mbzuai-pai-lab/riboloop-benchmark-datasets-6b0728d955f90e6d55059fa3"><img src="https://pa-interp.github.io/riboloop/brand/badges/datasets.svg" alt="Datasets: coming soon" height="24"></a>
</p>
<!-- /riboloop:header -->

# RiboLoop cookbooks

Each cookbook is a Jupyter notebook that teaches one task step by step, on real RNAs, with the code to run it on
your own sequences. The notebooks are shipped already run on one GPU, so you can read the results and figures here
before you run anything.

| Cookbook | What it shows | Models and heads |
|---|---|---|
| [Embed your RNA](01_embeddings.ipynb) | The four models, embeddings of nucleotides and of whole RNAs, batches, speed, saving to a file | RiboLoop-Alpha (10M); the speed table loads all four |
| [One model at any number of loops](02_loops.ipynb) | Filling in hidden nucleotides, and running RiboLoop-Alpha at any number of loops `k` | RiboLoop-Alpha (10M) |
| [Score every mutation, without training](03_mutation_effects.ipynb) | A score for every single-nucleotide change of an RNA, with no head and no mutation data | RiboLoop-Beta (160M) |
| [Use a trained head on your own sequences](04_trained_heads.ipynb) | Finding a head, from a FASTA file to a table, heads that answer per nucleotide, the five seeds, the four models | All four models; the RNA-class and paired-nucleotide heads |
| [Predict secondary structure](05_structure.ipynb) | Base-pair maps, dot-bracket strings and the comparison with known structures | RiboLoop-Beta (160M); the structure heads |
| [Predict what an RNA does](06_function.ipynb) | RNA class, coding potential, ribosome loading and the other function heads | RiboLoop-Beta (160M); the ten function heads |
| [Predict protein binding and binding sites](07_interactions.ipynb) | 22 RNA-binding proteins along a transcript, and contacts for every nucleotide | RiboLoop-Beta (160M); the interaction heads |

Start with the first one if you are new to RiboLoop, and with the fourth if you came for the trained heads.

## Run them

From the repository's root:

```bash
python -m pip install -e ".[cookbooks]"
jupyter lab cookbooks
```

The first run of a notebook downloads the models and heads it uses from Hugging Face (`hf auth login` with an
account that has access). Every notebook runs on a CPU in a minute or two; a GPU is faster. The trained heads are
described in the card of [`mbzuai-pai-lab/RiboLoop-Heads`](https://huggingface.co/mbzuai-pai-lab/RiboLoop-Heads),
and `riboloop.heads.list_heads()` lists them from code.
