# DLTPKT

Official implementation accompanying the manuscript **DLTPKT: Interpretable
Knowledge Tracing for Dynamic Learning Transfer Process**. This repository
contains the release-oriented main experiment code on the processed
**Statics** dataset.

## Overview

Unlike interpretable knowledge tracing methods that mainly explain why a
prediction is made at a specific decision moment, DLTPKT focuses on how the
learner's cognitive states evolve throughout continuous learning. It models
dynamic learning transfer as four connected phases:

- **Perception:** identifies local transfer clues from interaction-triggered
  cognitive changes.
- **Induction:** consolidates these clues into dynamic transfer capabilities at
  the skill layer and the latent big-concept layer.
- **Transfer:** models the propagation, aggregation, and radiation of knowledge
  states along hierarchical structures.
- **Adjustment:** adaptively updates cognitive states using interaction
  feedback and time-aware forgetting effects.

This process-level interpretation chain is complemented by hierarchical
mastery readouts and ability-difficulty matching for next-response prediction.

## Framework (original illustration)

![DLTPKT framework](assets/framework.png)

## Repository Structure

```text
DLTPKT/
|-- assets/framework.png
|-- checkpoints/
|   `-- DLTPKT_statics_best.pth  # legacy reference checkpoint
|-- data/statics/
|   |-- attribute/
|   |-- encode/
|   |-- graph/ques_skill.csv
|   `-- train_test/
|       |-- train_all_feature.txt
|       `-- test_all_feature.txt
|-- dltpkt/
|   |-- data.py
|   |-- metrics.py
|   `-- model.py
|-- docs/architecture.md
|-- evaluate.py
|-- requirements.txt
`-- train.py
```

## Environment

Python 3.9 or later is recommended.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build for GPU training. The training script
defaults to CUDA; pass `--device cpu` when running without a GPU.

## Train

```bash
python train.py
```

Useful options:

```bash
python train.py --device cuda --epochs 50 --batch-size 32
python train.py --device cpu --epochs 1 --batch-size 8
```

The loader reconstructs the original order of the 331 histories in the two
bundled files and applies a fixed learner split (seed 714). Training uses
199 learners, validation uses 66, and testing uses 66. The file names reflect
the old split. Only training histories contribute to the skill graph and
spectral initialization. See [architecture notes](docs/architecture.md).

Defaults include 64 embedding dimensions, 5 latent concepts, 2 propagation
steps, and Adam with learning rate 0.003. The default training seed, 44,
had the highest validation AUC among seeds 42 through 46 on Statics.
Use `--seed` to run an individual seed with the same split. Training stops
after 6 epochs without improvement in validation AUC or after 50 epochs.
The script restores the best validation checkpoint before evaluating the
test split and writes the checkpoint and `results.csv` to `outputs/`.
The legacy checkpoint under `checkpoints/` uses an earlier architecture.
Run training first to produce compatible weights.

## Evaluate

After training:

```bash
python evaluate.py
```

To evaluate another compatible checkpoint:

```bash
python evaluate.py --checkpoint path/to/DLTPKT_statics_best.pth
```
