# DLTPKT

Official implementation accompanying the manuscript **DLTPKT: Interpretable
Knowledge Tracing for Dynamic Learning Transfer Process**. This repository
contains the release-oriented main experiment code on the processed
**Statics** dataset.

## Overview

DLTPKT traces how a response changes estimated mastery and how that change
propagates to related skills. It maintains knowledge states and transfer
states at two levels, skills and latent big concepts.

## Framework

![DLTPKT architecture with two representation levels, four transfer phases and the prediction head](assets/framework.png)

The skill graph is initialized from adjacent interactions in the training
histories. Spectral clustering initializes the skill-to-concept assignments.
Both the graph and the assignments are optimized during training.

1. **Perception** compares the skill and concept contexts before and after
   the current response to identify local transfer cues.
2. **Induction** integrates those cues into the transfer states and computes
   directed transfer coefficients at both levels.
3. **Transfer** weights the learned structure by the current coefficients,
   propagates knowledge states, and uses a gate to blend concept information
   back into the skill states.
4. **Adjustment** applies time-aware forgetting and incorporates the next
   response. The resulting pair of states supplies the next perception step.

After transfer and before observing the next response, the model predicts
correctness by matching estimated ability to item difficulty. Pass
`return_details=True` to the model to inspect skill and concept mastery,
the mastery and residual contributions to ability, and item difficulty.
The [architecture notes](docs/architecture.md) describe the update order,
graph constraints and returned tensors.

## Repository Structure

```text
DLTPKT/
|-- assets/framework.png
|-- checkpoints/
|   `-- DLTPKT_statics_best.pth  # Statics, seed 44, epoch 29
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

Install a CUDA-enabled PyTorch build for GPU training. For CPU training,
pass `--device cpu` to the training script.

## Train

```bash
python train.py
```

To specify the training seed or run a one-epoch CPU check, use

```bash
python train.py --device cuda --seed 44
python train.py --device cpu --epochs 1 --batch-size 8 --output-dir outputs/smoke
```

The loader reconstructs the original order of the 331 histories in the two
bundled files and applies a fixed learner split (seed 714). Training uses
199 learners, validation uses 66, and testing uses 66. The file names reflect
the old split. Only training histories contribute to the skill graph and
spectral initialization.

Defaults include 64 embedding dimensions, 5 latent concepts, 2 propagation
steps, and Adam with learning rate 0.003. The default training seed, 44,
had the highest validation AUC among seeds 42 through 46 on Statics.
Use `--seed` to run an individual seed with the same split. Training stops
after 6 epochs without improvement in validation AUC or after 50 epochs.
The script restores the best validation checkpoint before evaluating the
test split and writes the checkpoint and `results.csv` to `outputs/`.

## Evaluate

To evaluate the bundled [Statics checkpoint](checkpoints/DLTPKT_statics_best.pth)
without training, run

```bash
python evaluate.py --checkpoint checkpoints/DLTPKT_statics_best.pth
```

The checkpoint was selected by validation AUC at epoch 29 of seed 44.
On the 20,238 test predictions, this run achieved AUC 0.905394 and
accuracy 0.866884.

To evaluate your own training run, use `python evaluate.py`. By default it
loads `outputs/DLTPKT_statics_best.pth`. Use `--checkpoint` for a different
output path.
