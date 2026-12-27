"""Metrics on unpadded next-response targets."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import iter_data


def binary_metrics(labels, scores):
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(scores, dtype=np.float64)
    return {
        "auc": float(roc_auc_score(y, p)),
        "acc": float(np.mean((p >= 0.5) == y)),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "n": len(p),
    }


@torch.no_grad()
def evaluate(model, split, batch_size):
    model.eval()
    labels, scores = [], []
    device = model.ques_embed.device
    for x, y, mask in iter_data(split, batch_size):
        p = model(*(v.to(device) for v in x))
        labels.append(y[mask])
        scores.append(p[mask.to(device)].cpu())
    return binary_metrics(torch.cat(labels).numpy(), torch.cat(scores).numpy())
