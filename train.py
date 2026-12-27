"""Train DLTPKT on the processed Statics dataset."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dltpkt.data import iter_data, load_statics
from dltpkt.metrics import evaluate
from dltpkt.model import DLTPKT, initialize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-seq-len", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--num-concepts", type=int, default=5)
    parser.add_argument("--gcn-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--l2-weight", type=float, default=1e-6)
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> dict[str, float]:
    if min(args.epochs, args.patience, args.gcn_layers) < 1:
        raise ValueError("Epochs, patience and propagation depth must be positive")
    device = resolve_device(args.device)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    qs, graph, splits = load_statics(args.data_dir, args.max_seq_len, args.min_seq_len)
    config = {
        "embed_dim": args.embed_dim,
        "num_concepts": args.num_concepts,
        "gcn_layers": args.gcn_layers,
    }
    model = DLTPKT(qs, device, skill_prior=graph, **config).to(device)
    initialize(model, args.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_weight)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "DLTPKT_statics_best.pth"
    best_auc, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y, mask in iter_data(splits["train"], args.batch_size, rng):
            optimizer.zero_grad(set_to_none=True)
            pred = model(*(v.to(device) for v in x))
            loss = F.binary_cross_entropy(pred[mask.to(device)], y.to(device)[mask.to(device)])
            loss.backward()
            optimizer.step()
            model.project_()
        valid = evaluate(model, splits["valid"], args.batch_size)
        print(f"Epoch {epoch:03d} valid_auc={valid['auc']:.8f}", flush=True)
        if valid["auc"] > best_auc:
            best_auc, best_epoch = valid["auc"], epoch
            torch.save(
                {
                    "net": model.state_dict(),
                    "epoch": epoch,
                    "seed": args.seed,
                    "config": config,
                    "max_len": args.max_seq_len,
                    "min_len": args.min_seq_len,
                },
                checkpoint,
            )
        elif epoch - best_epoch >= args.patience:
            break
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["net"])
    results = evaluate(model, splits["test"], args.batch_size)
    with (args.output_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        row = dict(model="DLTPKT", dataset="statics", epoch=best_epoch, **results)
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Selected epoch {best_epoch} by validation AUC. Test metrics: {results}")
    return results


if __name__ == "__main__":
    train(parse_args())
