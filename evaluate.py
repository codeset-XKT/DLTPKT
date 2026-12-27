"""Evaluate a trained DLTPKT checkpoint on the Statics test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dltpkt.data import load_statics
from dltpkt.metrics import evaluate
from dltpkt.model import DLTPKT
from train import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/DLTPKT_statics_best.pth"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embed-dim", type=int)
    parser.add_argument("--num-concepts", type=int)
    parser.add_argument("--gcn-layers", type=int)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Missing {args.checkpoint}. Run train.py first.")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "net" not in state or "skill_projection.weight" not in state["net"]:
        raise ValueError("Incompatible checkpoint. Train the current DLTPKT version first.")
    qs, graph, splits = load_statics(
        args.data_dir, state.get("max_len", 200), state.get("min_len", 3)
    )
    config = state.get("config", {"embed_dim": 64, "num_concepts": 5, "gcn_layers": 2})
    for key in config:
        if getattr(args, key) not in (None, config[key]):
            raise ValueError(f"{key} does not match the checkpoint")
    if not torch.equal(graph, state["net"]["skill_prior"]):
        raise ValueError("Training graph differs from the checkpoint")
    model = DLTPKT(qs, device, skill_prior=graph, **config).to(device)
    model.load_state_dict(state["net"])
    print(json.dumps(evaluate(model, splits["test"], args.batch_size), indent=2))


if __name__ == "__main__":
    main(parse_args())
