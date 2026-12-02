"""Paired foreground weighting study on the pinned real-image TuSimple pilot."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rmldnet.config import Config, DataConfig, ModelConfig, TrainingConfig
from rmldnet.datasets import read_splits
from rmldnet.datasets.integrity import check_splits
from rmldnet.evaluation.runner import evaluate
from rmldnet.training.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.data.resolve()
    data = DataConfig(
        "tusimple",
        str(root),
        {s: str(root / f"{s}.jsonl") for s in ("train", "val", "test")},
        96,
        160,
        5,
        0.5,
        0.15,
        0.05,
        0.10,
    )
    audit = check_splits(read_splits(data), data.root, hash_images=True)
    if audit["errors"]:
        raise ValueError(audit["errors"])
    results = []
    for seed in (42, 43, 44):
        for weight in (1.0, 4.0):
            run = args.output / f"seed{seed}-weight{weight:g}"
            config = Config(
                ModelConfig(backbone="compact", width=16),
                data,
                TrainingConfig(
                    epochs=24,
                    batch_size=4,
                    seed=seed,
                    lr=0.001,
                    output=str(run),
                    foreground_positive_weight=weight,
                ),
            )
            history = train(config, "cpu")
            reports = {
                s: evaluate(run / "best.pt", data, split=s, device="cpu") for s in ("val", "test")
            }
            results.append(
                {
                    "seed": seed,
                    "weight": weight,
                    "history": history,
                    "config": config.to_dict(),
                    **reports,
                }
            )
            args.output.joinpath("comparison.json").write_text(
                json.dumps({"audit": audit, "runs": results}, indent=2) + "\n", encoding="utf8"
            )
            row = reports["test"]
            print(seed, weight, row["pixels"]["f1"], row["instances"], flush=True)


if __name__ == "__main__":
    main()
