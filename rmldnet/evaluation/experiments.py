"""Seed matrices, ablations, paired statistics, and held-out target evaluation."""

import math
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t

from ..config import DataConfig
from ..datasets import read_splits
from ..datasets.integrity import check_splits
from ..datasets.preprocessing import read_rgb
from ..datasets.records import root_path
from ..training.checkpoint import read_checkpoint
from ..training.trainer import train
from .runner import evaluate


def summary(scores):
    values = np.asarray(scores, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Provide at least one finite run result")
    mean = float(values.mean())
    if len(values) == 1:
        return {"n": 1, "mean": mean, "sd": None, "ci95": None}
    sd = float(values.std(ddof=1))
    radius = float(t.ppf(0.975, len(values) - 1)) * sd / math.sqrt(len(values))
    return {"n": len(values), "mean": mean, "sd": sd, "ci95": [mean - radius, mean + radius]}


def paired_summary(a, b):
    if a.keys() != b.keys():
        raise ValueError("Run identifiers must match for paired comparison")
    return summary([a[key] - b[key] for key in sorted(a)])


def ablation_plan():
    return [
        {
            "id": f"fpn{int(fpn)}-defog{int(fog)}-track{int(track)}",
            "fpn": fpn,
            "defog": fog,
            "tracking": track,
        }
        for fpn, fog, track in product((False, True), repeat=3)
    ]


def reproducible_grid(
    config,
    *,
    models,
    seeds,
    rates,
    out,
    device,
    evaluate_split="val",
    fpn_values=None,
    fog_values=None,
    sequence=False,
):
    fpn_values = fpn_values if fpn_values is not None else [config.model.fpn]
    fog_values = fog_values if fog_values is not None else [config.model.defog]
    if evaluate_split != "val" and len(rates) > 1:
        raise ValueError("Hyperparameter sweeps must tune on validation only")
    reports, grouped = [], defaultdict(dict)
    if any(
        len(set(items)) != len(items) for items in (models, seeds, rates, fpn_values, fog_values)
    ):
        raise ValueError("Experiment grid contains duplicate conditions")
    for name, rate, fpn, fog, seed in product(models, rates, fpn_values, fog_values, seeds):
        identity = f"{name}-lr{rate}-fpn{int(fpn)}-defog{int(fog)}"
        folder = Path(out) / identity / f"seed{seed}"
        model = replace(
            config.model,
            name=name,
            fpn=fpn,
            defog=fog,
            pretrained=config.model.pretrained and name == "rmldnet",
        )
        training = replace(config.training, seed=seed, lr=rate, output=str(folder))
        condition = replace(config, model=model, training=training)
        train(condition, device)
        for tracked in (False, True) if sequence else (False,):
            result = evaluate(
                folder / "best.pt",
                condition.data,
                evaluate_split,
                device,
                sequence=sequence,
                track=tracked,
            )
            key = f"{identity}-track{int(tracked)}"
            grouped[key][seed] = result["instances"]["f1"]
            reports.append(
                {
                    "condition": key,
                    "seed": seed,
                    "report": result,
                    "checkpoint": str(folder / "best.pt"),
                }
            )
    return {
        "runs": reports,
        "f1_by_condition": {
            name: summary(list(values.values())) for name, values in grouped.items()
        },
    }


def domain_test(checkpoint, source_data, target_data, device="auto", target_split="test"):
    payload = read_checkpoint(checkpoint)
    partitions = read_splits(source_data)

    original = DataConfig(**payload["config"]["data"])
    source = check_splits(partitions, source_data.root, hash_images=original.name == "foggylane")
    fingerprints = {key: value["fingerprint"] for key, value in source["splits"].items()}
    if source["errors"] or fingerprints != payload["split_fingerprints"]:
        raise ValueError("Source manifests do not match checkpoint training provenance")
    source_spec, supplied_spec = asdict(original), asdict(source_data)
    for key in ("root", "manifests"):
        source_spec.pop(key)
        supplied_spec.pop(key)
    if source_spec != supplied_spec:
        raise ValueError("Source dataset settings differ from the checkpoint configuration")
    target = read_splits(target_data)[target_split]
    source_root = Path(source_data.root).resolve()
    target_root = Path(target_data.root).resolve()

    def signatures(rows, root):
        groups = {row.source for row in rows if row.source}
        hashes = set()
        for row in rows:
            for path in (row.image, row.clean):
                if path:
                    pixels = read_rgb(root_path(root, path))
                    hashes.add(sha256(str(pixels.shape).encode() + pixels.tobytes()).digest())
        return groups, hashes

    seen = [row for split in ("train", "val") for row in partitions[split]]
    source_groups, source_hashes = signatures(seen, source_root)
    target_groups, target_hashes = signatures(target, target_root)
    if source_groups & target_groups or source_hashes & target_hashes:
        raise ValueError(
            "Source and target overlap by acquisition provenance or exact decoded pixels"
        )
    result = evaluate(checkpoint, target_data, target_split, device)
    return {
        "source": source_data.name,
        "target": result,
        "overlap_checks": ["supplied source identifiers", "exact decoded RGB pixels"],
    }
