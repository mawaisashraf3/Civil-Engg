"""Deterministic epoch training and validation with resumable optimizer state."""

import json
import math
from dataclasses import replace
from pathlib import Path

import torch
from filelock import FileLock, Timeout
from torch.utils.data import DataLoader

from ..config import parse_config
from ..datasets import read_splits
from ..datasets.integrity import check_splits
from ..datasets.preprocessing import LaneDataset, collate
from ..evaluation.metrics import Counts
from ..models import build_model
from ..models.layers import resize
from ..runtime import configure_seed, select_device
from .checkpoint import atomic_save, read_checkpoint
from .losses import criterion


def schedule_multiplier(epoch, epochs, warmup):
    warmup = min(warmup, max(0, epochs - 1))
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = min(1, (epoch - warmup) / max(1, epochs - warmup - 1))
    return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2


def data_loader(dataset, settings, epoch, training, cuda):
    generator = torch.Generator().manual_seed(settings.seed + epoch)
    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=training,
        num_workers=settings.workers,
        collate_fn=collate,
        generator=generator,
        pin_memory=cuda,
    )


def run_epoch(model, loader, device, settings, *, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals, counts, n = {}, Counts(), 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key != "record"
            }
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, enabled=settings.amp and device.type == "cuda"
            ):
                outputs = (
                    model(batch["image"], defog_only=True)
                    if settings.phase == "defog"
                    else model(batch["image"])
                )
                loss, terms = criterion(outputs, batch, settings)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss encountered")
            if training:
                scaler.scale(loss).backward()
                if settings.grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            num = len(batch["image"])
            n += num
            for key, value in {"loss": loss, **terms}.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * num
            if not training and "logits" in outputs:
                truth = batch["instances"] > 0
                pred = resize(outputs["logits"], truth.shape[-2:])[:, 0] >= 0
                counts.update(pred.cpu().numpy(), truth.cpu().numpy())
    if not n:
        raise ValueError("Empty data loader")
    return {
        **{k: v / n for k, v in totals.items()},
        "samples": n,
        **({"pixels": counts.segmentation()} if not training and settings.phase == "joint" else {}),
    }


def train(config, device_name="auto", resume=None, initialize=None, progress=None):
    output = Path(config.training.output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".training.lock", timeout=0):
            return train_run(config, output, device_name, resume, initialize, progress)
    except Timeout as error:
        raise RuntimeError(f"A training process is already using {output}") from error


def train_run(config, output, device_name, resume, initialize, progress):
    if resume and initialize:
        raise ValueError("Choose checkpoint recovery or weight initialization")
    settings = config.training
    if settings.gradient_checkpointing and (
        config.model.name != "rmldnet" or settings.phase != "joint"
    ):
        raise ValueError("Gradient checkpointing requires joint RMLDNet training")
    if settings.phase == "defog" and (config.model.name != "rmldnet" or not config.model.defog):
        raise ValueError("Defog-only phase requires RMLDNet with defog enabled")
    if settings.phase == "defog" and config.data.name == "foggylane":
        raise ValueError(
            "Pretrain with synthetic fog over clear imagery, then use joint FoggyLane adaptation"
        )
    splits = read_splits(config.data)
    if not {"train", "val"} <= splits.keys():
        raise ValueError("Training requires train and validation manifests")
    if config.data.name == "foggylane" and "test" not in splits:
        raise ValueError("Provide a FoggyLane test manifest to verify its exclusion")
    if config.data.name == "foggylane" and any(
        not row.source for rows in splits.values() for row in rows
    ):
        raise ValueError("FoggyLane adaptation requires original source drive/video identifiers")
    audit = check_splits(splits, config.data.root, hash_images=config.data.name == "foggylane")
    if audit["errors"]:
        raise ValueError("Invalid data partitions: " + "; ".join(audit["errors"][:5]))
    fingerprint = {name: part["fingerprint"] for name, part in audit["splits"].items()}
    device = select_device(device_name)
    configure_seed(settings.seed, settings.deterministic)
    model_spec = replace(config.model, pretrained=False) if resume or initialize else config.model
    model = build_model(model_spec).to(device)
    if settings.gradient_checkpointing:
        model.encoder.checkpoint_blocks = True
    if initialize:
        initial = read_checkpoint(initialize)
        if initial["config"]["model"]["name"] != config.model.name:
            raise ValueError("Initialization checkpoint has a different model name")
        model.load_state_dict(initial["model"])
    if settings.phase == "defog":
        model.requires_grad_(False)
        model.defogger.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=settings.lr,
        weight_decay=settings.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=settings.amp and device.type == "cuda")
    latest = output / "latest.pt"
    if latest.exists() and not resume:
        raise FileExistsError(f"Existing run at {output}. Use a new output directory or resume.")
    best, history = math.inf, []
    if resume:
        restore = read_checkpoint(resume)
        previous = parse_config(restore["config"]).to_dict()
        current = config.to_dict()
        for key in ("output", "workers", "epochs"):
            previous["training"].pop(key)
            current["training"].pop(key)
        if previous != current or restore["split_fingerprints"] != fingerprint:
            raise ValueError("Recovery requires matching configuration and split fingerprints")
        model.load_state_dict(restore["model"])
        optimizer.load_state_dict(restore["optimizer"])
        scaler.load_state_dict(restore["scaler"])
        best, history = restore["best"], restore["history"]
    datasets = {
        name: LaneDataset(
            splits[name],
            config.data,
            train=name == "train",
            seed=settings.seed,
            force_fog=settings.phase == "defog",
        )
        for name in ("train", "val")
    }
    for epoch in range(len(history), settings.epochs):
        configure_seed(settings.seed + epoch, settings.deterministic)
        datasets["train"].epoch = epoch
        lr = settings.lr * schedule_multiplier(epoch, settings.epochs, settings.warmup_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loaders = {
            name: data_loader(dataset, settings, epoch, name == "train", device.type == "cuda")
            for name, dataset in datasets.items()
        }
        update = run_epoch(
            model, loaders["train"], device, settings, optimizer=optimizer, scaler=scaler
        )
        validation = run_epoch(model, loaders["val"], device, settings)
        history.append(
            {"epoch": epoch + 1, "learning_rate": lr, "train": update, "val": validation}
        )
        improved = validation["loss"] < best
        best = min(best, validation["loss"])
        payload = {
            "version": 1,
            "config": config.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best": best,
            "split_fingerprints": fingerprint,
            "runtime": {"torch": str(torch.__version__), "device": str(device)},
        }
        if improved:
            atomic_save(payload, output / "best.pt")
        atomic_save(payload, latest)
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf8")
        if progress:
            progress(history[-1])
    return history
