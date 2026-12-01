"""Prepare a repeatable synthetic workbench demo."""

import json
from pathlib import Path

from filelock import FileLock

from .config import load_config
from .evaluation.runner import evaluate
from .fixtures import make_fixture
from .training.checkpoint import read_checkpoint
from .training.trainer import train


def prepare_demo(directory, device="cpu"):
    """Create or reuse a compact model and evaluate it on synthetic test frames."""
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "fixture.yaml"
    lock_path = root / ".demo.lock"
    with FileLock(lock_path, timeout=0):
        if not config_path.is_file():
            if any(entry != lock_path for entry in root.iterdir()):
                raise ValueError("Choose an empty directory for a new synthetic demo")
            make_fixture(root)

        config = load_config(config_path)
        run = root / "run"
        manifests = {name: root / f"{name}.jsonl" for name in ("train", "val", "test")}
        if (
            config.model.name != "rmldnet"
            or config.model.backbone != "compact"
            or config.data.name != "canonical"
            or Path(config.data.root).resolve() != root
            or Path(config.training.output).resolve() != run
            or {name: Path(path).resolve() for name, path in config.data.manifests.items()}
            != manifests
        ):
            raise ValueError("The demo directory must contain its own compact synthetic fixture")

        latest = run / "latest.pt"
        resume = latest if latest.is_file() else None
        if resume is None or len(read_checkpoint(resume)["history"]) < config.training.epochs:
            train(config, device, resume=resume)

        checkpoint = run / "best.pt"
        report = evaluate(checkpoint, config.data, device=device)
        report_path = root / "evaluation.json"
        report_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return {
            "config": str(config_path),
            "checkpoint": str(checkpoint),
            "sample": str(root / "test" / "000.png"),
            "report": str(report_path),
        }
