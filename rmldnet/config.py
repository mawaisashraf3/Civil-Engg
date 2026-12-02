"""Typed configuration shared by the CLI, training, and inference."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    name: str = "rmldnet"
    backbone: str = "swin_b"
    width: int = 96
    embedding_dim: int = 6
    defog: bool = True
    fpn: bool = True
    visibility_fusion: bool = True
    pretrained: bool = False

    def __post_init__(self):
        if self.backbone not in {"swin_b", "swin_t", "compact"}:
            raise ValueError("Unknown Swin backbone")
        if self.width < 8 or self.embedding_dim < 2:
            raise ValueError("Model width and embedding dimension are too small")


@dataclass(frozen=True)
class DataConfig:
    name: str = "tusimple"
    root: str = "data/tusimple"
    manifests: dict = field(default_factory=dict)
    height: int = 320
    width: int = 800
    line_width: int = 8
    flip: float = 0.5
    color: float = 0.35
    blur: float = 0.1
    fog: float = 0.25

    def __post_init__(self):
        if min(self.height, self.width) < 32 or self.line_width < 1:
            raise ValueError("Image dimensions must be >= 32 and line width positive")
        if any(not 0 <= p <= 1 for p in (self.flip, self.color, self.blur, self.fog)):
            raise ValueError("Augmentation probabilities must lie in [0, 1]")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 8
    workers: int = 0
    seed: int = 42
    lr: float = 1e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    warmup_epochs: int = 2
    amp: bool = True
    deterministic: bool = True
    gradient_checkpointing: bool = False
    output: str = "runs/rmldnet"
    phase: str = "joint"
    foreground_positive_weight: float = 1.0
    detection_weight: float = 1.0
    embedding_weight: float = 0.5
    iou_weight: float = 0.5
    restoration_weight: float = 0.2

    def __post_init__(self):
        if min(self.epochs, self.batch_size) < 1 or min(self.workers, self.warmup_epochs) < 0:
            raise ValueError("Invalid epochs, batch size, worker count or warmup")
        if not 0 < self.foreground_positive_weight < float("inf"):
            raise ValueError("Foreground positive weight must be finite and positive")
        if self.lr <= 0 or min(self.weight_decay, self.grad_clip) < 0:
            raise ValueError("Invalid optimizer parameters")
        if self.phase not in {"joint", "defog"}:
            raise ValueError("Use phase joint or defog")
        if (
            min(
                self.detection_weight,
                self.embedding_weight,
                self.iou_weight,
                self.restoration_weight,
            )
            < 0
        ):
            raise ValueError("Loss weights must be nonnegative")


@dataclass(frozen=True)
class InferenceConfig:
    threshold: float = 0.45
    cluster_radius: float = 0.8
    min_pixels: int = 12
    max_lanes: int = 10
    tracking: bool = False
    process_noise: tuple = (0.001, 0.008, 0.025, 0.09)
    measurement_noise: tuple = (0.012, 0.06, 0.2)
    initial_noise: tuple = (0.04, 0.15, 0.5, 0.5)
    gate: float = 11.345
    max_misses: int = 4
    min_hits: int = 2
    start_confidence: float = 0.5
    max_gap: float = 0.5

    def __post_init__(self):
        for name, size in (("process_noise", 4), ("measurement_noise", 3), ("initial_noise", 4)):
            values = tuple(getattr(self, name))
            if len(values) != size or min(values) <= 0:
                raise ValueError(f"Invalid {name}, expected {size} positive values")
            object.__setattr__(self, name, values)
        if not 0 < self.threshold < 1 or not 0 <= self.start_confidence <= 1:
            raise ValueError("Invalid confidence threshold")
        if min(self.cluster_radius, self.gate, self.max_gap) <= 0:
            raise ValueError("Invalid clustering or tracking thresholds")
        if min(self.min_pixels, self.max_lanes, self.min_hits) < 1 or self.max_misses < 0:
            raise ValueError("Invalid detection or track lifetime limits")


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def to_dict(self):
        return asdict(self)


def parse_config(values):
    sections = {section.name for section in fields(Config)}
    if not isinstance(values, dict) or values.keys() - sections:
        raise ValueError("Expected model, data, training and inference configuration sections")
    return Config(
        ModelConfig(**values.get("model", {})),
        DataConfig(**values.get("data", {})),
        TrainingConfig(**values.get("training", {})),
        InferenceConfig(**values.get("inference", {})),
    )


def load_config(path):
    if path is None:
        return Config()
    return parse_config(yaml.safe_load(Path(path).read_text(encoding="utf8")) or {})
