from .baselines import BASELINES
from .rmldnet import RMLDNet


def build_model(config):
    """Create a fresh model. Checkpoint loaders control weight initialization."""
    if config.name == "rmldnet":
        return RMLDNet(config)
    if config.name not in BASELINES:
        raise ValueError(f"Unknown model {config.name!r}")
    return BASELINES[config.name](config)
