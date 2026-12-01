"""Trainable reference adaptations with a shared segmentation interface."""

from .dense import SCL, SCNN, UNet
from .structured import UFLD, CLRNet, CondLaneNet, LaneATT

BASELINES = {
    "scnn": SCNN,
    "scl": SCL,
    "unet": UNet,
    "clrnet": CLRNet,
    "condlanenet": CondLaneNet,
    "laneatt": LaneATT,
    "ufld": UFLD,
}
