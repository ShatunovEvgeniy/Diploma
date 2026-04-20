# === FILE: src/models/__init__.py ===
"""Models module for Few-Shot Object Detection with YOLOv5 Dual-Head."""

from .yolov5_dual_head import YOLOv5DualHead
from .proto_head import ProtoHead
from .losses import (
    CIoULoss,
    BCEWithLogitsLoss,
    CombinedLossStandard,
    CombinedLossFSL,
)

__all__ = [
    "YOLOv5DualHead",
    "ProtoHead",
    "CIoULoss",
    "BCEWithLogitsLoss",
    "CombinedLossStandard",
    "CombinedLossFSL",
]
