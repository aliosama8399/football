"""
Abstract Provider Interfaces & Factory for Tactical Vision Models.

Matches the Strategy + Factory pattern used in `rag/providers/base.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class BaseDetectorProvider(ABC):
    """Strategy interface for football object detection and multi-object tracking."""

    @abstractmethod
    def detect_raw_batch(self, frames_bgr: List[np.ndarray]) -> List[Any]:
        """Run batched raw detection without updating stateful tracker yet."""

    @abstractmethod
    def track_from_raw(
        self,
        res: Any,
        is_new_clip: bool = False,
    ) -> Tuple[List[Any], List[Any], List[Any], Optional[Any]]:
        """Run tracking/filtering on a raw detection output."""

    @abstractmethod
    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        is_new_clip: bool = False,
    ) -> Tuple[List[Any], List[Any], List[Any], Optional[Any]]:
        """Detect and track players, goalkeepers, referees, and ball on a single frame."""

    @abstractmethod
    def reset_tracker(self) -> None:
        """Reset stateful tracking history at shot-cut boundaries."""

    @abstractmethod
    def release(self) -> None:
        """Release model weights and free GPU VRAM."""


class BaseHomographyProvider(ABC):
    """Strategy interface for camera-to-pitch metric calibration [105m x 68m]."""

    @abstractmethod
    def get_homography(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        clip_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Return (H_img_to_pitch, H_pitch_to_img, source_tag)."""

    @abstractmethod
    def release(self) -> None:
        """Release keypoint model resources and free GPU VRAM."""


def get_detector_provider(
    model_key: str = "football_yolo11m",
    detector_cls: Optional[type] = None,
    **kwargs: Any,
) -> BaseDetectorProvider:
    """Factory returning a configured detector/tracker provider instance."""
    from vision.pipeline.detector_tracker import FootballDetectorTracker

    target_cls = detector_cls or FootballDetectorTracker
    return target_cls(model_key=model_key, **kwargs)
