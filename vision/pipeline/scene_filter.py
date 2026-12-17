"""
Scene-Cut & Tactical-Camera Gate.

Supports both:
  - Dedicated full-pitch tactical camera footage (passes seamlessly as Clip 0)
  - Broadcast match highlight summaries (detects hard shot cuts via HSV histogram
    correlation, segments clips, and filters out close-ups / crowd / studio frames).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class FrameSceneInfo:
    clip_id: int
    is_new_clip: bool
    green_ratio: float
    hist_corr: float
    is_tactical_view: bool


class SceneAndCameraGate:
    """Evaluates each sampled frame for green pitch dominance and shot-cut boundaries."""

    def __init__(
        self,
        min_green_ratio: float = 0.25,
        min_players: int = 6,
        cut_hist_corr: float = 0.68,
    ) -> None:
        self.min_green_ratio = float(min_green_ratio)
        self.min_players = int(min_players)
        self.cut_hist_corr = float(cut_hist_corr)
        self._prev_hist: Optional[np.ndarray] = None
        self._clip_id: int = 0

    @staticmethod
    def compute_green_ratio_and_hist(frame_bgr: np.ndarray) -> Tuple[float, np.ndarray]:
        """Compute fraction of pitch-green pixels and normalized HS histogram."""
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        lower_green = np.array([26, 32, 32], dtype=np.uint8)
        upper_green = np.array([88, 255, 255], dtype=np.uint8)
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        green_ratio = float(np.count_nonzero(green_mask)) / float(green_mask.size)

        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return green_ratio, hist

    def evaluate(self, frame_bgr: np.ndarray, detected_people_count: int) -> FrameSceneInfo:
        """
        Evaluate whether `frame_bgr` is a tactical wide/medium pitch frame
        and whether a scene cut occurred since the previous evaluated frame.
        """
        green_ratio, hist = self.compute_green_ratio_and_hist(frame_bgr)
        is_new_clip = False
        hist_corr = 1.0

        if self._prev_hist is not None:
            hist_corr = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL))
            if hist_corr < self.cut_hist_corr:
                self._clip_id += 1
                is_new_clip = True

        self._prev_hist = hist
        is_tactical_view = (
            green_ratio >= self.min_green_ratio
            and detected_people_count >= self.min_players
        )
        return FrameSceneInfo(
            clip_id=self._clip_id,
            is_new_clip=is_new_clip,
            green_ratio=round(green_ratio, 4),
            hist_corr=round(hist_corr, 4),
            is_tactical_view=is_tactical_view,
        )
