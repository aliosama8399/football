"""
Hybrid Unsupervised Team Extraction Engine.

Combines:
  - Mostafa-Nafie HSV grass background masking inside player torso crops
  - TactAI corner-pixel clustering fallback + per-track temporal team stabilization
  - CIE-LAB jersey color prototypes for shadow/lighting resilience across highlight cuts
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision.pipeline.detector_tracker import TrackedObject

if TYPE_CHECKING:
    from vision.pipeline.detector_tracker import FrameDetections


def _kmeans_2(features: np.ndarray, attempts: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-cluster K-Means via OpenCV (avoids Windows threadpoolctl/OpenBLAS clash)."""
    data = np.ascontiguousarray(features, dtype=np.float32)
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, labels, centers = cv2.kmeans(
        data, 2, None, criteria, attempts, cv2.KMEANS_PP_CENTERS
    )
    return labels.flatten(), centers


class HybridTeamExtractor:
    """Extracts Team 1 (Team A) and Team 2 (Team B) from player kit colors."""

    def __init__(self) -> None:
        self.fitted: bool = False
        self.kmeans: Optional[KMeans] = None
        self.team_lab_centroids: Dict[int, np.ndarray] = {}
        self.team_rgb_colors: Dict[int, List[int]] = {
            1: [0, 255, 102],   # Cyber green default until fitted
            2: [255, 170, 0],   # Amber default until fitted
        }
        self._track_votes: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        self._pending_samples: List[Tuple[np.ndarray, np.ndarray, float]] = []

    @staticmethod
    def _extract_torso_lab_bgr(
        frame_bgr: np.ndarray,
        bbox: List[float],
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Crop upper torso, strip grass pixels, and return median (LAB, RGB) color."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 10:
            return None

        # Inner torso crop avoids shorts, head, and side background
        tx1 = x1 + int(0.20 * bw)
        tx2 = x2 - int(0.20 * bw)
        ty1 = y1 + int(0.16 * bh)
        ty2 = y1 + int(0.54 * bh)
        if tx2 <= tx1 or ty2 <= ty1:
            return None

        crop_bgr = frame_bgr[ty1:ty2, tx1:tx2]
        if crop_bgr.size == 0:
            return None

        crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(
            crop_hsv,
            np.array([26, 35, 35], dtype=np.uint8),
            np.array([88, 255, 255], dtype=np.uint8),
        )
        non_grass = green_mask == 0

        crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        if int(np.count_nonzero(non_grass)) >= 12:
            lab_pixels = crop_lab[non_grass]
            rgb_pixels = crop_rgb[non_grass]
        else:
            # Fallback to TactAI corner-cluster background rejection on small crops
            flat_lab = crop_lab.reshape(-1, 3).astype(np.float32)
            flat_rgb = crop_rgb.reshape(-1, 3).astype(np.float32)
            if len(flat_lab) < 8:
                return None
            flat_labels, _ = _kmeans_2(flat_lab, attempts=3)
            labels = flat_labels.reshape(crop_lab.shape[0], crop_lab.shape[1])
            corners = [labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1]]
            bg_cluster = max(set(corners), key=corners.count)
            fg_mask = flat_labels != bg_cluster
            lab_pixels = flat_lab[fg_mask] if np.any(fg_mask) else flat_lab
            rgb_pixels = flat_rgb[fg_mask] if np.any(fg_mask) else flat_rgb

        lab_vec = np.median(lab_pixels, axis=0).astype(np.float32)
        rgb_vec = np.median(rgb_pixels, axis=0).astype(np.float32)
        return lab_vec, rgb_vec

    def collect_bootstrap_sample(
        self,
        frame_bgr: np.ndarray,
        players: List[TrackedObject],
    ) -> None:
        """Accumulate jersey color samples until enough players exist to fit KMeans(k=2)."""
        if self.fitted:
            return
        for p in players:
            extracted = self._extract_torso_lab_bgr(frame_bgr, p.bbox)
            if extracted is not None:
                lab_vec, rgb_vec = extracted
                self._pending_samples.append((lab_vec, rgb_vec, p.foot_px[0]))

        if len(self._pending_samples) >= 24:
            self.fit_prototypes()

    def fit_prototypes(self) -> bool:
        """Fit 2-cluster kit prototypes; assign lower initial x-centroid to Team 1 (Left)."""
        if len(self._pending_samples) < 4:
            return False

        labs = np.vstack([s[0] for s in self._pending_samples])
        rgbs = np.vstack([s[1] for s in self._pending_samples])
        xs = np.asarray([s[2] for s in self._pending_samples], dtype=np.float32)

        # Weight chromaticity (a, b) higher than luminance (L) to tolerate stadium shadows
        weighted_labs = labs.copy()
        weighted_labs[:, 0] *= 0.45
        weighted_labs[:, 1] *= 1.35
        weighted_labs[:, 2] *= 1.35

        labels, _ = _kmeans_2(weighted_labs, attempts=10)

        c0_x = float(np.mean(xs[labels == 0])) if np.any(labels == 0) else 0.0
        c1_x = float(np.mean(xs[labels == 1])) if np.any(labels == 1) else 1e9
        left_cluster = 0 if c0_x <= c1_x else 1
        right_cluster = 1 - left_cluster

        self.kmeans = True
        self.team_lab_centroids = {
            1: np.mean(labs[labels == left_cluster], axis=0).astype(np.float32),
            2: np.mean(labs[labels == right_cluster], axis=0).astype(np.float32),
        }
        rgb1 = np.clip(np.median(rgbs[labels == left_cluster], axis=0), 0, 255).astype(int)
        rgb2 = np.clip(np.median(rgbs[labels == right_cluster], axis=0), 0, 255).astype(int)
        self.team_rgb_colors = {1: rgb1.tolist(), 2: rgb2.tolist()}
        self.fitted = True
        return True

    def assign_teams(
        self,
        frame_bgr: np.ndarray,
        clip_id: int,
        players: List[TrackedObject],
        goalkeepers: List[TrackedObject],
    ) -> None:
        """Assign team_id (1 or 2) in-place to players and goalkeepers."""
        if not self.fitted:
            self.collect_bootstrap_sample(frame_bgr, players)
            if not self.fitted and len(self._pending_samples) >= 4:
                self.fit_prototypes()

        if not self.fitted:
            # Ultimate fallback: spatial median split until prototypes fit
            if players:
                xs = sorted(p.foot_px[0] for p in players)
                mid = xs[len(xs) // 2]
                for p in players:
                    p.team_id = 1 if p.foot_px[0] <= mid else 2
            return

        c1 = self.team_lab_centroids[1]
        c2 = self.team_lab_centroids[2]

        for p in players:
            if p.track_id >= 0:
                votes = self._track_votes.get((clip_id, p.track_id))
                if votes:
                    total_v = sum(votes.values())
                    top_team, top_cnt = votes.most_common(1)[0]
                    if p.interpolated or (total_v >= 5 and (top_cnt / total_v) >= 0.80):
                        p.team_id = top_team
                        continue

            extracted = self._extract_torso_lab_bgr(frame_bgr, p.bbox)
            if extracted is not None:
                lab_vec, _ = extracted
                w = np.array([0.45, 1.35, 1.35], dtype=np.float32)
                d1 = float(np.linalg.norm((lab_vec - c1) * w))
                d2 = float(np.linalg.norm((lab_vec - c2) * w))
                raw_team = 1 if d1 <= d2 else 2
                if p.track_id >= 0:
                    self._track_votes[(clip_id, p.track_id)][raw_team] += 1
                    p.team_id = self._track_votes[(clip_id, p.track_id)].most_common(1)[0][0]
                else:
                    p.team_id = raw_team
            elif p.track_id >= 0 and self._track_votes[(clip_id, p.track_id)]:
                p.team_id = self._track_votes[(clip_id, p.track_id)].most_common(1)[0][0]
            else:
                p.team_id = 1

        # Assign goalkeepers to whichever team's outfield mean x is closest to their goal side
        if goalkeepers:
            t1_xs = [p.foot_px[0] for p in players if p.team_id == 1]
            t2_xs = [p.foot_px[0] for p in players if p.team_id == 2]
            m1 = float(np.mean(t1_xs)) if t1_xs else 0.0
            m2 = float(np.mean(t2_xs)) if t2_xs else float(frame_bgr.shape[1])
            for gk in goalkeepers:
                gk.team_id = 1 if abs(gk.foot_px[0] - m1) <= abs(gk.foot_px[0] - m2) else 2

    def harmonize_clip_tracks(self, frames: List["FrameDetections"]) -> None:
        """
        Lock every tracked player to their full-clip majority team within each clip_id
        so transient shadows or occlusions never flip a player's jersey team mid-clip.
        """
        clip_votes: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
        for f in frames:
            if not f.is_tactical_view:
                continue
            for p in f.players:
                if p.track_id >= 0 and p.team_id in (1, 2):
                    weight = 1 if p.interpolated else 2
                    clip_votes[(f.clip_id, p.track_id)][p.team_id] += weight

        locked_teams: Dict[Tuple[int, int], int] = {
            key: cnt.most_common(1)[0][0]
            for key, cnt in clip_votes.items()
            if cnt
        }

        for f in frames:
            if not f.is_tactical_view:
                continue
            for obj in f.players + f.goalkeepers:
                if obj.track_id >= 0:
                    locked = locked_teams.get((f.clip_id, obj.track_id))
                    if locked in (1, 2):
                        obj.team_id = locked
