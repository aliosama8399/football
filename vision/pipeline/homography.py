"""
Pitch Keypoint Detection & Metric Homography Mapper (105m x 68m).

Maps pixel foot coordinates (u, v) to FIFA metric pitch coordinates (x_m, y_m)
and provides the inverse matrix H_inv to project team network lines back onto video frames.
Includes automatic green-pitch trapezoid perspective fallback when fewer than 4
pitch landmarks are visible in a zoomed broadcast cut.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from vision.models_registry import resolve_pitch_keypoint_weights
from vision.pipeline.detector_tracker import yolo_precision_kwargs
from vision.providers.base import BaseHomographyProvider

logger = logging.getLogger(__name__)

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# 32 canonical FIFA pitch landmarks (roboflow/sports SoccerPitchConfiguration scaled to 105m x 68m)
CANONICAL_32_KEYPOINTS_M = np.array(
    [
        [0.0, 0.0],             # 0: top-left corner
        [0.0, 13.84],           # 1: left penalty box top touchline
        [0.0, 24.84],           # 2: left 6-yard top touchline
        [0.0, 43.16],           # 3: left 6-yard bottom touchline
        [0.0, 54.16],           # 4: left penalty box bottom touchline
        [0.0, 68.0],            # 5: bottom-left corner
        [5.5, 24.84],           # 6: left 6-yard top corner
        [5.5, 43.16],           # 7: left 6-yard bottom corner
        [11.0, 34.0],           # 8: left penalty spot
        [16.5, 13.84],          # 9: left penalty area top corner
        [16.5, 26.68],          # 10: left penalty arc top
        [16.5, 41.32],          # 11: left penalty arc bottom
        [16.5, 54.16],          # 12: left penalty area bottom corner
        [52.5, 0.0],            # 13: halfway line top
        [52.5, 24.85],          # 14: center circle top
        [52.5, 43.15],          # 15: center circle bottom
        [52.5, 68.0],           # 16: halfway line bottom
        [88.5, 13.84],          # 17: right penalty area top corner
        [88.5, 26.68],          # 18: right penalty arc top
        [88.5, 41.32],          # 19: right penalty arc bottom
        [88.5, 54.16],          # 20: right penalty area bottom corner
        [94.0, 34.0],           # 21: right penalty spot
        [99.5, 24.84],          # 22: right 6-yard top corner
        [99.5, 43.16],          # 23: right 6-yard bottom corner
        [105.0, 0.0],           # 24: top-right corner
        [105.0, 13.84],         # 25: right penalty box top touchline
        [105.0, 24.84],         # 26: right 6-yard top touchline
        [105.0, 43.16],         # 27: right 6-yard bottom touchline
        [105.0, 54.16],         # 28: right penalty box bottom touchline
        [105.0, 68.0],          # 29: bottom-right corner
        [43.35, 34.0],          # 30: center circle left
        [61.65, 34.0],          # 31: center circle right
    ],
    dtype=np.float32,
)


class PitchHomographyMapper(BaseHomographyProvider):
    """Computes and smooths per-frame homographies between image pixels and [105m x 68m]."""

    def __init__(
        self,
        use_pitch_keypoints: bool = True,
        keypoint_stride: int = 3,
        keypoint_conf: float = 0.45,
        ema_alpha: float = 0.25,
        fp16: bool = False,
    ) -> None:
        self.use_pitch_keypoints = bool(use_pitch_keypoints)
        self.keypoint_stride = max(1, int(keypoint_stride))
        self.keypoint_conf = float(keypoint_conf)
        self.ema_alpha = float(ema_alpha)
        self.use_cuda = torch.cuda.is_available()
        self.use_half = bool(fp16 and self.use_cuda)

        self._model = None
        self._model_failed = False
        self._last_H: Optional[np.ndarray] = None
        self._last_corners_pitch: Optional[np.ndarray] = None
        self._rejected_streak: int = 0
        self._last_clip_id: Optional[int] = None
        self._last_source: str = "fallback"

    def _ensure_model(self) -> None:
        if not self.use_pitch_keypoints or self._model is not None or self._model_failed:
            return
        try:
            from ultralytics import YOLO

            weights_path = resolve_pitch_keypoint_weights()
            self._model = YOLO(str(weights_path))
        except Exception as exc:
            logger.warning("Pitch keypoint model unavailable (%s); using pitch trapezoid fallback.", exc)
            self._model_failed = True

    @staticmethod
    def _turf_viewport_quad(frame_shape: Tuple[int, ...]) -> np.ndarray:
        """4 non-collinear image points on the lower turf region (safely below y=0 horizon/stands)."""
        h, w = float(frame_shape[0]), float(frame_shape[1])
        return np.array(
            [
                [0.12 * w, 0.34 * h],
                [0.88 * w, 0.34 * h],
                [0.94 * w, 0.92 * h],
                [0.06 * w, 0.92 * h],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _validate_homography_from_pairs(
        src: np.ndarray,
        dst: np.ndarray,
        frame_shape: Tuple[int, ...],
    ) -> Optional[np.ndarray]:
        """Estimate and geometrically validate a pixel-to-pitch homography from matched points."""
        if len(src) < 4 or np.ptp(src[:, 0]) < 40.0 or np.ptp(src[:, 1]) < 25.0:
            return None

        H, mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), cv2.RANSAC, 2.5)
        if H is None or mask is None:
            return None

        inlier_mask = mask.ravel().astype(bool)
        if int(np.count_nonzero(inlier_mask)) < 4:
            return None
        if abs(float(np.linalg.det(H))) < 1e-8:
            return None

        # Verify inlier metric reprojection error
        proj_inliers = cv2.perspectiveTransform(
            src[inlier_mask].reshape(-1, 1, 2).astype(np.float64), H
        ).reshape(-1, 2)
        errs = np.linalg.norm(proj_inliers - dst[inlier_mask].astype(np.float64), axis=1)
        if not np.all(np.isfinite(errs)) or float(np.median(errs)) > 2.8:
            return None

        # Verify lower turf viewport quad projects to a plausible convex pitch polygon (below horizon)
        turf_quad = PitchHomographyMapper._turf_viewport_quad(frame_shape).astype(np.float64).reshape(-1, 1, 2)
        corners_m = cv2.perspectiveTransform(turf_quad, H.astype(np.float64)).reshape(-1, 2)
        if not np.all(np.isfinite(corners_m)):
            return None
        if (
            float(np.min(corners_m[:, 0])) < -90.0
            or float(np.max(corners_m[:, 0])) > 195.0
            or float(np.min(corners_m[:, 1])) < -55.0
            or float(np.max(corners_m[:, 1])) > 125.0
        ):
            return None
        quad_f32 = corners_m.astype(np.float32)
        quad_area = float(cv2.contourArea(quad_f32))
        if not cv2.isContourConvex(quad_f32) or quad_area < 80.0 or quad_area > 18000.0:
            return None

        return H.astype(np.float64)

    def _estimate_from_keypoints(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        self._ensure_model()
        if self._model is None:
            return None
        try:
            res = self._model.predict(
                source=frame_bgr,
                imgsz=640,
                conf=0.30,
                max_det=1,
                device=0 if self.use_cuda else "cpu",
                verbose=False,
                **yolo_precision_kwargs(self.use_half),
            )[0]
            if res.keypoints is None or len(res.keypoints) == 0:
                return None

            kpts_xy = res.keypoints.xy[0].detach().cpu().numpy()
            kpts_conf = (
                res.keypoints.conf[0].detach().cpu().numpy()
                if res.keypoints.conf is not None
                else np.ones(len(kpts_xy), dtype=np.float32)
            )
            n = min(len(kpts_xy), len(CANONICAL_32_KEYPOINTS_M))
            valid = (
                (kpts_conf[:n] >= self.keypoint_conf)
                & (kpts_xy[:n, 0] > 1.0)
                & (kpts_xy[:n, 1] > 1.0)
            )
            if int(np.count_nonzero(valid)) < 4:
                return None

            src = kpts_xy[:n][valid].astype(np.float32)
            dst = CANONICAL_32_KEYPOINTS_M[:n][valid].astype(np.float32)
            return self._validate_homography_from_pairs(src, dst, frame_bgr.shape)
        except Exception as exc:
            logger.debug("Keypoint homography skipped on frame: %s", exc)
            return None

    @staticmethod
    def _estimate_trapezoid_fallback(frame_bgr: np.ndarray) -> np.ndarray:
        """
        Perspective fallback mapping the visible pitch trapezoid onto [105m x 68m].
        Handles both fixed tactical-cam views and zoomed broadcast clips cleanly.
        """
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([26, 30, 30]), np.array([88, 255, 255]))
        ys, xs = np.where(mask > 0)

        if len(xs) >= 100:
            y_top = float(np.percentile(ys, 3)) * (h / 180.0)
            y_bot = float(np.percentile(ys, 98)) * (h / 180.0)
            top_band = xs[ys <= np.percentile(ys, 12)]
            bot_band = xs[ys >= np.percentile(ys, 88)]
            x_tl = float(np.percentile(top_band, 4)) * (w / 320.0) if len(top_band) else 0.10 * w
            x_tr = float(np.percentile(top_band, 96)) * (w / 320.0) if len(top_band) else 0.90 * w
            x_bl = float(np.percentile(bot_band, 2)) * (w / 320.0) if len(bot_band) else 0.02 * w
            x_br = float(np.percentile(bot_band, 98)) * (w / 320.0) if len(bot_band) else 0.98 * w
        else:
            y_top, y_bot = 0.14 * h, 0.96 * h
            x_tl, x_tr = 0.10 * w, 0.90 * w
            x_bl, x_br = 0.02 * w, 0.98 * w

        if (x_tr - x_tl) < 0.25 * w or (y_bot - y_top) < 0.20 * h:
            y_top, y_bot = 0.14 * h, 0.96 * h
            x_tl, x_tr = 0.10 * w, 0.90 * w
            x_bl, x_br = 0.02 * w, 0.98 * w

        src = np.array(
            [[x_tl, y_top], [x_tr, y_top], [x_br, y_bot], [x_bl, y_bot]],
            dtype=np.float32,
        )
        dst = np.array(
            [
                [4.0, 2.0],
                [PITCH_LENGTH_M - 4.0, 2.0],
                [PITCH_LENGTH_M - 4.0, PITCH_WIDTH_M - 2.0],
                [4.0, PITCH_WIDTH_M - 2.0],
            ],
            dtype=np.float32,
        )
        return cv2.getPerspectiveTransform(src, dst).astype(np.float64)

    def smooth_keypoint_homography(
        self,
        H_new: np.ndarray,
        frame_shape: Tuple[int, ...],
    ) -> np.ndarray:
        """
        Smooth homography in 4-corner metric pitch space and reject transient RANSAC spikes.
        Linearly blending 4 projected corners and recomputing `getPerspectiveTransform`
        preserves valid projective geometry unlike element-wise 3x3 matrix averaging.
        """
        turf_quad = self._turf_viewport_quad(frame_shape)
        new_corners = cv2.perspectiveTransform(
            turf_quad.reshape(-1, 1, 2).astype(np.float64), H_new.astype(np.float64)
        ).reshape(-1, 2)

        if self._last_corners_pitch is not None and self._last_source == "keypoints":
            median_jump = float(np.median(np.linalg.norm(new_corners - self._last_corners_pitch, axis=1)))
            if median_jump > 18.0 and self._rejected_streak < 4:
                self._rejected_streak += 1
                if self._last_H is not None:
                    return self._last_H
            self._rejected_streak = 0
            smoothed = (1.0 - self.ema_alpha) * self._last_corners_pitch + self.ema_alpha * new_corners
            self._last_corners_pitch = smoothed
            return cv2.getPerspectiveTransform(turf_quad, smoothed.astype(np.float32)).astype(np.float64)

        self._rejected_streak = 0
        self._last_corners_pitch = new_corners
        return H_new.astype(np.float64)

    def get_homography(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        clip_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Return (H_img_to_pitch, H_pitch_to_img, source_tag)."""
        if self._last_clip_id != clip_id:
            self._last_H = None
            self._last_corners_pitch = None
            self._rejected_streak = 0
            self._last_clip_id = clip_id

        H_new: Optional[np.ndarray] = None
        source = self._last_source

        if self.use_pitch_keypoints and (frame_idx % self.keypoint_stride == 0 or self._last_H is None):
            H_new = self._estimate_from_keypoints(frame_bgr)
            if H_new is not None:
                source = "keypoints"

        if H_new is None:
            if self._last_H is not None:
                H = self._last_H
                source = self._last_source
            else:
                H = self._estimate_trapezoid_fallback(frame_bgr)
                source = "trapezoid_fallback"
        else:
            H = self.smooth_keypoint_homography(H_new, frame_bgr.shape)

        # Normalize H[2,2] and validate invertibility
        if abs(float(H[2, 2])) > 1e-9:
            H = H / float(H[2, 2])
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            H = self._estimate_trapezoid_fallback(frame_bgr)
            H_inv = np.linalg.inv(H)
            source = "trapezoid_fallback"

        self._last_H = H
        self._last_source = source
        return H, H_inv, source

    @staticmethod
    def project_point(H: np.ndarray, px_xy: Tuple[float, float], clamp: bool = True) -> Tuple[float, float]:
        """Project pixel point (u, v) to metric pitch (x_m, y_m)."""
        if not (np.isfinite(px_xy[0]) and np.isfinite(px_xy[1])):
            return (PITCH_LENGTH_M * 0.5, PITCH_WIDTH_M * 0.5)
        pt = np.array([[[float(px_xy[0]), float(px_xy[1])]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, H)[0, 0]
        xm, ym = float(out[0]), float(out[1])
        if not (np.isfinite(xm) and np.isfinite(ym)):
            return (PITCH_LENGTH_M * 0.5, PITCH_WIDTH_M * 0.5)
        if clamp:
            xm = float(np.clip(xm, 0.0, PITCH_LENGTH_M))
            ym = float(np.clip(ym, 0.0, PITCH_WIDTH_M))
        return (round(xm, 3), round(ym, 3))

    @staticmethod
    def is_point_on_pitch(
        H: np.ndarray,
        px_xy: Tuple[float, float],
        margin_x_m: float = 1.0,
        margin_y_m: float = 0.9,
        allow_goal_mouth_x_m: Optional[float] = None,
    ) -> Tuple[bool, Optional[Tuple[float, float]]]:
        """
        Check whether a pixel foot/center point projects inside [105m x 68m] (+ margin).
        Returns `(True, clamped_pitch_xy)` if inside, else `(False, None)`.
        """
        if not (np.isfinite(px_xy[0]) and np.isfinite(px_xy[1])):
            return (False, None)
        pt = np.array([[[float(px_xy[0]), float(px_xy[1])]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, H)[0, 0]
        xm, ym = float(out[0]), float(out[1])
        if not (np.isfinite(xm) and np.isfinite(ym)):
            return (False, None)

        x_min, x_max = -float(margin_x_m), PITCH_LENGTH_M + float(margin_x_m)
        if allow_goal_mouth_x_m is not None and 28.5 <= ym <= 39.5:
            x_min = -float(allow_goal_mouth_x_m)
            x_max = PITCH_LENGTH_M + float(allow_goal_mouth_x_m)
        y_min, y_max = -float(margin_y_m), PITCH_WIDTH_M + float(margin_y_m)

        if not (x_min <= xm <= x_max and y_min <= ym <= y_max):
            return (False, None)

        clamped_x = round(float(np.clip(xm, 0.0, PITCH_LENGTH_M)), 3)
        clamped_y = round(float(np.clip(ym, 0.0, PITCH_WIDTH_M)), 3)
        return (True, (clamped_x, clamped_y))

    @staticmethod
    def is_foot_on_turf(
        frame_bgr: np.ndarray,
        px_xy: Tuple[float, float],
        radius_px: int = 16,
        min_green_ratio: float = 0.08,
    ) -> bool:
        """
        Verify local HSV pitch-green turf around a detection foot point.
        Rejects managers/coaches/spare balls on non-grass technical aprons near lines.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return False
        u, v = float(px_xy[0]), float(px_xy[1])
        if not (np.isfinite(u) and np.isfinite(v)):
            return False
        h, w = frame_bgr.shape[:2]
        r = max(4, int(radius_px))
        x0 = max(0, int(round(u)) - r)
        x1 = min(w, int(round(u)) + r + 1)
        y0 = max(0, int(round(v)) - max(4, r // 2))
        y1 = min(h, int(round(v)) + r + 1)
        if x1 <= x0 or y1 <= y0:
            return False

        patch = frame_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, np.array([26, 28, 28]), np.array([88, 255, 255]))
        ratio = float(np.count_nonzero(green_mask)) / float(max(1, green_mask.size))
        return ratio >= float(min_green_ratio)

    @staticmethod
    def project_pitch_to_img(H_inv: np.ndarray, pitch_xy: Tuple[float, float]) -> Optional[Tuple[int, int]]:
        """Project metric pitch (x_m, y_m) back to frame pixel (u, v)."""
        if not (np.isfinite(pitch_xy[0]) and np.isfinite(pitch_xy[1])):
            return None
        pt = np.array([[[float(pitch_xy[0]), float(pitch_xy[1])]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, H_inv)[0, 0]
        if not (np.isfinite(out[0]) and np.isfinite(out[1])):
            return None
        if abs(float(out[0])) > 1e5 or abs(float(out[1])) > 1e5:
            return None
        return (int(round(float(out[0]))), int(round(float(out[1]))))

    def release(self) -> None:
        try:
            del self._model
        except Exception:
            pass
        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
