"""
Pretrained Football Object Detector, ByteTrack Tracker & COCO Comparator.

Combines:
  - Ultralytics YOLO FP16 inference (GTX 1660 Ti safe)
  - supervision.ByteTrack with clip-boundary reset (prevents phantom IDs across cuts)
  - Bounded intra-clip ball trajectory interpolation (fixes TactAI's global bfill leak)
  - Empirical benchmarking of Football-Pretrained weights vs MS COCO baseline
"""

from __future__ import annotations

import gc
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import supervision as sv
import torch

from vision.models_registry import load_vision_config, map_raw_class_to_canonical, resolve_detector_weights
from vision.pipeline.scene_filter import SceneAndCameraGate
from vision.providers.base import BaseDetectorProvider
from vision.schemas import DetectorBenchmarkItem

logger = logging.getLogger(__name__)


def yolo_precision_kwargs(use_half: bool) -> Dict[str, Any]:
    """Return Ultralytics-version-safe FP16 kwargs (`quantize=16` in >=8.4, `half=True` in <8.4)."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16 if use_half else None}
    except Exception:
        pass
    return {"half": bool(use_half)}


@dataclass
class TrackedObject:
    track_id: int
    role: str  # player | goalkeeper | referee | ball
    bbox: List[float]  # [x1, y1, x2, y2]
    conf: float
    foot_px: Tuple[float, float]
    team_id: int = 0  # 1=Team A, 2=Team B, 0=unassigned/ref/ball
    pitch_xy: Optional[Tuple[float, float]] = None
    canonical_role: Optional[str] = None
    interpolated: bool = False


@dataclass
class FrameDetections:
    frame_idx: int
    timestamp_s: float
    clip_id: int
    is_tactical_view: bool
    green_ratio: float
    players: List[TrackedObject] = field(default_factory=list)
    goalkeepers: List[TrackedObject] = field(default_factory=list)
    referees: List[TrackedObject] = field(default_factory=list)
    ball: Optional[TrackedObject] = None
    homography_source: str = "none"
    H_img_to_pitch: Optional[np.ndarray] = None
    H_pitch_to_img: Optional[np.ndarray] = None


def _foot_point(bbox: List[float]) -> Tuple[float, float]:
    x1, _, x2, y2 = bbox
    return (0.5 * (x1 + x2), y2)


def _center_point(bbox: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, float(a[2] - a[0]) * float(a[3] - a[1]))
    area_b = max(1e-6, float(b[2] - b[0]) * float(b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _deduplicate_person_boxes(
    boxes: List[np.ndarray],
    confs: List[float],
    roles: List[str],
    raw_cls: List[int],
    iou_thresh: float = 0.60,
) -> Tuple[List[np.ndarray], List[float], List[str], List[int]]:
    """
    Class-agnostic NMS across player/goalkeeper/referee predictions so overlapping
    dual-class boxes on the same person never create shadow tracks or 11th nodes.
    """
    if len(boxes) <= 1:
        return boxes, confs, roles, raw_cls

    order = sorted(range(len(boxes)), key=lambda idx: confs[idx], reverse=True)
    kept_indices: List[int] = []
    for idx in order:
        cand = boxes[idx]
        if any(_box_iou(cand, boxes[k]) >= iou_thresh for k in kept_indices):
            continue
        kept_indices.append(idx)

    return (
        [boxes[i] for i in kept_indices],
        [confs[i] for i in kept_indices],
        [roles[i] for i in kept_indices],
        [raw_cls[i] for i in kept_indices],
    )


class FootballDetectorTracker(BaseDetectorProvider):
    """Streams detections + ByteTrack IDs with clip-aware resets."""

    def __init__(
        self,
        model_key: str = "football_yolo11m",
        imgsz: int = 960,
        conf_player: float = 0.22,
        conf_ball: float = 0.15,
        iou_nms: float = 0.50,
        fp16: bool = True,
        fps: float = 25.0,
        track_low_conf: float = 0.10,
        person_dedup_iou: float = 0.60,
        max_coast_frames: int = 4,
        bbox_ema_alpha: float = 0.45,
    ) -> None:
        from ultralytics import YOLO

        self.model_key = model_key
        self.imgsz = int(imgsz)
        self.conf_player = float(conf_player)
        self.conf_ball = float(conf_ball)
        self.iou_nms = float(iou_nms)
        self.use_cuda = torch.cuda.is_available()
        self.use_half = bool(fp16 and self.use_cuda)
        self.fps = max(1.0, float(fps))
        self.track_low_conf = float(track_low_conf)
        self.person_dedup_iou = float(person_dedup_iou)
        self.max_coast_frames = max(0, int(max_coast_frames))
        self.bbox_ema_alpha = float(bbox_ema_alpha)

        weights_path, label, source = resolve_detector_weights(model_key)
        self.label = label
        self.source = source
        self.model = YOLO(weights_path)
        self._track_memory: Dict[int, Dict[str, Any]] = {}
        self._last_ball_px: Optional[Tuple[float, float]] = None
        self._ball_missed_frames: int = 0
        self._prev_ball_px: Optional[Tuple[float, float]] = None
        self._prev_ball_missed_frames: int = 0
        self.last_ball_candidates: List[TrackedObject] = []
        self.tracker = self._new_tracker()

    def _new_tracker(self) -> Any:
        if hasattr(sv, "ByteTrack"):
            return sv.ByteTrack(
                track_activation_threshold=max(0.22, self.conf_player),
                lost_track_buffer=max(25, int(self.fps * 2.5)),
                minimum_matching_threshold=0.82,
                frame_rate=int(round(self.fps)),
            )

        from types import SimpleNamespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=self.conf_player,
            track_low_thresh=self.track_low_conf,
            new_track_thresh=max(0.25, self.conf_player),
            track_buffer=max(25, int(self.fps * 2.5)),
            match_thresh=0.82,
            fuse_score=True,
            frame_rate=int(round(self.fps)),
        )
        return BYTETracker(args)

    def reset_tracker(self) -> None:
        self.tracker = self._new_tracker()
        self._track_memory.clear()
        self._last_ball_px = None
        self._ball_missed_frames = 0
        self._prev_ball_px = None
        self._prev_ball_missed_frames = 0
        self.last_ball_candidates = []

    @staticmethod
    def _update_tracker(
        tracker: Any,
        xyxy_arr: np.ndarray,
        conf_arr: np.ndarray,
        cls_arr: np.ndarray,
    ) -> List[Tuple[List[float], int, float, int]]:
        """Run ByteTrack on detections regardless of supervision vs Ultralytics backend."""
        if hasattr(tracker, "update_with_detections"):
            det = sv.Detections(xyxy=xyxy_arr, confidence=conf_arr, class_id=cls_arr)
            tracked = tracker.update_with_detections(det)
            rows = []
            for j in range(len(tracked)):
                tb = [float(v) for v in tracked.xyxy[j].tolist()]
                t_id = int(tracked.tracker_id[j]) if tracked.tracker_id is not None else -(j + 1)
                t_conf = float(tracked.confidence[j]) if tracked.confidence is not None else 0.5
                t_raw_cls = int(tracked.class_id[j]) if tracked.class_id is not None else 0
                rows.append((tb, t_id, t_conf, t_raw_cls))
            return rows

        class _DetInput:
            def __init__(self, b: np.ndarray, c: np.ndarray, k: np.ndarray) -> None:
                self.xyxy = b
                self.conf = c
                self.cls = k
                w = b[:, 2] - b[:, 0]
                h = b[:, 3] - b[:, 1]
                self.xywh = np.stack([b[:, 0] + 0.5 * w, b[:, 1] + 0.5 * h, w, h], axis=1)

            def __len__(self) -> int:
                return len(self.xyxy)

            def __getitem__(self, idx):
                return _DetInput(self.xyxy[idx], self.conf[idx], self.cls[idx])

        out = tracker.update(_DetInput(xyxy_arr, conf_arr, cls_arr))
        rows = []
        if out is not None and len(out) > 0:
            for r in out:
                rows.append(([float(r[0]), float(r[1]), float(r[2]), float(r[3])], int(r[4]), float(r[5]), int(r[6])))
        return rows

    def detect_raw_batch(self, frames_bgr: List[np.ndarray]) -> List[Any]:
        """Run batched YOLO inference (batch_size=4) without tracking yet."""
        if not frames_bgr:
            return []
        min_conf = min(self.track_low_conf, self.conf_player, self.conf_ball)
        results = self.model.predict(
            source=frames_bgr,
            imgsz=self.imgsz,
            conf=min_conf,
            iou=self.iou_nms,
            max_det=65,
            device=0 if self.use_cuda else "cpu",
            verbose=False,
            **yolo_precision_kwargs(self.use_half),
        )
        return list(results) if results else [None] * len(frames_bgr)

    def _apply_track_smoothing_and_coasting(
        self,
        tracked_rows: List[Tuple[List[float], int, float, int]],
        names: Dict[int, str],
        orig_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[List[TrackedObject], List[TrackedObject], List[TrackedObject]]:
        """Smooth active ByteTrack boxes via EMA, lock majority roles, and coast brief misses."""
        players: List[TrackedObject] = []
        goalkeepers: List[TrackedObject] = []
        referees: List[TrackedObject] = []

        active_tids: set[int] = set()
        active_boxes: List[np.ndarray] = []

        for tb, t_id, t_conf, t_raw_cls in tracked_rows:
            raw_name = names.get(t_raw_cls, str(t_raw_cls)) if isinstance(names, dict) else str(t_raw_cls)
            raw_role = map_raw_class_to_canonical(self.model_key, t_raw_cls, raw_name)
            if raw_role not in ("player", "goalkeeper", "referee"):
                raw_role = "player"

            tb_arr = np.asarray(tb, dtype=np.float32)
            if t_id >= 0:
                active_tids.add(t_id)
                mem = self._track_memory.get(t_id)
                if mem is None:
                    mem = {
                        "ema_bbox": tb_arr.copy(),
                        "vel": np.zeros(4, dtype=np.float32),
                        "role_votes": Counter(),
                        "seen_count": 0,
                        "missed_count": 0,
                        "last_conf": float(t_conf),
                    }
                    self._track_memory[t_id] = mem
                else:
                    prev_ema = mem["ema_bbox"]
                    ema_bbox = self.bbox_ema_alpha * tb_arr + (1.0 - self.bbox_ema_alpha) * prev_ema
                    mem["vel"] = 0.5 * mem["vel"] + 0.5 * (ema_bbox - prev_ema)
                    mem["ema_bbox"] = ema_bbox

                mem["role_votes"][raw_role] += 1
                mem["seen_count"] += 1
                mem["missed_count"] = 0
                mem["last_conf"] = float(t_conf)
                role = mem["role_votes"].most_common(1)[0][0]
                smooth_box = [float(v) for v in mem["ema_bbox"].tolist()]
                active_boxes.append(mem["ema_bbox"])
            else:
                role = raw_role
                smooth_box = tb
                active_boxes.append(tb_arr)

            obj = TrackedObject(
                track_id=t_id,
                role=role,
                bbox=smooth_box,
                conf=t_conf,
                foot_px=_foot_point(smooth_box),
            )
            if role == "goalkeeper":
                goalkeepers.append(obj)
            elif role == "referee":
                referees.append(obj)
            else:
                players.append(obj)

        # Coast recently confirmed tracks across brief <= max_coast_frames occlusions
        prune_limit = max(self.max_coast_frames + 4, 12)
        h_lim = float(orig_shape[0]) if orig_shape and len(orig_shape) >= 2 else None
        w_lim = float(orig_shape[1]) if orig_shape and len(orig_shape) >= 2 else None
        to_delete: List[int] = []

        for t_id, mem in self._track_memory.items():
            if t_id in active_tids:
                continue
            mem["missed_count"] += 1
            missed = mem["missed_count"]
            if missed > prune_limit:
                to_delete.append(t_id)
                continue
            if mem["seen_count"] >= 3 and missed <= self.max_coast_frames:
                coasted = (mem["ema_bbox"] + (0.65 ** missed) * mem["vel"]).astype(np.float32)
                if w_lim is not None and h_lim is not None:
                    coasted[0] = float(np.clip(coasted[0], 0.0, max(0.0, w_lim - 2.0)))
                    coasted[1] = float(np.clip(coasted[1], 0.0, max(0.0, h_lim - 2.0)))
                    coasted[2] = float(np.clip(coasted[2], coasted[0] + 2.0, w_lim))
                    coasted[3] = float(np.clip(coasted[3], coasted[1] + 2.0, h_lim))
                if any(_box_iou(coasted, ab) > 0.50 for ab in active_boxes):
                    continue
                role = mem["role_votes"].most_common(1)[0][0]
                c_box = [float(v) for v in coasted.tolist()]
                obj = TrackedObject(
                    track_id=t_id,
                    role=role,
                    bbox=c_box,
                    conf=round(float(mem["last_conf"]) * (0.85 ** missed), 3),
                    foot_px=_foot_point(c_box),
                    interpolated=True,
                )
                if role == "goalkeeper":
                    goalkeepers.append(obj)
                elif role == "referee":
                    referees.append(obj)
                else:
                    players.append(obj)

        for t_id in to_delete:
            del self._track_memory[t_id]

        return players, goalkeepers, referees

    def track_from_raw(
        self,
        res: Any,
        is_new_clip: bool = False,
    ) -> Tuple[List[TrackedObject], List[TrackedObject], List[TrackedObject], Optional[TrackedObject]]:
        """Extract canonical detections, feed low+high conf into ByteTrack, smooth & coast."""
        if is_new_clip:
            self.reset_tracker()
        self.last_ball_candidates = []
        self._prev_ball_px = self._last_ball_px
        self._prev_ball_missed_frames = self._ball_missed_frames
        if res is None:
            return [], [], [], None

        names = getattr(res, "names", {}) or {}
        orig_shape = getattr(res, "orig_shape", None)
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            self._ball_missed_frames += 1
            players, goalkeepers, referees = self._apply_track_smoothing_and_coasting([], names, orig_shape)
            return players, goalkeepers, referees, None

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        cls_ids = boxes.cls.detach().cpu().numpy().astype(int)

        track_boxes: List[np.ndarray] = []
        track_confs: List[float] = []
        track_roles: List[str] = []
        track_raw_cls: List[int] = []
        ball_candidates: List[Tuple[float, List[float]]] = []

        for i in range(len(xyxy)):
            if not np.all(np.isfinite(xyxy[i])):
                continue
            raw_cls = int(cls_ids[i])
            raw_name = names.get(raw_cls, str(raw_cls)) if isinstance(names, dict) else str(raw_cls)
            role = map_raw_class_to_canonical(self.model_key, raw_cls, raw_name)
            c = float(confs[i])

            if role == "ignore" or role == "staff":
                continue
            if role == "ball":
                if c >= self.conf_ball:
                    ball_candidates.append((c, [float(v) for v in xyxy[i].tolist()]))
                continue

            # Pass candidates down to track_low_conf so ByteTrack stage-2 associates dipped boxes
            if c >= self.track_low_conf:
                track_boxes.append(xyxy[i])
                track_confs.append(c)
                track_roles.append(role)
                track_raw_cls.append(raw_cls)

        # Ball selection with spatial continuity gating and ranked candidate retention
        best_ball: Optional[TrackedObject] = None
        if ball_candidates:
            scored_balls: List[Tuple[float, float, List[float]]] = []
            if self._last_ball_px is not None and self._ball_missed_frames <= 8:
                for cand_c, cand_box in ball_candidates:
                    cx, cy = _center_point(cand_box)
                    dist_px = math.hypot(cx - self._last_ball_px[0], cy - self._last_ball_px[1])
                    if dist_px > 360.0 and cand_c < 0.45:
                        continue
                    scored_balls.append((cand_c - 0.0006 * dist_px, cand_c, cand_box))
            if not scored_balls:
                scored_balls = [(cand_c, cand_c, cand_box) for cand_c, cand_box in ball_candidates]

            scored_balls.sort(key=lambda item: item[0], reverse=True)
            self.last_ball_candidates = [
                TrackedObject(
                    track_id=0,
                    role="ball",
                    bbox=cand_box,
                    conf=cand_c,
                    foot_px=_center_point(cand_box),
                )
                for _, cand_c, cand_box in scored_balls
            ]
            best_ball = self.last_ball_candidates[0]
            self._last_ball_px = best_ball.foot_px
            self._ball_missed_frames = 0
        else:
            self._ball_missed_frames += 1

        # Deduplicate overlapping cross-class person boxes before feeding ByteTrack
        track_boxes, track_confs, track_roles, track_raw_cls = _deduplicate_person_boxes(
            track_boxes, track_confs, track_roles, track_raw_cls, iou_thresh=self.person_dedup_iou
        )

        tracked_rows: List[Tuple[List[float], int, float, int]] = []
        if track_boxes:
            tracked_rows = self._update_tracker(
                self.tracker,
                np.asarray(track_boxes, dtype=np.float32),
                np.asarray(track_confs, dtype=np.float32),
                np.asarray(track_raw_cls, dtype=np.int32),
            )

        players, goalkeepers, referees = self._apply_track_smoothing_and_coasting(
            tracked_rows, names, orig_shape
        )
        return players, goalkeepers, referees, best_ball

    def select_on_pitch_ball(
        self,
        H: np.ndarray,
        margin_x_m: float = 1.5,
        margin_y_m: float = 1.5,
        frame_bgr: Optional[np.ndarray] = None,
        h_src: str = "keypoints",
        min_foot_green_ratio: float = 0.05,
    ) -> Tuple[Optional[TrackedObject], int]:
        """
        Pick the highest-ranked ball candidate inside the calibrated playing field.
        Prevents off-pitch spare balls / ad-board logos from poisoning continuity.
        """
        from vision.pipeline.homography import PITCH_WIDTH_M, PitchHomographyMapper

        cands = getattr(self, "last_ball_candidates", [])
        if not cands:
            return None, 0

        rejected = 0
        for cand in cands:
            ok, pitch_xy = PitchHomographyMapper.is_point_on_pitch(
                H,
                cand.foot_px,
                margin_x_m=margin_x_m,
                margin_y_m=margin_y_m,
            )
            if not ok or pitch_xy is None:
                rejected += 1
                continue
            if (
                h_src != "keypoints"
                and frame_bgr is not None
                and (pitch_xy[1] < 1.5 or pitch_xy[1] > (PITCH_WIDTH_M - 1.5))
                and not PitchHomographyMapper.is_foot_on_turf(
                    frame_bgr, cand.foot_px, radius_px=18, min_green_ratio=min_foot_green_ratio
                )
            ):
                rejected += 1
                continue

            cand.pitch_xy = pitch_xy
            self._last_ball_px = cand.foot_px
            self._ball_missed_frames = 0
            return cand, rejected

        # Restore pre-frame ball continuity so off-pitch balls never poison tracking
        self._last_ball_px = getattr(self, "_prev_ball_px", None)
        self._ball_missed_frames = getattr(self, "_prev_ball_missed_frames", 0) + 1
        return None, rejected

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        is_new_clip: bool = False,
    ) -> Tuple[List[TrackedObject], List[TrackedObject], List[TrackedObject], Optional[TrackedObject]]:
        """Run YOLO inference + ByteTrack on a single frame."""
        raw = self.detect_raw_batch([frame_bgr])
        return self.track_from_raw(raw[0] if raw else None, is_new_clip=is_new_clip)

    def release(self) -> None:
        """Free GPU VRAM before sequential SLM inference."""
        try:
            del self.model
        except Exception:
            pass
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def interpolate_ball_intra_clip(
    frames: List[FrameDetections],
    max_gap_frames: int = 12,
) -> int:
    """
    Linearly bridge short ball occlusions ONLY within the same tactical clip_id.
    Returns number of interpolated frames.
    """
    interpolated_count = 0
    clips: Dict[int, List[int]] = {}
    for idx, f in enumerate(frames):
        if f.is_tactical_view:
            clips.setdefault(f.clip_id, []).append(idx)

    for indices in clips.values():
        detected_positions = [i for i in indices if frames[i].ball is not None]
        for k in range(len(detected_positions) - 1):
            i_start = detected_positions[k]
            i_end = detected_positions[k + 1]
            gap = i_end - i_start - 1
            if 1 <= gap <= max_gap_frames:
                b0 = np.asarray(frames[i_start].ball.bbox, dtype=np.float32)
                b1 = np.asarray(frames[i_end].ball.bbox, dtype=np.float32)
                for step in range(1, gap + 1):
                    mid_idx = i_start + step
                    if not frames[mid_idx].is_tactical_view:
                        continue
                    alpha = float(step) / float(gap + 1)
                    interp_box = (1.0 - alpha) * b0 + alpha * b1
                    b_list = [float(v) for v in interp_box.tolist()]
                    frames[mid_idx].ball = TrackedObject(
                        track_id=0,
                        role="ball",
                        bbox=b_list,
                        conf=0.40,
                        foot_px=_center_point(b_list),
                        interpolated=True,
                    )
                    interpolated_count += 1
    return interpolated_count


def benchmark_detectors_on_video(
    video_path: str,
    sample_frames: int = 20,
    include_nafie: bool = True,
) -> Tuple[int, List[DetectorBenchmarkItem], str, str]:
    """
    Empirically benchmark Football-Pretrained YOLO checkpoints against MS COCO
    on identical sampled frames from the uploaded video.
    """
    from ultralytics import YOLO

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video for comparison: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max(1, sample_frames)) if total > 0 else 5
    gate = SceneAndCameraGate(min_green_ratio=0.15, min_players=0)

    sampled: List[np.ndarray] = []
    idx = 0
    while len(sampled) < sample_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            green_ratio, _ = gate.compute_green_ratio_and_hist(frame)
            if green_ratio >= 0.15 or len(sampled) < 3:
                sampled.append(frame)
        idx += 1
    cap.release()

    if not sampled:
        raise ValueError("No readable frames found in uploaded video.")

    keys = ["football_yolo11m", "coco_baseline"]
    if include_nafie:
        keys.insert(1, "nafie_soccernet")

    use_cuda = torch.cuda.is_available()
    use_fp16 = bool(use_cuda and load_vision_config().get("inference", {}).get("fp16", False))
    benchmarks: List[DetectorBenchmarkItem] = []

    for model_key in keys:
        try:
            weights_path, label, source = resolve_detector_weights(model_key)
            model = YOLO(weights_path)
            total_players = 0
            ball_hits = 0
            ref_gk_count = 0
            player_confs: List[float] = []
            ball_confs: List[float] = []
            latencies_ms: List[float] = []

            for frame in sampled:
                t0 = time.perf_counter()
                res = model.predict(
                    source=frame,
                    imgsz=960,
                    conf=0.15,
                    iou=0.50,
                    max_det=60,
                    device=0 if use_cuda else "cpu",
                    verbose=False,
                    **yolo_precision_kwargs(use_fp16),
                )[0]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)

                names = getattr(res, "names", {}) or {}
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                confs = res.boxes.conf.detach().cpu().numpy()
                cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)

                frame_has_ball = False
                for i, raw_cls in enumerate(cls_ids):
                    raw_name = names.get(int(raw_cls), str(raw_cls)) if isinstance(names, dict) else str(raw_cls)
                    role = map_raw_class_to_canonical(model_key, int(raw_cls), raw_name)
                    c = float(confs[i])
                    if role == "player" and c >= 0.25:
                        total_players += 1
                        player_confs.append(c)
                    elif role in ("goalkeeper", "referee") and c >= 0.25:
                        ref_gk_count += 1
                        total_players += 1
                        player_confs.append(c)
                    elif role == "ball" and c >= 0.15:
                        frame_has_ball = True
                        ball_confs.append(c)

                if frame_has_ball:
                    ball_hits += 1

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            n_eval = len(sampled)
            benchmarks.append(
                DetectorBenchmarkItem(
                    model_key=model_key,
                    label=label,
                    source=source,
                    loaded=True,
                    frames_evaluated=n_eval,
                    avg_players_per_frame=round(total_players / n_eval, 2),
                    ball_detection_rate_pct=round(100.0 * ball_hits / n_eval, 1),
                    referee_gk_separated_count=ref_gk_count,
                    mean_player_conf=round(float(np.mean(player_confs)) if player_confs else 0.0, 3),
                    mean_ball_conf=round(float(np.mean(ball_confs)) if ball_confs else 0.0, 3),
                    avg_inference_ms=round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 1),
                )
            )
        except Exception as exc:
            logger.warning("Benchmark failed for %s: %s", model_key, exc)
            benchmarks.append(
                DetectorBenchmarkItem(
                    model_key=model_key,
                    label=model_key,
                    source="unavailable",
                    loaded=False,
                    error=str(exc),
                )
            )

    loaded_items = [b for b in benchmarks if b.loaded]
    if loaded_items:
        winner = max(
            loaded_items,
            key=lambda b: (
                b.ball_detection_rate_pct * 1.5
                + (15.0 if b.referee_gk_separated_count > 0 else 0.0)
                + b.avg_players_per_frame * 2.0
            ),
        )
        winner_key = winner.model_key
    else:
        winner_key = "football_yolo11m"

    coco_item = next((b for b in benchmarks if b.model_key == "coco_baseline" and b.loaded), None)
    best_fb = next((b for b in benchmarks if b.model_key == winner_key and b.loaded), None)
    if coco_item and best_fb and coco_item.model_key != best_fb.model_key:
        summary = (
            f"{best_fb.label} outperformed MS COCO on {len(sampled)} tactical frames: "
            f"ball detection {best_fb.ball_detection_rate_pct:.1f}% vs COCO {coco_item.ball_detection_rate_pct:.1f}%, "
            f"and separated {best_fb.referee_gk_separated_count} goalkeeper/referee instances "
            f"(COCO lumps all personnel into generic 'person', polluting team clustering & formations)."
        )
    else:
        summary = (
            f"Evaluated {len(sampled)} frames. Football-pretrained detectors isolate small aerial balls "
            f"and separate referees/goalkeepers from outfielders, whereas MS COCO cannot distinguish pitch roles."
        )

    return len(sampled), benchmarks, winner_key, summary
