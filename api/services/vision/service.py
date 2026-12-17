"""
TacticalVisionService — Streaming Domain Facade for Clip & Full 90-Minute Matches.

Orchestrates the 7-stage computer-vision pipeline in bounded rolling windows (`O(W)`
RAM, typically < 150 MB even for a 100-minute 150k-frame match) with:
  - Sampling preset resolution (clip_hd / full_match_tactical 5Hz / full_match_fast 3Hz)
  - Continuous ByteTrack tracking across windows + shot-cut resets
  - Automatic half-time side-swap detection & 1st-half display normalization
  - Single-pass JPEG-buffered H.264 MP4 streaming (full / highlights / none)
  - Chronological 15-minute period breakdowns (`TacticalPeriodSummary`)
  - Cooperative job cancellation + CUDA VRAM flush before sequential SLM synthesis
"""

from __future__ import annotations

import gc
import logging
import math
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from api.repositories.vision_repo import VisionRepository
from vision.models_registry import load_vision_config
from vision.schemas import (
    AnalyzeVideoRequest,
    AttackProfileMetrics,
    DefenseProfileMetrics,
    PassMetrics,
    PossessionMetrics,
    SceneSummaryMetrics,
    TacticalMatchAnalysisResult,
    TacticalPeriodSummary,
    TeamNetworkEdge,
    TeamNetworkNode,
    TeamNetworkSummary,
    TeamTacticalProfile,
)

if TYPE_CHECKING:
    from vision.pipeline.detector_tracker import FrameDetections
    from vision.viz.annotator import TacticalVideoAnnotator

logger = logging.getLogger("vision.domain")

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


@dataclass
class RunningJobContext:
    """Mutable progress & cancellation hooks passed from VisionApiService."""

    job_id: str
    cancel_event: threading.Event
    set_stage: Callable[[int, str, int], None]
    log: Callable[[str], None]
    update_progress: Callable[[int, int, int, int, float, Optional[int], int], None]
    set_video_output: Callable[[Path], None]


@dataclass
class _BucketAccumulator:
    period_label: str
    half: int
    start_s: float
    end_s: float
    tactical_frames: int = 0
    team_a_attack_dir: int = 1
    ctrl_frames: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    passes_comp: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    passes_prog: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})
    atk_xs: Dict[int, List[float]] = field(default_factory=lambda: {1: [], 2: []})
    def_xs: Dict[int, List[float]] = field(default_factory=lambda: {1: [], 2: []})
    def_heights: Dict[int, List[float]] = field(default_factory=lambda: {1: [], 2: []})
    exposed_gaps: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0})


def build_period_summaries(
    buckets: Dict[int, _BucketAccumulator],
) -> List[TacticalPeriodSummary]:
    """Finalize chronological 15-minute period metrics from accumulated buckets."""
    from vision.analytics.tactical_shape import AttackDefenseShapeAnalyzer

    out: List[TacticalPeriodSummary] = []
    for b_idx in sorted(buckets.keys()):
        b = buckets[b_idx]
        if b.tactical_frames <= 0:
            continue
        tot_ctrl = b.ctrl_frames[1] + b.ctrl_frames[2]
        poss_a = 50.0 if tot_ctrl == 0 else round(100.0 * b.ctrl_frames[1] / tot_ctrl, 1)
        poss_b = round(100.0 - poss_a, 1) if tot_ctrl > 0 else 50.0

        def _form(xs_list: List[float], fallback_xs: List[float]) -> str:
            arr = np.asarray(xs_list or fallback_xs, dtype=np.float32)
            if len(arr) < 4:
                return "N/A"
            form, _, _, _ = AttackDefenseShapeAnalyzer._estimate_formation_and_lines(arr)
            return form

        atk_fa = _form(b.atk_xs[1], b.def_xs[1])
        def_fa = _form(b.def_xs[1], b.atk_xs[1])
        atk_fb = _form(b.atk_xs[2], b.def_xs[2])
        def_fb = _form(b.def_xs[2], b.atk_xs[2])
        lh_a = round(float(np.mean(b.def_heights[1])) if b.def_heights[1] else 0.0, 1)
        lh_b = round(float(np.mean(b.def_heights[2])) if b.def_heights[2] else 0.0, 1)

        out.append(
            TacticalPeriodSummary(
                period_label=b.period_label,
                half=b.half,
                start_s=round(b.start_s, 1),
                end_s=round(b.end_s, 1),
                tactical_frames=b.tactical_frames,
                team_a_attack_dir=b.team_a_attack_dir,
                possession_pct_a=poss_a,
                possession_pct_b=poss_b,
                passes_completed_a=b.passes_comp[1],
                passes_completed_b=b.passes_comp[2],
                progressive_passes_a=b.passes_prog[1],
                progressive_passes_b=b.passes_prog[2],
                atk_formation_a=atk_fa,
                def_formation_a=def_fa,
                atk_formation_b=atk_fb,
                def_formation_b=def_fb,
                def_line_height_a_m=lh_a,
                def_line_height_b_m=lh_b,
                exposed_gaps_a=b.exposed_gaps[1],
                exposed_gaps_b=b.exposed_gaps[2],
            )
        )
    return out


class TacticalVisionService:
    """Domain Facade coordinating repository I/O, CV providers, streaming analytics, and SLM handoff."""

    def __init__(self, repository: VisionRepository) -> None:
        self.repository = repository

    @staticmethod
    def _resolve_detector_cls() -> Optional[type]:
        vs_mod = sys.modules.get("api.services.vision_service")
        if vs_mod is not None:
            return getattr(vs_mod, "FootballDetectorTracker", None)
        return None

    @staticmethod
    def resolve_sampling_plan(
        req: AnalyzeVideoRequest,
        src_fps: float,
        src_total: int,
        stream_cfg: Dict[str, Any],
    ) -> Tuple[int, int, int, int, int, int, str]:
        """Return (stride, max_frames, start_src_idx, end_src_idx, planned_samples, window_size, render_mode)."""
        fields_set = getattr(req, "model_fields_set", set())
        tactical_hz = float(stream_cfg.get("tactical_target_hz", 5.0))
        fast_hz = float(stream_cfg.get("fast_target_hz", 3.0))

        stride = int(req.frame_stride)
        max_frames = int(req.max_frames)

        if req.sampling_preset == "clip_hd":
            if "frame_stride" not in fields_set:
                stride = 2
            if "max_frames" not in fields_set:
                max_frames = 450
        elif req.sampling_preset == "full_match_tactical":
            if "frame_stride" not in fields_set:
                stride = max(1, min(30, int(round(src_fps / max(1.0, tactical_hz)))))
            if "max_frames" not in fields_set:
                max_frames = 0
        elif req.sampling_preset == "full_match_fast":
            if "frame_stride" not in fields_set:
                stride = max(1, min(30, int(round(src_fps / max(1.0, fast_hz)))))
            if "max_frames" not in fields_set:
                max_frames = 0

        start_src = max(0, int(round(float(req.start_minute) * 60.0 * src_fps)))
        if src_total > 0:
            start_src = min(start_src, max(0, src_total - 1))

        if req.end_minute is not None:
            end_src = max(start_src, int(round(float(req.end_minute) * 60.0 * src_fps)))
            if src_total > 0:
                end_src = min(end_src, src_total - 1)
        elif src_total > 0:
            end_src = src_total - 1
        else:
            end_src = max_frames * stride if max_frames > 0 else 300000

        raw_span = max(1, end_src - start_src + 1)
        span_samples = (raw_span + stride - 1) // stride
        planned_samples = min(max_frames, span_samples) if max_frames > 0 else span_samples
        planned_samples = max(1, planned_samples)
        window_size = max(30, int(req.window_size_frames or stream_cfg.get("window_size_frames", 360)))
        effective_render = "none" if not req.render_video else req.render_mode
        return stride, max_frames, start_src, end_src, planned_samples, window_size, effective_render

    @staticmethod
    def _lookup_kg_context(rag_system: Any, team_a_name: str, team_b_name: str) -> str:
        """Fetch optional canonical club tactical baselines when team names match KG registry."""
        if rag_system is None or getattr(rag_system, "kg", None) is None:
            return ""
        try:
            from data.team_registry import normalize_team_name

            chunks: List[str] = []
            for raw_name in (team_a_name, team_b_name):
                canon = normalize_team_name(raw_name)
                if canon in ("Team A", "Team B", raw_name) and raw_name.startswith("Team "):
                    continue
                profile = rag_system.kg.get_team_profile(canon)
                if profile:
                    chunks.append(
                        f"{canon}: atk='{profile.get('attack_headline', 'N/A')}', "
                        f"def='{profile.get('defense_headline', 'N/A')}'"
                    )
            return " | ".join(chunks)
        except Exception:
            return ""

    def run_pipeline(
        self,
        ctx: RunningJobContext,
        video_path: Path,
        req: AnalyzeVideoRequest,
        rag_system: Any = None,
    ) -> Optional[TacticalMatchAnalysisResult]:
        """Execute streaming 7-stage analysis and return final result (or None if cancelled)."""
        import cv2
        import networkx as nx
        import torch

        from vision.analytics.possession_passes import FramePossessionState, PassEvent, PossessionAndPassTracker
        from vision.analytics.slm_bridge import generate_slm_tactical_summary
        from vision.analytics.strengths_weaknesses import TacticalStrengthsWeaknessesEngine
        from vision.analytics.tactical_shape import AttackDefenseShapeAnalyzer
        from vision.analytics.team_network import TeamNetworkAnalyzer
        from vision.pipeline.detector_tracker import FrameDetections, interpolate_ball_intra_clip
        from vision.pipeline.homography import PitchHomographyMapper
        from vision.pipeline.scene_filter import SceneAndCameraGate
        from vision.pipeline.team_classifier import HybridTeamExtractor
        from vision.providers.base import get_detector_provider
        from vision.viz.annotator import TacticalVideoAnnotator, _ensure_vibrant_bgr

        detector = None
        homography = None
        annotator: Optional[TacticalVideoAnnotator] = None
        cap = None
        warnings: List[str] = []

        cfg = load_vision_config()
        scene_cfg = cfg.get("scene_gate", {})
        inf_cfg = cfg.get("inference", {})
        poss_cfg = cfg.get("possession_and_passes", {})
        shape_cfg = cfg.get("tactical_shape", {})
        stream_cfg = cfg.get("streaming", {})
        pf_cfg = cfg.get("pitch_filter", {})
        pf_px = float(pf_cfg.get("player_margin_x_m", 1.0))
        pf_py = float(pf_cfg.get("player_margin_y_m", 0.9))
        pf_gkx = float(pf_cfg.get("gk_goal_mouth_margin_x_m", 1.8))
        pf_bx = float(pf_cfg.get("ball_margin_x_m", 1.5))
        pf_by = float(pf_cfg.get("ball_margin_y_m", 1.5))
        pf_border = float(pf_cfg.get("border_turf_zone_m", 2.0))
        pf_green = float(pf_cfg.get("min_foot_green_ratio", 0.08))
        pf_rad = int(pf_cfg.get("foot_turf_radius_px", 16))

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot decode video {video_path}")

        try:
            src_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 540)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0

            stride, max_frames, start_src, end_src, planned_samples, window_size, effective_render = (
                self.resolve_sampling_plan(req, src_fps, src_total, stream_cfg)
            )
            eff_fps = max(1.0, src_fps / float(stride))
            total_windows = max(1, (planned_samples + window_size - 1) // window_size)

            ctx.update_progress(0, planned_samples, 0, total_windows, 0.0, None, 8)
            ctx.set_stage(1, f"Loading {req.detector_model} & Pitch Calibrator", 8)
            ctx.log(
                f"Starting streaming analysis on {video_path.name} "
                f"(preset={req.sampling_preset}, stride={stride}, max={'ALL' if max_frames == 0 else max_frames}, "
                f"win={window_size}, windows≈{total_windows}, render={effective_render})"
            )

            det_kwargs = dict(
                imgsz=int(inf_cfg.get("imgsz", 960)),
                conf_player=float(inf_cfg.get("conf_player", 0.22)),
                conf_ball=float(inf_cfg.get("conf_ball", 0.15)),
                iou_nms=float(inf_cfg.get("iou_nms", 0.50)),
                fp16=bool(inf_cfg.get("fp16", False)),
                fps=eff_fps,
                track_low_conf=float(inf_cfg.get("track_low_conf", 0.10)),
                person_dedup_iou=float(inf_cfg.get("person_dedup_iou", 0.60)),
                max_coast_frames=int(inf_cfg.get("max_coast_frames", 4)),
                bbox_ema_alpha=float(inf_cfg.get("bbox_ema_alpha", 0.45)),
            )
            det_override = self._resolve_detector_cls()
            try:
                detector = get_detector_provider(req.detector_model, detector_cls=det_override, **det_kwargs)
            except Exception as exc:
                if req.detector_model != "coco_baseline":
                    warnings.append(f"Primary weights '{req.detector_model}' unavailable ({exc}); fell back to coco_baseline.")
                    ctx.log(warnings[-1])
                    detector = get_detector_provider("coco_baseline", detector_cls=det_override, **det_kwargs)
                else:
                    raise
            detector_used_key = getattr(detector, "model_key", None) or req.detector_model

            scene_gate = SceneAndCameraGate(
                min_green_ratio=float(scene_cfg.get("min_green_ratio", 0.25)),
                min_players=int(scene_cfg.get("min_players", 6)),
                cut_hist_corr=float(scene_cfg.get("cut_hist_corr", 0.68)),
            )
            team_extractor = HybridTeamExtractor()
            homography = PitchHomographyMapper(
                use_pitch_keypoints=req.use_pitch_keypoints,
                keypoint_stride=int(inf_cfg.get("keypoint_stride", 3)),
                keypoint_conf=float(inf_cfg.get("keypoint_conf", 0.45)),
                ema_alpha=float(inf_cfg.get("homography_ema_alpha", 0.25)),
                fp16=bool(inf_cfg.get("fp16", False)),
            )

            team_names = {1: req.team_a_name, 2: req.team_b_name}
            net_analyzer = TeamNetworkAnalyzer(
                passing_lane_block_m=float(poss_cfg.get("passing_lane_block_m", 1.6)),
                exposed_gap_m=float(shape_cfg.get("exposed_gap_m", 16.0)),
            )
            poss_tracker = PossessionAndPassTracker(
                possession_radius_m=float(poss_cfg.get("possession_radius_m", 2.8)),
                confirm_frames=max(1, int(poss_cfg.get("possession_confirm_frames", 3)) // max(1, stride)),
                min_pass_dist_m=float(poss_cfg.get("min_pass_dist_m", 3.0)),
                progressive_gain_m=float(poss_cfg.get("progressive_gain_m", 10.0)),
            )
            shape_analyzer = AttackDefenseShapeAnalyzer(
                pressing_radius_m=float(shape_cfg.get("pressing_radius_m", 5.0)),
                high_press_line_m=float(shape_cfg.get("high_press_line_m", 44.0)),
                low_block_line_m=float(shape_cfg.get("low_block_line_m", 28.0)),
            )

            # Global match streaming accumulators (constant O(1) memory)
            sampled_total = 0
            tactical_total = 0
            filtered_total = 0
            off_pitch_people_filtered = 0
            off_pitch_balls_filtered = 0
            kp_frames = 0
            fb_frames = 0
            seen_clip_ids: Set[int] = set()
            min_ts_seen: Optional[float] = None
            max_ts_seen: float = 0.0

            initial_dirs: Optional[Dict[int, int]] = None
            cur_dirs: Optional[Dict[int, int]] = None
            halftime_swap_detected = False

            ctrl_frames_tot = {1: 0, 2: 0}
            third_frames_tot: Dict[int, Dict[str, int]] = {
                1: {"def": 0, "mid": 0, "att": 0},
                2: {"def": 0, "mid": 0, "att": 0},
            }
            pass_stats_tot: Dict[int, Dict[str, Any]] = {
                1: {"total": 0, "comp": 0, "prog": 0, "f3": 0, "box": 0, "turn": 0, "lens": [], "prog_m": 0.0, "tot_m": 0.0},
                2: {"total": 0, "comp": 0, "prog": 0, "f3": 0, "box": 0, "turn": 0, "lens": [], "prog_m": 0.0, "tot_m": 0.0},
            }
            role_xy_sum: Dict[int, Dict[str, List[float]]] = {1: {}, 2: {}}
            role_touches_tot: Dict[int, Dict[str, int]] = {1: defaultdict(int), 2: defaultdict(int)}
            edge_agg_tot: Dict[int, Dict[Tuple[str, str], Dict[str, Any]]] = {1: {}, 2: {}}
            passes_made_tot: Dict[int, Dict[str, int]] = {1: defaultdict(int), 2: defaultdict(int)}
            passes_recv_tot: Dict[int, Dict[str, int]] = {1: defaultdict(int), 2: defaultdict(int)}
            open_lanes_weighted: Dict[int, List[Tuple[float, int]]] = {1: [], 2: []}

            shape_weighted: Dict[int, Dict[str, Any]] = {
                tid: {
                    "atk_frames": 0,
                    "def_frames": 0,
                    "atk_w": [], "atk_d": [], "atk_hull": [], "atk_dh": [], "atk_cx": [], "atk_cy": [], "atk_dm": [], "atk_ma": [],
                    "def_w": [], "def_d": [], "def_hull": [], "def_dh": [], "def_cx": [], "def_cy": [], "def_dm": [], "def_ma": [],
                    "left_ch": [], "mid_ch": [], "right_ch": [], "counter_spd": [],
                    "press": [], "contraction": [], "exposed": 0,
                    "atk_xs_sample": [], "def_xs_sample": [],
                }
                for tid in (1, 2)
            }
            period_bucket_sec = float(stream_cfg.get("period_bucket_sec", 900.0))
            buckets: Dict[int, _BucketAccumulator] = {}

            out_mp4: Optional[Path] = None
            video_url: Optional[str] = None
            stream_opened = False
            if effective_render != "none":
                out_mp4 = self.repository.job_dir(ctx.job_id) / "annotated.mp4"

            ctx.set_stage(2, "Streaming Detection, Tracking, Calibration & Networks", 12)
            if start_src > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_src)
            raw_idx = start_src
            batch_size = 4
            has_batch = callable(getattr(detector, "detect_raw_batch", None)) and callable(
                getattr(detector, "track_from_raw", None)
            )
            stage_t0 = time.perf_counter()
            last_logged_frame = 0
            window_idx = 0

            def _filter_person_group(
                frame_bgr: np.ndarray,
                H: np.ndarray,
                h_src: str,
                objs: List[Any],
                allow_gk_mouth: bool = False,
            ) -> List[Any]:
                """Drop off-pitch managers/substitutes/staff outside field bounds & turf."""
                nonlocal off_pitch_people_filtered
                kept: List[Any] = []
                gk_margin = pf_gkx if allow_gk_mouth else None
                for obj in objs:
                    ok, pitch_xy = PitchHomographyMapper.is_point_on_pitch(
                        H,
                        obj.foot_px,
                        margin_x_m=pf_px,
                        margin_y_m=pf_py,
                        allow_goal_mouth_x_m=gk_margin,
                    )
                    if not ok or pitch_xy is None:
                        off_pitch_people_filtered += 1
                        continue
                    in_goal_mouth = (
                        allow_gk_mouth
                        and 28.5 <= pitch_xy[1] <= 39.5
                        and (pitch_xy[0] <= 1.0 or pitch_xy[0] >= (PITCH_LENGTH_M - 1.0))
                    )
                    near_border = (
                        pitch_xy[0] < pf_border
                        or pitch_xy[0] > (PITCH_LENGTH_M - pf_border)
                        or pitch_xy[1] < pf_border
                        or pitch_xy[1] > (PITCH_WIDTH_M - pf_border)
                    )
                    if (h_src != "keypoints" or near_border) and not in_goal_mouth:
                        if not PitchHomographyMapper.is_foot_on_turf(
                            frame_bgr, obj.foot_px, radius_px=pf_rad, min_green_ratio=pf_green
                        ):
                            off_pitch_people_filtered += 1
                            continue
                    obj.pitch_xy = pitch_xy
                    kept.append(obj)
                return kept

            def _filter_on_pitch_ball(frame_bgr: np.ndarray, H: np.ndarray, h_src: str, ball_obj: Any, use_detector_cands: bool) -> Any:
                """Select best on-pitch match ball and reject off-pitch spare balls / signage."""
                nonlocal off_pitch_balls_filtered
                if use_detector_cands and hasattr(detector, "select_on_pitch_ball"):
                    selected, rej = detector.select_on_pitch_ball(
                        H,
                        margin_x_m=pf_bx,
                        margin_y_m=pf_by,
                        frame_bgr=frame_bgr,
                        h_src=h_src,
                        min_foot_green_ratio=min(0.05, pf_green),
                    )
                    off_pitch_balls_filtered += rej
                    return selected
                if ball_obj is None:
                    return None
                ok, b_xy = PitchHomographyMapper.is_point_on_pitch(
                    H, ball_obj.foot_px, margin_x_m=pf_bx, margin_y_m=pf_by
                )
                if not ok or b_xy is None:
                    off_pitch_balls_filtered += 1
                    return None
                ball_obj.pitch_xy = b_xy
                return ball_obj

            def _process_window(
                win_idx: int,
                win_frames: List[FrameDetections],
                win_jpegs: List[Tuple[int, bytes]],
            ) -> None:
                nonlocal tactical_total, filtered_total, fb_frames
                nonlocal initial_dirs, cur_dirs, halftime_swap_detected, stream_opened, video_url

                if not win_frames:
                    return

                # Relax strict pitch gate once on first window if 0 frames passed (e.g. non-standard grass)
                win_tac = sum(1 for f in win_frames if f.is_tactical_view)
                if win_idx == 0 and tactical_total == 0 and win_tac == 0 and win_jpegs:
                    jpg_map = dict(win_jpegs)
                    promoted = 0
                    for fd in win_frames:
                        if (len(fd.players) + len(fd.goalkeepers)) >= 4 and fd.frame_idx in jpg_map:
                            arr = np.frombuffer(jpg_map[fd.frame_idx], dtype=np.uint8)
                            frm = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if frm is None:
                                continue
                            fd.is_tactical_view = True
                            tactical_total += 1
                            filtered_total = max(0, filtered_total - 1)
                            H_fb = PitchHomographyMapper._estimate_trapezoid_fallback(frm)
                            H_inv_fb = np.linalg.inv(H_fb) if abs(float(np.linalg.det(H_fb))) > 1e-8 else None
                            fd.players = _filter_person_group(frm, H_fb, "trapezoid_fallback", fd.players)
                            fd.goalkeepers = _filter_person_group(frm, H_fb, "trapezoid_fallback", fd.goalkeepers, allow_gk_mouth=True)
                            fd.referees = _filter_person_group(frm, H_fb, "trapezoid_fallback", fd.referees)
                            fd.ball = _filter_on_pitch_ball(frm, H_fb, "trapezoid_fallback", fd.ball, use_detector_cands=False)
                            team_extractor.assign_teams(frm, fd.clip_id, fd.players, fd.goalkeepers)
                            fd.H_img_to_pitch = H_fb
                            fd.H_pitch_to_img = H_inv_fb
                            fd.homography_source = "trapezoid_fallback"
                            fb_frames += 1
                            promoted += 1
                    if promoted:
                        warnings.append("Strict green-pitch gate matched 0 frames; promoted frames with >= 4 players.")
                        ctx.log(warnings[-1])

                interpolate_ball_intra_clip(
                    win_frames, max_gap_frames=int(inf_cfg.get("max_ball_interp_frames", 15))
                )
                for fd in win_frames:
                    if fd.is_tactical_view and fd.ball is not None and fd.ball.pitch_xy is None and fd.H_img_to_pitch is not None:
                        fd.ball.pitch_xy = PitchHomographyMapper.project_point(fd.H_img_to_pitch, fd.ball.foot_px)

                team_extractor.harmonize_clip_tracks(win_frames)

                tac_in_win = [f for f in win_frames if f.is_tactical_view]
                if not tac_in_win:
                    if effective_render == "full" and stream_opened and annotator is not None:
                        win_map = {f.frame_idx: f for f in win_frames}
                        annotator.write_window_frames(win_jpegs, win_map, {}, {}, highlight_only=False)
                    return

                win_dirs = TeamNetworkAnalyzer.infer_window_attack_dirs(win_frames, prev_dirs=cur_dirs)
                if initial_dirs is None and len(tac_in_win) >= 6:
                    initial_dirs = dict(win_dirs)
                elif initial_dirs is not None and len(tac_in_win) >= 20 and win_dirs[1] != initial_dirs[1]:
                    halftime_swap_detected = True
                cur_dirs = dict(win_dirs)
                canon_dirs = initial_dirs or cur_dirs

                net_analyzer.assign_canonical_roles(win_frames, attack_dirs=win_dirs)
                win_poss, win_pass_m, win_pass_events, win_states = poss_tracker.analyze(
                    win_frames, attack_dirs=win_dirs
                )
                win_overlays, win_avg_lanes = net_analyzer.build_live_frame_overlays(
                    win_frames, win_states, attack_dirs=win_dirs
                )
                win_atk, win_def = shape_analyzer.analyze(
                    win_frames, win_states, win_pass_events, win_overlays, fps=eff_fps, attack_dirs=win_dirs
                )

                # Accumulate period timeline buckets
                for fd in tac_in_win:
                    st = win_states.get(fd.frame_idx)
                    ov = win_overlays.get(fd.frame_idx)
                    b_idx = int(max(0.0, fd.timestamp_s) // period_bucket_sec)
                    if b_idx not in buckets:
                        s_min = int(round((b_idx * period_bucket_sec) / 60.0))
                        e_min = int(round(((b_idx + 1) * period_bucket_sec) / 60.0))
                        half_num = 1 if (b_idx * period_bucket_sec) < 2700.0 else 2
                        buckets[b_idx] = _BucketAccumulator(
                            period_label=f"{s_min}'-{e_min}'",
                            half=half_num,
                            start_s=b_idx * period_bucket_sec,
                            end_s=(b_idx + 1) * period_bucket_sec,
                            team_a_attack_dir=win_dirs[1],
                        )
                    b = buckets[b_idx]
                    b.tactical_frames += 1
                    b.team_a_attack_dir = win_dirs[1]
                    poss_t = st.possessing_team if st else 0
                    if poss_t in (1, 2):
                        b.ctrl_frames[poss_t] += 1
                    if ov is not None and poss_t in (1, 2):
                        def_t = 2 if poss_t == 1 else 1
                        b.exposed_gaps[def_t] += len(ov.exposed_gaps)

                    for tid in (1, 2):
                        atk_d = win_dirs[tid]
                        phase = "atk" if poss_t == tid else "def"
                        xs_norm = [
                            (o.pitch_xy[0] if atk_d == 1 else (PITCH_LENGTH_M - o.pitch_xy[0]))
                            for o in fd.players
                            if o.team_id == tid and o.pitch_xy is not None
                        ]
                        if xs_norm:
                            target_xs = b.atk_xs[tid] if phase == "atk" else b.def_xs[tid]
                            if len(target_xs) < 1200:
                                target_xs.extend(xs_norm)
                            if phase == "def" and len(xs_norm) >= 3:
                                b.def_heights[tid].append(float(np.min(xs_norm)))

                for ev in win_pass_events:
                    if ev.completed:
                        ts_ev = next((f.timestamp_s for f in tac_in_win if f.frame_idx == ev.frame_end), tac_in_win[-1].timestamp_s)
                        b_idx = int(max(0.0, ts_ev) // period_bucket_sec)
                        if b_idx in buckets:
                            buckets[b_idx].passes_comp[ev.team_id] += 1
                            if ev.progressive:
                                buckets[b_idx].passes_prog[ev.team_id] += 1

                # Accumulate global possession, passes, role coordinates, and shapes
                flip_display = win_dirs[1] != canon_dirs[1]
                for tid in (1, 2):
                    ctrl_n = win_poss[tid].controlled_frames
                    ctrl_frames_tot[tid] += ctrl_n
                    third_frames_tot[tid]["def"] += int(round(ctrl_n * win_poss[tid].defensive_third_pct / 100.0))
                    third_frames_tot[tid]["mid"] += int(round(ctrl_n * win_poss[tid].middle_third_pct / 100.0))
                    third_frames_tot[tid]["att"] += int(round(ctrl_n * win_poss[tid].attacking_third_pct / 100.0))

                    ps = pass_stats_tot[tid]
                    pm = win_pass_m[tid]
                    ps["total"] += pm.total_passes
                    ps["comp"] += pm.completed_passes
                    ps["prog"] += pm.progressive_passes
                    ps["f3"] += pm.final_third_entries
                    ps["box"] += pm.box_passes
                    ps["turn"] += pm.turnovers

                    open_lanes_weighted[tid].append((win_avg_lanes.get(tid, 0.0), max(1, len(tac_in_win))))

                    sw = shape_weighted[tid]
                    a_s, d_s = win_atk[tid], win_def[tid]
                    af = max(1, a_s.frames_observed) if (a_s.width_m > 0 or a_s.frames_observed > 0) else 0
                    df = max(1, d_s.frames_observed) if (d_s.width_m > 0 or d_s.frames_observed > 0) else 0
                    if af > 0:
                        sw["atk_frames"] += af
                        sw["atk_w"].append((a_s.width_m, af))
                        sw["atk_d"].append((a_s.depth_m, af))
                        sw["atk_hull"].append((a_s.hull_area_m2, af))
                        sw["atk_dh"].append((a_s.defensive_line_height_m, af))
                        sw["atk_cx"].append((a_s.team_centroid_x_m, af))
                        sw["atk_cy"].append((a_s.team_centroid_y_m, af))
                        sw["atk_dm"].append((a_s.def_mid_gap_m, af))
                        sw["atk_ma"].append((a_s.mid_att_gap_m, af))
                        sw["left_ch"].append((a_s.left_channel_pct, af))
                        sw["mid_ch"].append((a_s.center_halfspace_pct, af))
                        sw["right_ch"].append((a_s.right_channel_pct, af))
                        if a_s.counter_attack_speed_mps > 0:
                            sw["counter_spd"].append((a_s.counter_attack_speed_mps, af))
                    if df > 0:
                        sw["def_frames"] += df
                        sw["def_w"].append((d_s.width_m, df))
                        sw["def_d"].append((d_s.depth_m, df))
                        sw["def_hull"].append((d_s.hull_area_m2, df))
                        sw["def_dh"].append((d_s.defensive_line_height_m, df))
                        sw["def_cx"].append((d_s.team_centroid_x_m, df))
                        sw["def_cy"].append((d_s.team_centroid_y_m, df))
                        sw["def_dm"].append((d_s.def_mid_gap_m, df))
                        sw["def_ma"].append((d_s.mid_att_gap_m, df))
                        sw["press"].append((d_s.pressing_intensity, df))
                        if d_s.recovery_contraction_m2_per_s > 0:
                            sw["contraction"].append((d_s.recovery_contraction_m2_per_s, df))
                        sw["exposed"] += d_s.exposed_channels_count

                    # Bounded normalized x sample reservoir for global formation accuracy
                    for f in tac_in_win:
                        st = win_states.get(f.frame_idx)
                        pt = st.possessing_team if st else 0
                        atk_d = win_dirs[tid]
                        xs_n = [
                            (o.pitch_xy[0] if atk_d == 1 else (PITCH_LENGTH_M - o.pitch_xy[0]))
                            for o in f.players
                            if o.team_id == tid and o.pitch_xy is not None
                        ]
                        if pt == tid and len(sw["atk_xs_sample"]) < 4500:
                            sw["atk_xs_sample"].extend(xs_n)
                        elif pt != tid and len(sw["def_xs_sample"]) < 4500:
                            sw["def_xs_sample"].extend(xs_n)

                for f in tac_in_win:
                    for obj in f.players + f.goalkeepers:
                        if obj.team_id in (1, 2) and obj.pitch_xy is not None and obj.canonical_role:
                            dx = (PITCH_LENGTH_M - obj.pitch_xy[0]) if flip_display else obj.pitch_xy[0]
                            dy = (PITCH_WIDTH_M - obj.pitch_xy[1]) if flip_display else obj.pitch_xy[1]
                            acc = role_xy_sum[obj.team_id].setdefault(obj.canonical_role, [0.0, 0.0, 0.0])
                            acc[0] += float(dx)
                            acc[1] += float(dy)
                            acc[2] += 1.0

                for ev in win_pass_events:
                    atk_d = win_dirs[ev.team_id]
                    if ev.completed:
                        ps = pass_stats_tot[ev.team_id]
                        ps["lens"].append(ev.distance_m)
                        ps["prog_m"] += max(0.0, (ev.to_xy[0] - ev.from_xy[0]) * atk_d)
                        ps["tot_m"] += max(1e-3, ev.distance_m)

                        u, v = ev.from_role or "CM", ev.to_role or "CM"
                        if u != v:
                            passes_made_tot[ev.team_id][u] += 1
                            passes_recv_tot[ev.team_id][v] += 1
                            role_touches_tot[ev.team_id][u] += 1
                            role_touches_tot[ev.team_id][v] += 1
                            rec = edge_agg_tot[ev.team_id].setdefault((u, v), {"count": 0, "prog": 0, "dist_sum": 0.0})
                            rec["count"] += 1
                            if ev.progressive:
                                rec["prog"] += 1
                            rec["dist_sum"] += ev.distance_m

                self.repository.append_window_telemetry(ctx.job_id, win_idx, win_frames, win_states)

                if effective_render != "none" and annotator is not None and out_mp4 is not None:
                    if not stream_opened:
                        annotator.col_a = _ensure_vibrant_bgr(team_extractor.team_rgb_colors.get(1, [0, 255, 102]), (102, 255, 0))
                        annotator.col_b = _ensure_vibrant_bgr(team_extractor.team_rgb_colors.get(2, [255, 175, 0]), (0, 175, 255))
                        annotator.open_stream(out_mp4, src_w, src_h, eff_fps)
                        stream_opened = True

                    tot_c = max(1, ctrl_frames_tot[1] + ctrl_frames_tot[2])
                    pa = 50.0 if (ctrl_frames_tot[1] + ctrl_frames_tot[2] == 0) else (100.0 * ctrl_frames_tot[1] / tot_c)
                    annotator.update_hud_metrics(
                        possession_pct_a=pa,
                        possession_pct_b=100.0 - pa if (ctrl_frames_tot[1] + ctrl_frames_tot[2] > 0) else 50.0,
                        passes_a=pass_stats_tot[1]["comp"],
                        passes_b=pass_stats_tot[2]["comp"],
                        atk_form_a=win_atk[1].formation,
                        def_form_b=win_def[2].formation,
                    )

                    hl_only = effective_render == "highlights" and planned_samples > 450
                    key_idxs: Optional[Set[int]] = None
                    if hl_only:
                        key_idxs = set()
                        pass_set = {ev.frame_start for ev in win_pass_events} | {ev.frame_end for ev in win_pass_events}
                        for idx_w, f_w in enumerate(win_frames):
                            if f_w.frame_idx in pass_set:
                                for near in win_frames[max(0, idx_w - 6): min(len(win_frames), idx_w + 7)]:
                                    key_idxs.add(near.frame_idx)

                    win_map = {f.frame_idx: f for f in win_frames}
                    annotator.write_window_frames(
                        win_jpegs,
                        win_map,
                        win_states,
                        win_overlays,
                        key_frame_idxs=key_idxs,
                        highlight_only=hl_only,
                    )

            if effective_render != "none":
                annotator = TacticalVideoAnnotator(
                    team_a_name=req.team_a_name,
                    team_b_name=req.team_b_name,
                    team_a_rgb=[0, 255, 102],
                    team_b_rgb=[255, 175, 0],
                    possession_pct_a=50.0,
                    possession_pct_b=50.0,
                    passes_a=0,
                    passes_b=0,
                    atk_form_a="N/A",
                    def_form_b="N/A",
                )

            window_frames: List[FrameDetections] = []
            window_jpegs: List[Tuple[int, bytes]] = []
            pending_batch: List[Tuple[int, np.ndarray]] = []

            def _consume_batch(batch_items: List[Tuple[int, np.ndarray]]) -> None:
                nonlocal sampled_total, tactical_total, filtered_total, kp_frames, fb_frames
                nonlocal min_ts_seen, max_ts_seen, last_logged_frame, window_idx, window_frames, window_jpegs

                if not batch_items:
                    return
                if has_batch:
                    raw_results = detector.detect_raw_batch([frm for _, frm in batch_items])
                else:
                    raw_results = [None] * len(batch_items)

                for (r_idx, frame), raw_res in zip(batch_items, raw_results):
                    if has_batch:
                        green_r, _ = scene_gate.compute_green_ratio_and_hist(frame)
                        raw_n = len(raw_res.boxes) if (raw_res is not None and getattr(raw_res, "boxes", None) is not None) else 0
                        scene_info = scene_gate.evaluate(frame, raw_n)
                        players, gks, refs, ball = detector.track_from_raw(raw_res, is_new_clip=scene_info.is_new_clip)
                        scene_info.is_tactical_view = (
                            scene_info.green_ratio >= scene_gate.min_green_ratio
                            and (len(players) + len(gks)) >= scene_gate.min_players
                        )
                    else:
                        players, gks, refs, ball = detector.detect_and_track(frame, is_new_clip=False)
                        scene_info = scene_gate.evaluate(frame, len(players) + len(gks))
                        if scene_info.is_new_clip:
                            detector.reset_tracker()
                            players, gks, refs, ball = detector.detect_and_track(frame, is_new_clip=False)

                    ts_s = round(r_idx / src_fps, 3)
                    if min_ts_seen is None:
                        min_ts_seen = ts_s
                    max_ts_seen = max(max_ts_seen, ts_s)

                    if scene_info.is_tactical_view:
                        H, H_inv, h_src = homography.get_homography(frame, r_idx, scene_info.clip_id)
                        players = _filter_person_group(frame, H, h_src, players)
                        gks = _filter_person_group(frame, H, h_src, gks, allow_gk_mouth=True)
                        refs = _filter_person_group(frame, H, h_src, refs)
                        ball = _filter_on_pitch_ball(frame, H, h_src, ball, use_detector_cands=True)

                        if (len(players) + len(gks)) < max(2, scene_gate.min_players // 2):
                            scene_info.is_tactical_view = False
                            filtered_total += 1
                            players, gks, refs, ball = [], [], [], None
                            H, H_inv, h_src = None, None, "filtered"
                        else:
                            tactical_total += 1
                            seen_clip_ids.add(scene_info.clip_id)
                            if h_src == "keypoints":
                                kp_frames += 1
                            else:
                                fb_frames += 1
                            team_extractor.assign_teams(frame, scene_info.clip_id, players, gks)
                    else:
                        filtered_total += 1
                        H, H_inv, h_src = None, None, "filtered"

                    if effective_render != "none":
                        ok_jpg, jpg_buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                        if ok_jpg:
                            window_jpegs.append((r_idx, jpg_buf.tobytes()))

                    window_frames.append(
                        FrameDetections(
                            frame_idx=r_idx,
                            timestamp_s=ts_s,
                            clip_id=scene_info.clip_id,
                            is_tactical_view=scene_info.is_tactical_view,
                            green_ratio=scene_info.green_ratio,
                            players=players,
                            goalkeepers=gks,
                            referees=refs,
                            ball=ball,
                            homography_source=h_src,
                            H_img_to_pitch=H,
                            H_pitch_to_img=H_inv,
                        )
                    )
                    sampled_total += 1

                    if len(window_frames) >= window_size:
                        _process_window(window_idx, window_frames, window_jpegs)
                        window_idx += 1
                        window_frames = []
                        window_jpegs = []
                        gc.collect()
                        if window_idx % 4 == 0 and torch.cuda.is_available():
                            torch.cuda.empty_cache()

                elapsed = max(0.05, time.perf_counter() - stage_t0)
                fps_now = sampled_total / elapsed
                rem_s = int(max(0.0, (planned_samples - sampled_total) / max(0.1, fps_now)))
                pct = 12 + int(76.0 * sampled_total / max(1, planned_samples))
                ctx.update_progress(
                    sampled_total,
                    planned_samples,
                    min(total_windows, window_idx + 1),
                    total_windows,
                    round(fps_now, 2),
                    rem_s,
                    min(88, pct),
                )
                if last_logged_frame == 0 or (sampled_total - last_logged_frame) >= 120 or sampled_total >= planned_samples:
                    ctx.log(
                        f"Window {min(total_windows, window_idx + 1)}/{total_windows} · "
                        f"{sampled_total}/{planned_samples} frames ({tactical_total} tactical) · "
                        f"{fps_now:.1f} FPS · ETA ~{rem_s}s"
                    )
                    last_logged_frame = sampled_total

            while (max_frames == 0 or (sampled_total + len(pending_batch)) < max_frames) and raw_idx <= end_src:
                if ctx.cancel_event.is_set():
                    ctx.log("Cancellation requested; stopping video stream cleanly...")
                    return None
                ok, frame = cap.read()
                if not ok:
                    break
                if (raw_idx - start_src) % stride != 0:
                    raw_idx += 1
                    continue
                pending_batch.append((raw_idx, frame))
                raw_idx += 1
                if len(pending_batch) >= batch_size:
                    _consume_batch(pending_batch)
                    pending_batch = []

            if pending_batch and not ctx.cancel_event.is_set():
                _consume_batch(pending_batch)

            if window_frames and not ctx.cancel_event.is_set():
                _process_window(window_idx, window_frames, window_jpegs)
                window_idx += 1
                window_frames = []
                window_jpegs = []
                gc.collect()

            if ctx.cancel_event.is_set():
                return None

            # Close streaming video writer and free CV GPU VRAM before Stage 7 SLM
            if annotator is not None and stream_opened and out_mp4 is not None:
                ctx.set_stage(6, "Finalizing H.264 Tactical Video", 90)
                annotator.close_stream()
                stream_opened = False
                if out_mp4.exists() and out_mp4.stat().st_size > 0:
                    ctx.set_video_output(out_mp4)
                    video_url = f"/api/v1/vision/jobs/{ctx.job_id}/video"
                    ctx.log(f"Streamed H.264 annotated video -> {out_mp4.name}")

            detector.release()
            detector = None
            homography.release()
            homography = None
            ctx.log(
                f"Off-pitch filter removed {off_pitch_people_filtered} sideline/staff person detections "
                f"and {off_pitch_balls_filtered} off-pitch ball candidates"
            )

            # Finalize global TeamTacticalProfiles using comparative matchup knowledge rules
            ctx.set_stage(5, "Finalizing Global Match Profiles & 15-Min Timeline", 92)
            tot_ctrl_all = max(1, ctrl_frames_tot[1] + ctrl_frames_tot[2])
            raw_profiles: Dict[int, Tuple[PossessionMetrics, PassMetrics, TeamNetworkSummary, AttackProfileMetrics, DefenseProfileMetrics]] = {}
            profiles: Dict[int, TeamTacticalProfile] = {}

            def _wmean(items: List[Tuple[float, int]], default: float = 0.0) -> float:
                tot_w = sum(w for _, w in items)
                if tot_w <= 0:
                    return default
                return round(sum(v * w for v, w in items) / float(tot_w), 2)

            for tid in (1, 2):
                ctrl_n = ctrl_frames_tot[tid]
                poss_pct = 50.0 if (ctrl_frames_tot[1] + ctrl_frames_tot[2] == 0) else round(100.0 * ctrl_n / tot_ctrl_all, 1)
                t_sum = max(1, ctrl_n)
                tc = third_frames_tot[tid]
                poss_m = PossessionMetrics(
                    possession_pct=poss_pct,
                    controlled_frames=ctrl_n,
                    defensive_third_pct=round(100.0 * tc["def"] / t_sum, 1),
                    middle_third_pct=round(100.0 * tc["mid"] / t_sum, 1),
                    attacking_third_pct=round(100.0 * tc["att"] / t_sum, 1),
                )

                ps = pass_stats_tot[tid]
                tot_p = ps["total"]
                comp_p = ps["comp"]
                pass_m = PassMetrics(
                    total_passes=tot_p,
                    completed_passes=comp_p,
                    pass_accuracy_pct=round(100.0 * comp_p / tot_p, 1) if tot_p else 0.0,
                    progressive_passes=ps["prog"],
                    final_third_entries=ps["f3"],
                    box_passes=ps["box"],
                    turnovers=ps["turn"],
                    avg_pass_length_m=round(float(np.mean(ps["lens"])), 2) if ps["lens"] else 0.0,
                )

                G = nx.DiGraph()
                for role, acc in role_xy_sum[tid].items():
                    cnt = max(1.0, acc[2])
                    G.add_node(role, x_m=round(acc[0] / cnt, 2), y_m=round(acc[1] / cnt, 2))
                for (u, v), rec in edge_agg_tot[tid].items():
                    c_u = G.nodes[u]["x_m"] if u in G else 52.5
                    y_u = G.nodes[u]["y_m"] if u in G else 34.0
                    c_v = G.nodes[v]["x_m"] if v in G else 52.5
                    y_v = G.nodes[v]["y_m"] if v in G else 34.0
                    if u not in G:
                        G.add_node(u, x_m=c_u, y_m=y_u)
                    if v not in G:
                        G.add_node(v, x_m=c_v, y_m=y_v)
                    cnt_e = max(1, int(rec["count"]))
                    G.add_edge(u, v, weight=cnt_e, progressive_count=int(rec["prog"]), avg_distance_m=round(float(rec["dist_sum"]) / cnt_e, 2))

                undir = G.to_undirected()
                if len(G.nodes) >= 2:
                    deg_c = nx.degree_centrality(undir)
                    bet_c = nx.betweenness_centrality(undir, weight="weight") if len(G.edges) > 0 else {n: 0.0 for n in G.nodes}
                    density = float(nx.density(undir))
                    clustering = float(nx.average_clustering(undir)) if len(undir.edges) > 0 else 0.0
                    max_deg = max(deg_c.values()) if deg_c else 0.0
                    n_nodes = len(undir.nodes)
                    centralization = sum(max_deg - v for v in deg_c.values()) / max(1e-6, (n_nodes - 1)) if n_nodes > 2 else 0.0
                else:
                    deg_c, bet_c, density, clustering, centralization = {}, {}, 0.0, 0.0, 0.0

                nodes_out = [
                    TeamNetworkNode(
                        id=role,
                        role=role,
                        x_m=float(data.get("x_m", 52.5)),
                        y_m=float(data.get("y_m", 34.0)),
                        touches=max(role_touches_tot[tid].get(role, 0), 1 if role in role_xy_sum[tid] else 0),
                        passes_made=passes_made_tot[tid].get(role, 0),
                        passes_received=passes_recv_tot[tid].get(role, 0),
                        degree_centrality=round(float(deg_c.get(role, 0.0)), 3),
                        betweenness_centrality=round(float(bet_c.get(role, 0.0)), 3),
                    )
                    for role, data in G.nodes(data=True)
                ]
                edges_out = [
                    TeamNetworkEdge(
                        source=u,
                        target=v,
                        pass_count=int(d["weight"]),
                        progressive_count=int(d["progressive_count"]),
                        avg_distance_m=float(d["avg_distance_m"]),
                    )
                    for u, v, d in sorted(G.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
                ]
                primary_hub = (
                    max(nodes_out, key=lambda n: (n.passes_made + n.passes_received, n.degree_centrality, n.touches)).role
                    if nodes_out
                    else "N/A"
                )
                net_sum = TeamNetworkSummary(
                    team_name=team_names[tid],
                    nodes=nodes_out,
                    edges=edges_out,
                    network_density=round(density, 3),
                    centralization_index=round(float(np.clip(centralization, 0.0, 1.0)), 3),
                    clustering_coefficient=round(clustering, 3),
                    primary_hub_role=primary_hub,
                    open_passing_lanes_avg=round(_wmean(open_lanes_weighted[tid], 0.0), 2),
                )

                sw = shape_weighted[tid]
                atk_arr = np.asarray(sw["atk_xs_sample"] or sw["def_xs_sample"], dtype=np.float32)
                def_arr = np.asarray(sw["def_xs_sample"] or sw["atk_xs_sample"], dtype=np.float32)
                atk_form = AttackDefenseShapeAnalyzer._estimate_formation_and_lines(atk_arr)[0] if len(atk_arr) >= 4 else "N/A"
                def_form = AttackDefenseShapeAnalyzer._estimate_formation_and_lines(def_arr)[0] if len(def_arr) >= 4 else "N/A"

                def_h = _wmean(sw["def_dh"], _wmean(sw["atk_dh"], 32.0))
                block_type = "High Press" if def_h >= shape_analyzer.high_press_line_m else ("Mid-Block" if def_h >= shape_analyzer.low_block_line_m else "Low-Block")

                directness = round(min(1.0, ps["prog_m"] / ps["tot_m"]), 2) if ps["tot_m"] > 0 else 0.0
                atk_prof = AttackProfileMetrics(
                    frames_observed=sw["atk_frames"],
                    formation=atk_form,
                    width_m=_wmean(sw["atk_w"], _wmean(sw["def_w"], 0.0)),
                    depth_m=_wmean(sw["atk_d"], _wmean(sw["def_d"], 0.0)),
                    hull_area_m2=_wmean(sw["atk_hull"], _wmean(sw["def_hull"], 0.0)),
                    defensive_line_height_m=_wmean(sw["atk_dh"], def_h),
                    team_centroid_x_m=_wmean(sw["atk_cx"], 52.5),
                    team_centroid_y_m=_wmean(sw["atk_cy"], 34.0),
                    def_mid_gap_m=_wmean(sw["atk_dm"], _wmean(sw["def_dm"], 0.0)),
                    mid_att_gap_m=_wmean(sw["atk_ma"], _wmean(sw["def_ma"], 0.0)),
                    exposed_channels_count=0,
                    left_channel_pct=_wmean(sw["left_ch"], 33.3),
                    center_halfspace_pct=_wmean(sw["mid_ch"], 33.4),
                    right_channel_pct=_wmean(sw["right_ch"], 33.3),
                    directness_index=directness,
                    counter_attack_speed_mps=_wmean(sw["counter_spd"], 0.0),
                )
                def_prof = DefenseProfileMetrics(
                    frames_observed=sw["def_frames"],
                    formation=def_form,
                    width_m=_wmean(sw["def_w"], _wmean(sw["atk_w"], 0.0)),
                    depth_m=_wmean(sw["def_d"], _wmean(sw["atk_d"], 0.0)),
                    hull_area_m2=_wmean(sw["def_hull"], _wmean(sw["atk_hull"], 0.0)),
                    defensive_line_height_m=def_h,
                    team_centroid_x_m=_wmean(sw["def_cx"], 52.5),
                    team_centroid_y_m=_wmean(sw["def_cy"], 34.0),
                    def_mid_gap_m=_wmean(sw["def_dm"], _wmean(sw["atk_dm"], 0.0)),
                    mid_att_gap_m=_wmean(sw["def_ma"], _wmean(sw["atk_ma"], 0.0)),
                    exposed_channels_count=sw["exposed"],
                    block_type=block_type,
                    pressing_intensity=_wmean(sw["press"], 0.0),
                    recovery_contraction_m2_per_s=_wmean(sw["contraction"], 0.0),
                )
                raw_profiles[tid] = (poss_m, pass_m, net_sum, atk_prof, def_prof)

            periods = build_period_summaries(buckets)
            eval_out = TacticalStrengthsWeaknessesEngine.evaluate_matchup(
                (team_names[1], *raw_profiles[1]),
                (team_names[2], *raw_profiles[2]),
                periods=periods,
            )

            for tid in (1, 2):
                poss_m, pass_m, net_sum, atk_prof, def_prof = raw_profiles[tid]
                kpis, strengths, weaknesses = eval_out[tid]
                profiles[tid] = TeamTacticalProfile(
                    team_id=tid,
                    team_name=team_names[tid],
                    kit_rgb=team_extractor.team_rgb_colors.get(tid, [0, 255, 102]),
                    possession=poss_m,
                    passes=pass_m,
                    network=net_sum,
                    attack_shape=atk_prof,
                    defense_shape=def_prof,
                    kpi_scores=kpis,
                    strengths=strengths,
                    weaknesses=weaknesses,
                )

            match_dur_s = round(max(0.0, max_ts_seen - (min_ts_seen or 0.0)), 2)

            slm_report = ""
            slm_provider = "disabled"
            if req.run_slm:
                ctx.set_stage(7, "Feeding Match Summary to Tactical SLM", 95)
                kg_ctx = self._lookup_kg_context(rag_system, req.team_a_name, req.team_b_name)
                slm_report, slm_provider = generate_slm_tactical_summary(
                    profiles[1],
                    profiles[2],
                    tactical_total,
                    rag_system=rag_system,
                    periods=periods,
                    kg_club_context=kg_ctx,
                )
                ctx.log(f"SLM tactical report generated via provider={slm_provider}")

            scene_summary = SceneSummaryMetrics(
                total_video_frames=src_total,
                sampled_frames=sampled_total,
                tactical_frames=tactical_total,
                non_tactical_filtered_frames=filtered_total,
                tactical_clips_count=len(seen_clip_ids),
                effective_fps=round(eff_fps, 2),
                homography_keypoint_frames=kp_frames,
                homography_fallback_frames=fb_frames,
                detector_used=detector_used_key,
                windows_processed=max(1, window_idx),
                halftime_side_swap_detected=halftime_swap_detected,
                match_duration_analyzed_s=match_dur_s,
                render_mode_used=effective_render,
            )

            return TacticalMatchAnalysisResult(
                job_id=ctx.job_id,
                video_id=req.video_id,
                created_at=datetime.now().isoformat(),
                scene_summary=scene_summary,
                team_a=profiles[1],
                team_b=profiles[2],
                periods=periods,
                slm_tactical_report=slm_report,
                slm_provider_used=slm_provider,
                annotated_video_url=video_url,
                warnings=warnings,
            )

        finally:
            if cap is not None:
                cap.release()
            if annotator is not None and stream_opened:
                annotator.close_stream()
            if detector is not None:
                detector.release()
            if homography is not None:
                homography.release()
