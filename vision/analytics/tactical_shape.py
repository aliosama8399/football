"""
Attack & Defence Tactical Shape Analyzer.

Splits match frames into Attacking (in possession) vs Defending (out of possession)
phases per team and computes:
  - Dynamic Formation (K-Means 1D band clustering)
  - Convex Hull Area (m^2), Team Width (m), Team Depth (m)
  - Defensive Line Height (m from own goal) & Inter-Line Distances (DEF-MID, MID-ATT)
  - Attacking Channel Preference (Left / Center & Half-Spaces / Right), Directness, Counter Speed
  - Defensive Block Classification (High Press / Mid-Block / Low-Block), Pressing Intensity,
    Exposed Defensive Channels (> 16m), and Transition Contraction Rate.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from vision.analytics.possession_passes import FramePossessionState, PassEvent
from vision.analytics.team_network import FrameNetworkOverlay
from vision.pipeline.detector_tracker import FrameDetections
from vision.schemas import AttackProfileMetrics, DefenseProfileMetrics

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


class AttackDefenseShapeAnalyzer:
    """Quantifies attacking and defensive geometric shapes for Team A and Team B."""

    def __init__(self, pressing_radius_m: float = 5.0, high_press_line_m: float = 44.0, low_block_line_m: float = 28.0) -> None:
        self.pressing_radius_m = float(pressing_radius_m)
        self.high_press_line_m = float(high_press_line_m)
        self.low_block_line_m = float(low_block_line_m)

    @staticmethod
    def _infer_attack_dirs(frames: List[FrameDetections]) -> Dict[int, int]:
        t1_xs = [
            o.pitch_xy[0]
            for f in frames[:60]
            if f.is_tactical_view
            for o in f.players
            if o.team_id == 1 and o.pitch_xy is not None
        ]
        t2_xs = [
            o.pitch_xy[0]
            for f in frames[:60]
            if f.is_tactical_view
            for o in f.players
            if o.team_id == 2 and o.pitch_xy is not None
        ]
        m1 = float(np.mean(t1_xs)) if t1_xs else 35.0
        m2 = float(np.mean(t2_xs)) if t2_xs else 70.0
        d1 = 1 if m1 <= m2 else -1
        return {1: d1, 2: -d1}

    @staticmethod
    def _hull_area(pts: np.ndarray) -> float:
        if len(pts) < 3:
            return 0.0
        if np.ptp(pts[:, 0]) < 0.5 or np.ptp(pts[:, 1]) < 0.5:
            return 0.0
        try:
            hull = ConvexHull(pts)
            return float(hull.volume)  # in 2D scipy ConvexHull, .volume is polygon area!
        except Exception:
            return 0.0

    @staticmethod
    def _estimate_formation_and_lines(norm_xs: np.ndarray) -> Tuple[str, float, float, float]:
        """
        Cluster normalized outfield x-coordinates into 3 tactical bands (DEF, MID, ATT)
        and return (formation_str, def_line_m, def_mid_gap_m, mid_att_gap_m).
        """
        if len(norm_xs) < 4:
            def_h = float(np.min(norm_xs)) if len(norm_xs) else 30.0
            return "N/A", def_h, 0.0, 0.0

        k = 3 if len(norm_xs) >= 6 else 2
        data = np.ascontiguousarray(norm_xs.reshape(-1, 1), dtype=np.float32)
        cv2.setRNGSeed(42)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
        _, km_labels, km_centers = cv2.kmeans(
            data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )
        km_labels = km_labels.flatten()
        centers = km_centers.flatten()
        order = np.argsort(centers)
        counts = [int(np.sum(km_labels == idx)) for idx in order]
        sorted_centers = [float(centers[idx]) for idx in order]

        # Normalize formation counts to sum to 10 outfielders whether single frame (<10) or pooled (>10)
        total_vis = sum(counts)
        if total_vis != 10 and total_vis > 0:
            scaled = [max(1, round(c * 10.0 / total_vis)) for c in counts]
            while sum(scaled) > 10:
                idx_max = int(np.argmax(scaled))
                if scaled[idx_max] > 1:
                    scaled[idx_max] -= 1
                else:
                    break
            while sum(scaled) < 10:
                idx_max = int(np.argmax(counts))
                scaled[idx_max] += 1
            counts_fmt = scaled
        else:
            counts_fmt = counts

        formation = "-".join(str(c) for c in counts_fmt)
        def_line = sorted_centers[0]
        if k == 3:
            def_mid_gap = max(0.0, sorted_centers[1] - sorted_centers[0])
            mid_att_gap = max(0.0, sorted_centers[2] - sorted_centers[1])
        else:
            def_mid_gap = max(0.0, sorted_centers[1] - sorted_centers[0])
            mid_att_gap = 0.0
        return formation, def_line, def_mid_gap, mid_att_gap

    def analyze(
        self,
        frames: List[FrameDetections],
        frame_states: Dict[int, FramePossessionState],
        pass_events: List[PassEvent],
        overlays: Dict[int, FrameNetworkOverlay],
        fps: float = 12.5,
        attack_dirs: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, AttackProfileMetrics], Dict[int, DefenseProfileMetrics]]:
        """Compute AttackProfileMetrics and DefenseProfileMetrics for Team 1 and Team 2."""
        attack_dirs = attack_dirs or self._infer_attack_dirs(frames)
        atk_out: Dict[int, AttackProfileMetrics] = {}
        def_out: Dict[int, DefenseProfileMetrics] = {}

        for tid in (1, 2):
            atk_d = attack_dirs[tid]
            opp_tid = 2 if tid == 1 else 1

            phase_samples: Dict[str, Dict[str, List[float]]] = {
                "atk": {"w": [], "d": [], "hull": [], "def_h": [], "cx": [], "cy": [], "dm": [], "ma": [], "xs_all": []},
                "def": {"w": [], "d": [], "hull": [], "def_h": [], "cx": [], "cy": [], "dm": [], "ma": [], "xs_all": [], "press": []},
            }
            exposed_total = 0
            hull_series_def: List[Tuple[int, float]] = []

            for f in frames:
                if not f.is_tactical_view:
                    continue
                st = frame_states.get(f.frame_idx)
                poss_team = st.possessing_team if st else 0
                phase = "atk" if poss_team == tid else ("def" if poss_team == opp_tid else "atk")

                players = [p for p in f.players if p.team_id == tid and p.pitch_xy is not None]
                if len(players) < 3:
                    continue

                norm_pts = np.array(
                    [
                        [
                            p.pitch_xy[0] if atk_d == 1 else (PITCH_LENGTH_M - p.pitch_xy[0]),
                            p.pitch_xy[1] if atk_d == 1 else (PITCH_WIDTH_M - p.pitch_xy[1]),
                        ]
                        for p in players
                    ],
                    dtype=np.float32,
                )

                width_m = float(np.ptp(norm_pts[:, 1]))
                depth_m = float(np.ptp(norm_pts[:, 0]))
                hull_m2 = self._hull_area(norm_pts)
                _, def_h, dm_gap, ma_gap = self._estimate_formation_and_lines(norm_pts[:, 0])

                bucket = phase_samples[phase]
                bucket["w"].append(width_m)
                bucket["d"].append(depth_m)
                bucket["hull"].append(hull_m2)
                bucket["def_h"].append(def_h)
                bucket["cx"].append(float(np.mean(norm_pts[:, 0])))
                bucket["cy"].append(float(np.mean(norm_pts[:, 1])))
                bucket["dm"].append(dm_gap)
                bucket["ma"].append(ma_gap)
                bucket["xs_all"].extend(norm_pts[:, 0].tolist())

                if phase == "def":
                    hull_series_def.append((f.frame_idx, hull_m2))
                    ov = overlays.get(f.frame_idx)
                    if ov is not None:
                        exposed_total += len(ov.exposed_gaps)
                    if st and st.ball_xy is not None:
                        bx, by = st.ball_xy
                        pressers = sum(
                            1 for p in players if math.hypot(p.pitch_xy[0] - bx, p.pitch_xy[1] - by) <= self.pressing_radius_m
                        )
                        bucket["press"].append(float(pressers))

            # Fallback to overall observations if one phase had 0 frames in a short clip
            def _mean_or(lst: List[float], fallback: List[float], default: float = 0.0) -> float:
                src = lst if lst else fallback
                return round(float(np.mean(src)), 2) if src else default

            all_w = phase_samples["atk"]["w"] + phase_samples["def"]["w"]
            all_d = phase_samples["atk"]["d"] + phase_samples["def"]["d"]
            all_hull = phase_samples["atk"]["hull"] + phase_samples["def"]["hull"]
            all_def_h = phase_samples["atk"]["def_h"] + phase_samples["def"]["def_h"]
            all_cx = phase_samples["atk"]["cx"] + phase_samples["def"]["cx"]
            all_cy = phase_samples["atk"]["cy"] + phase_samples["def"]["cy"]
            all_dm = phase_samples["atk"]["dm"] + phase_samples["def"]["dm"]
            all_ma = phase_samples["atk"]["ma"] + phase_samples["def"]["ma"]

            atk_xs = np.asarray(phase_samples["atk"]["xs_all"] or phase_samples["def"]["xs_all"], dtype=np.float32)
            def_xs = np.asarray(phase_samples["def"]["xs_all"] or phase_samples["atk"]["xs_all"], dtype=np.float32)
            atk_form, _, _, _ = self._estimate_formation_and_lines(atk_xs)
            def_form, _, _, _ = self._estimate_formation_and_lines(def_xs)

            # Channel distribution from completed passes & attacking ball locations
            team_comp = [e for e in pass_events if e.team_id == tid and e.completed]
            ch_pts_y: List[float] = []
            prog_meters = 0.0
            total_pass_meters = 0.0
            for e in team_comp:
                ny = e.to_xy[1] if atk_d == 1 else (PITCH_WIDTH_M - e.to_xy[1])
                ch_pts_y.append(ny)
                gain = max(0.0, (e.to_xy[0] - e.from_xy[0]) * atk_d)
                prog_meters += gain
                total_pass_meters += max(1e-3, e.distance_m)

            if not ch_pts_y:
                # Use attacking player positions if clip had few passes
                for f in frames:
                    st = frame_states.get(f.frame_idx)
                    if f.is_tactical_view and st and st.possessing_team == tid and st.ball_xy is not None:
                        ny = st.ball_xy[1] if atk_d == 1 else (PITCH_WIDTH_M - st.ball_xy[1])
                        ch_pts_y.append(ny)

            if ch_pts_y:
                left_c = sum(1 for y in ch_pts_y if y < 20.0)
                mid_c = sum(1 for y in ch_pts_y if 20.0 <= y <= 48.0)
                right_c = sum(1 for y in ch_pts_y if y > 48.0)
                n_ch = max(1, len(ch_pts_y))
                left_pct = round(100.0 * left_c / n_ch, 1)
                mid_pct = round(100.0 * mid_c / n_ch, 1)
                right_pct = round(100.0 * right_c / n_ch, 1)
            else:
                left_pct, mid_pct, right_pct = 33.3, 33.4, 33.3

            directness = round(min(1.0, prog_meters / total_pass_meters), 2) if total_pass_meters > 0 else 0.0

            # Counter-attack ball velocity (m/s) across attacking frames
            ball_speeds: List[float] = []
            prev_b = None
            for f in frames:
                st = frame_states.get(f.frame_idx)
                if f.is_tactical_view and st and st.possessing_team == tid and st.ball_xy is not None:
                    if prev_b is not None and f.clip_id == prev_b[0] and f.timestamp_s > prev_b[1]:
                        dt = f.timestamp_s - prev_b[1]
                        spd = math.hypot(st.ball_xy[0] - prev_b[2][0], st.ball_xy[1] - prev_b[2][1]) / dt
                        if spd <= 35.0:
                            ball_speeds.append(spd)
                    prev_b = (f.clip_id, f.timestamp_s, st.ball_xy)
                else:
                    prev_b = None

            def_height = _mean_or(phase_samples["def"]["def_h"], all_def_h, 32.0)
            if def_height >= self.high_press_line_m:
                block_type = "High Press"
            elif def_height >= self.low_block_line_m:
                block_type = "Mid-Block"
            else:
                block_type = "Low-Block"

            # Defensive hull contraction rate (m^2/s)
            contraction = 0.0
            if len(hull_series_def) >= 2:
                deltas = [
                    (hull_series_def[i - 1][1] - hull_series_def[i][1]) * fps
                    for i in range(1, len(hull_series_def))
                    if hull_series_def[i][1] < hull_series_def[i - 1][1]
                ]
                if deltas:
                    contraction = round(float(np.mean(deltas)), 1)

            atk_out[tid] = AttackProfileMetrics(
                frames_observed=len(phase_samples["atk"]["w"]),
                formation=atk_form,
                width_m=_mean_or(phase_samples["atk"]["w"], all_w, 0.0),
                depth_m=_mean_or(phase_samples["atk"]["d"], all_d, 0.0),
                hull_area_m2=_mean_or(phase_samples["atk"]["hull"], all_hull, 0.0),
                defensive_line_height_m=_mean_or(phase_samples["atk"]["def_h"], all_def_h, 0.0),
                team_centroid_x_m=_mean_or(phase_samples["atk"]["cx"], all_cx, 52.5),
                team_centroid_y_m=_mean_or(phase_samples["atk"]["cy"], all_cy, 34.0),
                def_mid_gap_m=_mean_or(phase_samples["atk"]["dm"], all_dm, 0.0),
                mid_att_gap_m=_mean_or(phase_samples["atk"]["ma"], all_ma, 0.0),
                exposed_channels_count=0,
                left_channel_pct=left_pct,
                center_halfspace_pct=mid_pct,
                right_channel_pct=right_pct,
                directness_index=directness,
                counter_attack_speed_mps=round(float(np.mean(ball_speeds)) if ball_speeds else 0.0, 2),
            )

            def_out[tid] = DefenseProfileMetrics(
                frames_observed=len(phase_samples["def"]["w"]),
                formation=def_form,
                width_m=_mean_or(phase_samples["def"]["w"], all_w, 0.0),
                depth_m=_mean_or(phase_samples["def"]["d"], all_d, 0.0),
                hull_area_m2=_mean_or(phase_samples["def"]["hull"], all_hull, 0.0),
                defensive_line_height_m=def_height,
                team_centroid_x_m=_mean_or(phase_samples["def"]["cx"], all_cx, 52.5),
                team_centroid_y_m=_mean_or(phase_samples["def"]["cy"], all_cy, 34.0),
                def_mid_gap_m=_mean_or(phase_samples["def"]["dm"], all_dm, 0.0),
                mid_att_gap_m=_mean_or(phase_samples["def"]["ma"], all_ma, 0.0),
                exposed_channels_count=exposed_total,
                block_type=block_type,
                pressing_intensity=round(float(np.mean(phase_samples["def"]["press"])) if phase_samples["def"]["press"] else 0.0, 2),
                recovery_contraction_m2_per_s=contraction,
            )

        return atk_out, def_out
