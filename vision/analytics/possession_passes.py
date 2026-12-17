"""
Possession & Pass Event Engine in Metric Pitch Coordinates [105m x 68m].

Calculates:
  - Per-frame ball carrier & active team possession (with debounce + flight retention)
  - Zonal possession breakdown (Defensive / Middle / Attacking thirds)
  - Completed passes, pass accuracy %, progressive passes, final-third entries,
    box passes, turnovers, and average pass distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from vision.pipeline.detector_tracker import FrameDetections, TrackedObject
from vision.schemas import PassMetrics, PossessionMetrics

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


@dataclass
class PassEvent:
    clip_id: int
    frame_start: int
    frame_end: int
    team_id: int
    from_track_id: int
    to_track_id: int
    from_role: str
    to_role: str
    from_xy: Tuple[float, float]
    to_xy: Tuple[float, float]
    distance_m: float
    progressive: bool
    completed: bool
    to_final_third: bool
    to_box: bool


@dataclass
class FramePossessionState:
    frame_idx: int
    possessing_team: int  # 0=contested/none, 1=Team A, 2=Team B
    carrier_track_id: Optional[int]
    carrier_role: Optional[str]
    ball_xy: Optional[Tuple[float, float]]


class PossessionAndPassTracker:
    """Computes metric ball possession and pass events across tactical frames."""

    def __init__(
        self,
        possession_radius_m: float = 2.8,
        confirm_frames: int = 2,
        min_pass_dist_m: float = 3.0,
        progressive_gain_m: float = 10.0,
    ) -> None:
        self.possession_radius_m = float(possession_radius_m)
        self.confirm_frames = max(1, int(confirm_frames))
        self.min_pass_dist_m = float(min_pass_dist_m)
        self.progressive_gain_m = float(progressive_gain_m)

    @staticmethod
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _attack_dir(self, frames: List[FrameDetections], team_id: int) -> int:
        """Return +1 if team attacks left->right (toward x=105), -1 if right->left (toward x=0)."""
        xs: List[float] = []
        for f in frames[: min(60, len(frames))]:
            if not f.is_tactical_view:
                continue
            for obj in f.players + f.goalkeepers:
                if obj.team_id == team_id and obj.pitch_xy is not None:
                    xs.append(obj.pitch_xy[0])
        if not xs:
            return 1 if team_id == 1 else -1
        mean_x = float(np.mean(xs))
        return 1 if mean_x <= (PITCH_LENGTH_M * 0.5) else -1

    def analyze(
        self,
        frames: List[FrameDetections],
        attack_dirs: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, PossessionMetrics], Dict[int, PassMetrics], List[PassEvent], Dict[int, FramePossessionState]]:
        """Process tactical frames and return possession, pass stats, events, and per-frame states."""
        if attack_dirs is not None and 1 in attack_dirs and 2 in attack_dirs:
            attack_dirs = {1: int(attack_dirs[1]), 2: int(attack_dirs[2])}
        else:
            dir_a = self._attack_dir(frames, 1)
            dir_b = -dir_a
            attack_dirs = {1: dir_a, 2: dir_b}

        frame_states: Dict[int, FramePossessionState] = {}
        pass_events: List[PassEvent] = []

        # Per-clip state so highlight cuts never fabricate cross-cut passes
        last_clip: Optional[int] = None
        last_confirmed_team: int = 0
        last_confirmed_carrier: Optional[Tuple[int, str, Tuple[float, float], int]] = None
        pending_candidate: Optional[Tuple[int, int]] = None  # (team_id, track_id)
        pending_streak: int = 0

        third_counts: Dict[int, Dict[str, int]] = {
            1: {"def": 0, "mid": 0, "att": 0},
            2: {"def": 0, "mid": 0, "att": 0},
        }
        team_frames = {1: 0, 2: 0}

        for f in frames:
            if not f.is_tactical_view:
                continue

            if last_clip != f.clip_id:
                last_clip = f.clip_id
                last_confirmed_team = 0
                last_confirmed_carrier = None
                pending_candidate = None
                pending_streak = 0

            ball_xy = f.ball.pitch_xy if f.ball is not None else None
            candidates = [o for o in (f.players + f.goalkeepers) if o.team_id in (1, 2) and o.pitch_xy is not None]

            closest_obj: Optional[TrackedObject] = None
            closest_dist = 1e9
            if ball_xy is not None and candidates:
                for obj in candidates:
                    d = self._dist(ball_xy, obj.pitch_xy)
                    if d < closest_dist:
                        closest_dist = d
                        closest_obj = obj

            if closest_obj is not None and closest_dist <= self.possession_radius_m:
                cand_key = (closest_obj.team_id, closest_obj.track_id)
                if pending_candidate == cand_key:
                    pending_streak += 1
                else:
                    pending_candidate = cand_key
                    pending_streak = 1

                if pending_streak >= self.confirm_frames:
                    # Confirmed ball control
                    cur_team = closest_obj.team_id
                    cur_role = closest_obj.canonical_role or ("GK" if closest_obj.role == "goalkeeper" else "MID")
                    cur_xy = closest_obj.pitch_xy

                    if last_confirmed_carrier is not None:
                        prev_tid, prev_role, prev_xy, prev_frame = last_confirmed_carrier
                        prev_team = last_confirmed_team
                        if (prev_team != cur_team) or (prev_tid != closest_obj.track_id):
                            dist_m = self._dist(prev_xy, cur_xy)
                            if dist_m >= self.min_pass_dist_m:
                                atk_d = attack_dirs[prev_team]
                                gain_m = (cur_xy[0] - prev_xy[0]) * atk_d
                                progressive = gain_m >= self.progressive_gain_m
                                completed = prev_team == cur_team
                                opp_goal_x = PITCH_LENGTH_M if atk_d == 1 else 0.0
                                in_final_3rd = (
                                    cur_xy[0] >= 70.0 if atk_d == 1 else cur_xy[0] <= 35.0
                                )
                                in_box = (
                                    abs(cur_xy[0] - opp_goal_x) <= 16.5
                                    and 13.85 <= cur_xy[1] <= 54.15
                                )
                                pass_events.append(
                                    PassEvent(
                                        clip_id=f.clip_id,
                                        frame_start=prev_frame,
                                        frame_end=f.frame_idx,
                                        team_id=prev_team,
                                        from_track_id=prev_tid,
                                        to_track_id=closest_obj.track_id,
                                        from_role=prev_role,
                                        to_role=cur_role,
                                        from_xy=prev_xy,
                                        to_xy=cur_xy,
                                        distance_m=round(dist_m, 2),
                                        progressive=progressive and completed,
                                        completed=completed,
                                        to_final_third=in_final_3rd and completed,
                                        to_box=in_box and completed,
                                    )
                                )

                    last_confirmed_team = cur_team
                    last_confirmed_carrier = (closest_obj.track_id, cur_role, cur_xy, f.frame_idx)
                    active_carrier_id = closest_obj.track_id
                    active_carrier_role = cur_role
                else:
                    active_carrier_id = last_confirmed_carrier[0] if last_confirmed_carrier else None
                    active_carrier_role = last_confirmed_carrier[1] if last_confirmed_carrier else None
            else:
                # Ball in flight — retain last confirmed team possession within the clip
                active_carrier_id = None
                active_carrier_role = None

            poss_team = last_confirmed_team
            if poss_team in (1, 2):
                team_frames[poss_team] += 1
                ref_x = ball_xy[0] if ball_xy is not None else (
                    last_confirmed_carrier[2][0] if last_confirmed_carrier else PITCH_LENGTH_M * 0.5
                )
                atk_d = attack_dirs[poss_team]
                norm_x = ref_x if atk_d == 1 else (PITCH_LENGTH_M - ref_x)
                if norm_x < 35.0:
                    third_counts[poss_team]["def"] += 1
                elif norm_x < 70.0:
                    third_counts[poss_team]["mid"] += 1
                else:
                    third_counts[poss_team]["att"] += 1

            frame_states[f.frame_idx] = FramePossessionState(
                frame_idx=f.frame_idx,
                possessing_team=poss_team,
                carrier_track_id=active_carrier_id,
                carrier_role=active_carrier_role,
                ball_xy=ball_xy,
            )

        total_controlled = max(1, team_frames[1] + team_frames[2])
        poss_out: Dict[int, PossessionMetrics] = {}
        pass_out: Dict[int, PassMetrics] = {}

        for tid in (1, 2):
            ctrl = team_frames[tid]
            pct = 50.0 if (team_frames[1] + team_frames[2] == 0) else round(100.0 * ctrl / total_controlled, 1)
            tc = third_counts[tid]
            t_sum = max(1, ctrl)
            poss_out[tid] = PossessionMetrics(
                possession_pct=pct,
                controlled_frames=ctrl,
                defensive_third_pct=round(100.0 * tc["def"] / t_sum, 1),
                middle_third_pct=round(100.0 * tc["mid"] / t_sum, 1),
                attacking_third_pct=round(100.0 * tc["att"] / t_sum, 1),
            )

            t_events = [e for e in pass_events if e.team_id == tid]
            comp = [e for e in t_events if e.completed]
            turns = [e for e in t_events if not e.completed]
            total_p = len(t_events)
            comp_p = len(comp)
            pass_out[tid] = PassMetrics(
                total_passes=total_p,
                completed_passes=comp_p,
                pass_accuracy_pct=round(100.0 * comp_p / total_p, 1) if total_p else 0.0,
                progressive_passes=sum(1 for e in comp if e.progressive),
                final_third_entries=sum(1 for e in comp if e.to_final_third),
                box_passes=sum(1 for e in comp if e.to_box),
                turnovers=len(turns),
                avg_pass_length_m=round(float(np.mean([e.distance_m for e in comp])), 2) if comp else 0.0,
            )

        return poss_out, pass_out, pass_events, frame_states
