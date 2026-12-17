"""
Team Network & Live Pitch Graph Engine (NetworkX + Delaunay/MST + Hungarian Role Alignment).

Produces:
  1. Per-frame live network edges for video overlay:
     - Attacking team: temporally smoothed Delaunay + MST tactical formation network
     - Active carrier lanes: unblocked passing options from confirmed/recent ball carrier
     - Defending team: compact block tactical mesh + red exposed gap alerts (> 16m)
  2. Match-summary 10-role aggregated Team Network (`networkx.DiGraph`) aligned via
     `scipy.optimize.linear_sum_assignment` so passing networks aggregate cleanly
     across highlight scene cuts.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay

from vision.analytics.possession_passes import FramePossessionState, PassEvent
from vision.pipeline.detector_tracker import FrameDetections, TrackedObject
from vision.schemas import TeamNetworkEdge, TeamNetworkNode, TeamNetworkSummary

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

# 10 outfield canonical role anchors (normalized attacking left->right)
CANONICAL_ROLE_SLOTS: List[Tuple[str, float, float]] = [
    ("LB", 24.0, 11.0),
    ("LCB", 20.0, 25.0),
    ("RCB", 20.0, 43.0),
    ("RB", 24.0, 57.0),
    ("CDM", 40.0, 34.0),
    ("LCM", 52.0, 20.0),
    ("RCM", 52.0, 48.0),
    ("LW", 74.0, 12.0),
    ("ST", 80.0, 34.0),
    ("RW", 74.0, 56.0),
]


@dataclass
class FrameNetworkOverlay:
    attacking_lanes: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)
    carrier_lanes: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)
    defensive_links: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)
    exposed_gaps: List[Tuple[Tuple[float, float], Tuple[float, float], float]] = field(default_factory=list)


def _point_to_segment_dist(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-6:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


class TeamNetworkAnalyzer:
    """Assigns canonical roles and builds NetworkX passing & structural graphs."""

    def __init__(self, passing_lane_block_m: float = 1.6, exposed_gap_m: float = 16.0) -> None:
        self.passing_lane_block_m = float(passing_lane_block_m)
        self.exposed_gap_m = float(exposed_gap_m)

    @staticmethod
    def infer_window_attack_dirs(
        frames: List[FrameDetections],
        prev_dirs: Optional[Dict[int, int]] = None,
    ) -> Dict[int, int]:
        """
        Infer attacking direction (+1 left->right, -1 right->left) for a window
        using outfield + GK weighted x-anchors so 2nd-half side-swaps are detected.
        """
        t1_xs: List[float] = []
        t2_xs: List[float] = []
        for f in frames:
            if not f.is_tactical_view:
                continue
            for o in f.players:
                if o.pitch_xy is not None:
                    if o.team_id == 1:
                        t1_xs.append(o.pitch_xy[0])
                    elif o.team_id == 2:
                        t2_xs.append(o.pitch_xy[0])
            for gk in f.goalkeepers:
                if gk.pitch_xy is not None:
                    if gk.team_id == 1:
                        t1_xs.extend([gk.pitch_xy[0]] * 3)
                    elif gk.team_id == 2:
                        t2_xs.extend([gk.pitch_xy[0]] * 3)

        if (len(t1_xs) < 15 or len(t2_xs) < 15) and prev_dirs is not None:
            return dict(prev_dirs)

        m1 = float(np.mean(t1_xs)) if t1_xs else 35.0
        m2 = float(np.mean(t2_xs)) if t2_xs else 70.0
        if prev_dirs is not None and abs(m1 - m2) < 2.5:
            return dict(prev_dirs)
        d1 = 1 if m1 <= m2 else -1
        return {1: d1, 2: -d1}

    @staticmethod
    def _infer_attack_dirs(frames: List[FrameDetections]) -> Dict[int, int]:
        return TeamNetworkAnalyzer.infer_window_attack_dirs(frames[:60])

    @staticmethod
    def _track_persistence_scores(frames: List[FrameDetections]) -> Dict[Tuple[int, int], float]:
        """Score each (clip_id, track_id) by clip longevity and detection confidence."""
        counts: Dict[Tuple[int, int], float] = defaultdict(float)
        for f in frames:
            if not f.is_tactical_view:
                continue
            for obj in f.players:
                if obj.track_id >= 0:
                    counts[(f.clip_id, obj.track_id)] += (0.45 if obj.interpolated else 1.0) + 0.1 * float(obj.conf)
        return counts

    @staticmethod
    def _smooth_pitch_positions(frames: List[FrameDetections], alpha: float = 0.45) -> None:
        """Apply causal EMA smoothing to tracked metric pitch coordinates within each clip."""
        ema_pos: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for f in frames:
            if not f.is_tactical_view:
                continue
            for obj in f.players + f.goalkeepers:
                if obj.pitch_xy is None or obj.track_id < 0:
                    continue
                key = (f.clip_id, obj.track_id)
                px, py = float(obj.pitch_xy[0]), float(obj.pitch_xy[1])
                prev = ema_pos.get(key)
                if prev is not None:
                    sx = alpha * px + (1.0 - alpha) * prev[0]
                    sy = alpha * py + (1.0 - alpha) * prev[1]
                    smoothed = (round(sx, 3), round(sy, 3))
                    obj.pitch_xy = smoothed
                    ema_pos[key] = smoothed
                else:
                    ema_pos[key] = (px, py)

    def assign_canonical_roles(
        self,
        frames: List[FrameDetections],
        attack_dirs: Optional[Dict[int, int]] = None,
    ) -> None:
        """Smooth pitch coordinates and assign stabilized canonical roles (LB..ST)."""
        self._smooth_pitch_positions(frames, alpha=0.45)
        attack_dirs = attack_dirs or self._infer_attack_dirs(frames)
        persistence = self._track_persistence_scores(frames)
        slot_coords = np.array([[sx, sy] for _, sx, sy in CANONICAL_ROLE_SLOTS], dtype=np.float32)

        role_windows: Dict[Tuple[int, int], Deque[str]] = defaultdict(lambda: deque(maxlen=9))

        for f in frames:
            if not f.is_tactical_view:
                continue
            for gk in f.goalkeepers:
                gk.canonical_role = "GK"
            for tid in (1, 2):
                outfield = [p for p in f.players if p.team_id == tid and p.pitch_xy is not None]
                if not outfield:
                    continue

                # Prioritize top-10 most persistent tracks so >10 noisy boxes never steal core slots
                ranked = sorted(
                    outfield,
                    key=lambda p: (persistence.get((f.clip_id, p.track_id), 0.0) if p.track_id >= 0 else 0.0, float(p.conf)),
                    reverse=True,
                )
                primary = ranked[:10]
                overflow = ranked[10:]

                atk_d = attack_dirs[tid]
                norm_pts = []
                for p in primary:
                    nx_m = p.pitch_xy[0] if atk_d == 1 else (PITCH_LENGTH_M - p.pitch_xy[0])
                    ny_m = p.pitch_xy[1] if atk_d == 1 else (PITCH_WIDTH_M - p.pitch_xy[1])
                    norm_pts.append([nx_m, ny_m])
                pts_arr = np.asarray(norm_pts, dtype=np.float32)

                cost = np.linalg.norm(pts_arr[:, None, :] - slot_coords[None, :, :], axis=2)
                row_ind, col_ind = linear_sum_assignment(cost)
                for r_i, c_i in zip(row_ind, col_ind):
                    role_lbl = CANONICAL_ROLE_SLOTS[c_i][0]
                    p = primary[r_i]
                    if p.track_id >= 0:
                        win = role_windows[(f.clip_id, p.track_id)]
                        win.append(role_lbl)
                        p.canonical_role = Counter(win).most_common(1)[0][0]
                    else:
                        p.canonical_role = role_lbl

                # Map any extra overflow player to nearest canonical slot instead of phantom "MID"
                for p in overflow:
                    nx_m = p.pitch_xy[0] if atk_d == 1 else (PITCH_LENGTH_M - p.pitch_xy[0])
                    ny_m = p.pitch_xy[1] if atk_d == 1 else (PITCH_WIDTH_M - p.pitch_xy[1])
                    d_vec = np.linalg.norm(slot_coords - np.array([nx_m, ny_m], dtype=np.float32), axis=1)
                    p.canonical_role = CANONICAL_ROLE_SLOTS[int(np.argmin(d_vec))][0]

    @staticmethod
    def _obj_node_key(obj: TrackedObject, fallback_idx: int) -> str:
        if obj.track_id >= 0:
            return f"T{obj.track_id}"
        if obj.canonical_role:
            return f"R{obj.canonical_role}_{fallback_idx}"
        return f"I{fallback_idx}"

    @staticmethod
    def _compute_tactical_mesh_edges(
        nodes: List[Tuple[str, Tuple[float, float]]],
        max_delaunay_m: float,
        max_mst_m: float,
        max_degree: int = 4,
    ) -> Set[Tuple[str, str]]:
        """
        Compute a connected, uncluttered team formation mesh combining:
          1. Minimum Spanning Tree (guarantees formation continuity across lines)
          2. Bounded Delaunay triangulation (or k=2 neighbors for <4/collinear points)
        """
        n = len(nodes)
        if n < 2:
            return set()

        pts = np.asarray([pt for _, pt in nodes], dtype=np.float32)
        G_all = nx.Graph()
        for i in range(n):
            G_all.add_node(i)
        for i in range(n):
            for j in range(i + 1, n):
                d_m = float(math.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]))
                G_all.add_edge(i, j, weight=d_m)

        selected_idx_pairs: Set[Tuple[int, int]] = set()
        deg: Dict[int, int] = defaultdict(int)

        # 1. MST backbone guarantees no isolated sub-graphs
        mst = nx.minimum_spanning_tree(G_all, weight="weight")
        for u, v, d in mst.edges(data=True):
            if float(d["weight"]) <= max_mst_m:
                pair = (min(u, v), max(u, v))
                selected_idx_pairs.add(pair)
                deg[u] += 1
                deg[v] += 1

        # 2. Delaunay triangulation / k-NN enrichment capped by degree and distance
        candidate_pairs: Set[Tuple[int, int]] = set()
        if n >= 4 and float(np.ptp(pts[:, 0])) > 1.0 and float(np.ptp(pts[:, 1])) > 1.0:
            try:
                tri = Delaunay(pts)
                for simplex in tri.simplices:
                    a, b, c = int(simplex[0]), int(simplex[1]), int(simplex[2])
                    for p_i, p_j in ((a, b), (b, c), (a, c)):
                        candidate_pairs.add((min(p_i, p_j), max(p_i, p_j)))
            except Exception:
                candidate_pairs.clear()

        if not candidate_pairs:
            for i in range(n):
                nbrs = sorted(
                    ((j, G_all[i][j]["weight"]) for j in range(n) if j != i),
                    key=lambda item: item[1],
                )
                for j, _ in nbrs[:2]:
                    candidate_pairs.add((min(i, j), max(i, j)))

        ranked_cands = sorted(
            (
                (i, j, float(G_all[i][j]["weight"]))
                for (i, j) in candidate_pairs
                if 2.0 <= float(G_all[i][j]["weight"]) <= max_delaunay_m
            ),
            key=lambda item: item[2],
        )
        for i, j, _ in ranked_cands:
            if (i, j) in selected_idx_pairs:
                continue
            if deg[i] < max_degree and deg[j] < max_degree:
                selected_idx_pairs.add((i, j))
                deg[i] += 1
                deg[j] += 1

        out_edges: Set[Tuple[str, str]] = set()
        for i, j in selected_idx_pairs:
            k_u, k_v = nodes[i][0], nodes[j][0]
            out_edges.add((k_u, k_v) if k_u <= k_v else (k_v, k_u))
        return out_edges

    @staticmethod
    def _stabilize_possession_sequence(
        frames: List[FrameDetections],
        frame_states: Dict[int, FramePossessionState],
    ) -> Dict[int, int]:
        """Eliminate mid-clip team possession flips during unowned ball flight."""
        resolved: Dict[int, int] = {}
        clips: Dict[int, List[int]] = defaultdict(list)
        for f in frames:
            if f.is_tactical_view:
                clips[f.clip_id].append(f.frame_idx)

        for frame_idxs in clips.values():
            first_known = 1
            for fi in frame_idxs:
                st = frame_states.get(fi)
                if st and st.possessing_team in (1, 2):
                    first_known = st.possessing_team
                    break

            cur = first_known
            for fi in frame_idxs:
                st = frame_states.get(fi)
                if st and st.possessing_team in (1, 2):
                    cur = st.possessing_team
                resolved[fi] = cur
        return resolved

    def build_live_frame_overlays(
        self,
        frames: List[FrameDetections],
        frame_states: Dict[int, FramePossessionState],
        attack_dirs: Optional[Dict[int, int]] = None,
    ) -> Tuple[Dict[int, FrameNetworkOverlay], Dict[int, float]]:
        """
        Compute cohesive, temporally smoothed tactical networks, active carrier lanes,
        and hysteresis-guarded exposed defensive gaps per tactical frame.
        """
        overlays: Dict[int, FrameNetworkOverlay] = {}
        lane_counts: Dict[int, List[int]] = {1: [], 2: []}
        attack_dirs = attack_dirs or self._infer_attack_dirs(frames)
        persistence = self._track_persistence_scores(frames)
        poss_resolved = self._stabilize_possession_sequence(frames, frame_states)

        # Temporal hysteresis state per (clip_id, team_id)
        edge_scores: Dict[Tuple[int, int], Dict[Tuple[str, str], float]] = defaultdict(dict)
        edge_active: Dict[Tuple[int, int], Set[Tuple[str, str]]] = defaultdict(set)
        team_frame_seen: Set[Tuple[int, int]] = set()

        # Recent confirmed ball carrier memory per clip (prevents random atk_players[0] jumps)
        recent_carrier_by_clip: Dict[int, Tuple[int, int]] = {}  # clip_id -> (track_id, frames_ago)
        gap_streaks: Dict[Tuple[int, Tuple[str, str]], int] = defaultdict(int)
        active_gaps_by_clip: Dict[int, Set[Tuple[str, str]]] = defaultdict(set)

        for f in frames:
            if not f.is_tactical_view:
                continue

            ov = FrameNetworkOverlay()
            st = frame_states.get(f.frame_idx)
            poss_team = poss_resolved.get(f.frame_idx, 1)
            def_team = 2 if poss_team == 1 else 1

            # Collect top-10 persistent outfield players per team + nearest GK
            team_nodes: Dict[int, List[Tuple[str, Tuple[float, float]]]] = {}
            team_pos_map: Dict[int, Dict[str, Tuple[float, float]]] = {}
            team_outfield: Dict[int, List[TrackedObject]] = {}

            for tid in (1, 2):
                outfield = sorted(
                    [p for p in f.players if p.team_id == tid and p.pitch_xy is not None],
                    key=lambda p: (persistence.get((f.clip_id, p.track_id), 0.0) if p.track_id >= 0 else 0.0, float(p.conf)),
                    reverse=True,
                )[:10]
                team_outfield[tid] = outfield

                nodes: List[Tuple[str, Tuple[float, float]]] = []
                pos_map: Dict[str, Tuple[float, float]] = {}
                for idx_p, p in enumerate(outfield):
                    key = self._obj_node_key(p, idx_p)
                    if key not in pos_map:
                        nodes.append((key, p.pitch_xy))
                        pos_map[key] = p.pitch_xy

                # Include GK as network node when connected within reasonable build-up range
                for idx_g, gk in enumerate(f.goalkeepers):
                    if gk.team_id == tid and gk.pitch_xy is not None and outfield:
                        min_d = min(math.hypot(gk.pitch_xy[0] - p.pitch_xy[0], gk.pitch_xy[1] - p.pitch_xy[1]) for p in outfield)
                        if min_d <= 30.0:
                            gk_key = self._obj_node_key(gk, 100 + idx_g)
                            if gk_key not in pos_map:
                                nodes.append((gk_key, gk.pitch_xy))
                                pos_map[gk_key] = gk.pitch_xy

                team_nodes[tid] = nodes
                team_pos_map[tid] = pos_map

            # Update temporally smoothed tactical meshes for both attacking & defending teams
            for tid, max_del, max_mst, target_list in (
                (poss_team, 28.0, 36.0, ov.attacking_lanes),
                (def_team, 24.0, 32.0, ov.defensive_links),
            ):
                nodes = team_nodes[tid]
                pos_map = team_pos_map[tid]
                if len(nodes) < 2:
                    continue

                raw_edges = self._compute_tactical_mesh_edges(nodes, max_del, max_mst, max_degree=4)
                state_key = (f.clip_id, tid)
                scores = edge_scores[state_key]
                act_set = edge_active[state_key]

                if state_key not in team_frame_seen:
                    team_frame_seen.add(state_key)
                    for e in raw_edges:
                        scores[e] = 0.85
                        act_set.add(e)
                else:
                    candidate_union = set(scores.keys()) | raw_edges
                    to_prune: List[Tuple[str, str]] = []
                    for e in candidate_union:
                        in_now = e in raw_edges
                        new_sc = 0.68 * scores.get(e, 0.0) + (0.32 if in_now else 0.0)
                        if new_sc < 0.05 and not in_now:
                            to_prune.append(e)
                            act_set.discard(e)
                            continue
                        scores[e] = new_sc
                        if new_sc >= 0.45:
                            act_set.add(e)
                        elif new_sc < 0.22:
                            act_set.discard(e)
                    for e in to_prune:
                        scores.pop(e, None)

                for u_k, v_k in sorted(act_set):
                    if u_k in pos_map and v_k in pos_map:
                        target_list.append((pos_map[u_k], pos_map[v_k]))

            # Active ball-carrier passing lanes (NEVER falls back to atk_players[0])
            atk_players = team_outfield[poss_team]
            def_players = team_outfield[def_team]
            active_carrier: Optional[TrackedObject] = None

            if st and st.carrier_track_id is not None:
                active_carrier = next((p for p in atk_players if p.track_id == st.carrier_track_id), None)
                if active_carrier is not None and active_carrier.track_id >= 0:
                    recent_carrier_by_clip[f.clip_id] = (active_carrier.track_id, 0)
            elif f.clip_id in recent_carrier_by_clip and st and st.ball_xy is not None:
                rec_tid, ago = recent_carrier_by_clip[f.clip_id]
                if ago < 3:
                    cand = next((p for p in atk_players if p.track_id == rec_tid), None)
                    if cand is not None and cand.pitch_xy is not None:
                        if math.hypot(cand.pitch_xy[0] - st.ball_xy[0], cand.pitch_xy[1] - st.ball_xy[1]) <= 4.5:
                            active_carrier = cand
                            recent_carrier_by_clip[f.clip_id] = (rec_tid, ago + 1)

            if active_carrier is not None and active_carrier.pitch_xy is not None and len(atk_players) >= 2:
                open_count = 0
                others = sorted(
                    [p for p in atk_players if p is not active_carrier and p.pitch_xy is not None],
                    key=lambda p: math.hypot(p.pitch_xy[0] - active_carrier.pitch_xy[0], p.pitch_xy[1] - active_carrier.pitch_xy[1]),
                )
                for mate in others[:5]:
                    d_len = math.hypot(mate.pitch_xy[0] - active_carrier.pitch_xy[0], mate.pitch_xy[1] - active_carrier.pitch_xy[1])
                    if d_len < 3.0 or d_len > 38.0:
                        continue
                    blocked = any(
                        _point_to_segment_dist(opp.pitch_xy, active_carrier.pitch_xy, mate.pitch_xy) < self.passing_lane_block_m
                        for opp in def_players
                        if opp.pitch_xy is not None
                    )
                    if not blocked:
                        ov.carrier_lanes.append((active_carrier.pitch_xy, mate.pitch_xy))
                        open_count += 1
                lane_counts[poss_team].append(open_count)
            elif st and st.ball_xy is not None and len(atk_players) >= 2:
                # Track lane openness metric when ball is in flight without drawing a random star
                pivot = min(
                    atk_players,
                    key=lambda p: math.hypot(p.pitch_xy[0] - st.ball_xy[0], p.pitch_xy[1] - st.ball_xy[1]),
                )
                others = sorted(
                    [p for p in atk_players if p is not pivot and p.pitch_xy is not None],
                    key=lambda p: math.hypot(p.pitch_xy[0] - pivot.pitch_xy[0], p.pitch_xy[1] - pivot.pitch_xy[1]),
                )
                open_count = 0
                for mate in others[:5]:
                    d_len = math.hypot(mate.pitch_xy[0] - pivot.pitch_xy[0], mate.pitch_xy[1] - pivot.pitch_xy[1])
                    if 3.0 <= d_len <= 38.0 and not any(
                        _point_to_segment_dist(opp.pitch_xy, pivot.pitch_xy, mate.pitch_xy) < self.passing_lane_block_m
                        for opp in def_players
                        if opp.pitch_xy is not None
                    ):
                        open_count += 1
                lane_counts[poss_team].append(open_count)

            # Back-line exposed defensive gap alerts (> exposed_gap_m) with 2-frame persistence
            if len(def_players) >= 3:
                atk_d = attack_dirs.get(def_team, 1)
                deep_sorted = sorted(
                    def_players,
                    key=lambda p: p.pitch_xy[0] if atk_d == 1 else -p.pitch_xy[0],
                )
                n_back = min(4, max(3, len(def_players) // 3))
                back_line = sorted(deep_sorted[:n_back], key=lambda p: p.pitch_xy[1])
                frame_gap_keys: Set[Tuple[str, str]] = set()

                for i in range(len(back_line) - 1):
                    d1, d2 = back_line[i], back_line[i + 1]
                    k1 = self._obj_node_key(d1, i)
                    k2 = self._obj_node_key(d2, i + 1)
                    pair_key = (min(k1, k2), max(k1, k2))
                    dist_m = math.hypot(d1.pitch_xy[0] - d2.pitch_xy[0], d1.pitch_xy[1] - d2.pitch_xy[1])
                    frame_gap_keys.add(pair_key)

                    if dist_m > self.exposed_gap_m or (
                        pair_key in active_gaps_by_clip[f.clip_id] and dist_m > (self.exposed_gap_m - 1.5)
                    ):
                        gap_streaks[(f.clip_id, pair_key)] += 1
                        if gap_streaks[(f.clip_id, pair_key)] >= 2:
                            active_gaps_by_clip[f.clip_id].add(pair_key)
                            ov.exposed_gaps.append((d1.pitch_xy, d2.pitch_xy, round(dist_m, 1)))
                    else:
                        gap_streaks[(f.clip_id, pair_key)] = 0
                        active_gaps_by_clip[f.clip_id].discard(pair_key)

                # Clear stale active gaps if players left the back line
                for stale_k in list(active_gaps_by_clip[f.clip_id]):
                    if stale_k not in frame_gap_keys:
                        gap_streaks[(f.clip_id, stale_k)] = 0
                        active_gaps_by_clip[f.clip_id].discard(stale_k)

            overlays[f.frame_idx] = ov

        avg_lanes = {
            1: round(float(np.mean(lane_counts[1])) if lane_counts[1] else 0.0, 2),
            2: round(float(np.mean(lane_counts[2])) if lane_counts[2] else 0.0, 2),
        }
        return overlays, avg_lanes

    def build_team_networks(
        self,
        frames: List[FrameDetections],
        pass_events: List[PassEvent],
        team_names: Dict[int, str],
        avg_open_lanes: Dict[int, float],
    ) -> Dict[int, TeamNetworkSummary]:
        """Aggregate NetworkX passing & role graphs for Team 1 and Team 2."""
        out: Dict[int, TeamNetworkSummary] = {}

        for tid in (1, 2):
            role_positions: Dict[str, List[Tuple[float, float]]] = {}
            role_touches: Dict[str, int] = {}

            for f in frames:
                if not f.is_tactical_view:
                    continue
                for obj in f.players + f.goalkeepers:
                    if obj.team_id == tid and obj.pitch_xy is not None and obj.canonical_role:
                        role_positions.setdefault(obj.canonical_role, []).append(obj.pitch_xy)

            comp_passes = [e for e in pass_events if e.team_id == tid and e.completed]
            G = nx.DiGraph()

            for role, pts in role_positions.items():
                arr = np.asarray(pts, dtype=np.float32)
                G.add_node(
                    role,
                    x_m=round(float(np.mean(arr[:, 0])), 2),
                    y_m=round(float(np.mean(arr[:, 1])), 2),
                    touches=0,
                )

            edge_agg: Dict[Tuple[str, str], Dict[str, object]] = {}
            passes_made: Dict[str, int] = {}
            passes_recv: Dict[str, int] = {}

            for ev in comp_passes:
                u, v = ev.from_role or "CM", ev.to_role or "CM"
                if u == v:
                    continue
                if u not in G:
                    G.add_node(u, x_m=round(ev.from_xy[0], 2), y_m=round(ev.from_xy[1], 2), touches=0)
                if v not in G:
                    G.add_node(v, x_m=round(ev.to_xy[0], 2), y_m=round(ev.to_xy[1], 2), touches=0)

                passes_made[u] = passes_made.get(u, 0) + 1
                passes_recv[v] = passes_recv.get(v, 0) + 1
                role_touches[u] = role_touches.get(u, 0) + 1
                role_touches[v] = role_touches.get(v, 0) + 1

                rec = edge_agg.setdefault((u, v), {"count": 0, "prog": 0, "dists": []})
                rec["count"] = int(rec["count"]) + 1
                if ev.progressive:
                    rec["prog"] = int(rec["prog"]) + 1
                rec["dists"].append(ev.distance_m)

            for (u, v), rec in edge_agg.items():
                G.add_edge(
                    u,
                    v,
                    weight=int(rec["count"]),
                    progressive_count=int(rec["prog"]),
                    avg_distance_m=round(float(np.mean(rec["dists"])), 2),
                )

            undir = G.to_undirected()
            if len(G.nodes) >= 2:
                deg_c = nx.degree_centrality(undir)
                bet_c = nx.betweenness_centrality(undir, weight="weight") if len(G.edges) > 0 else {n: 0.0 for n in G.nodes}
                density = float(nx.density(undir))
                clustering = float(nx.average_clustering(undir)) if len(undir.edges) > 0 else 0.0
                max_deg = max(deg_c.values()) if deg_c else 0.0
                n_nodes = len(undir.nodes)
                centralization = (
                    sum(max_deg - v for v in deg_c.values()) / max(1e-6, (n_nodes - 1))
                    if n_nodes > 2
                    else 0.0
                )
            else:
                deg_c, bet_c = {}, {}
                density, clustering, centralization = 0.0, 0.0, 0.0

            nodes_out: List[TeamNetworkNode] = []
            for role, data in G.nodes(data=True):
                nodes_out.append(
                    TeamNetworkNode(
                        id=role,
                        role=role,
                        x_m=float(data.get("x_m", 52.5)),
                        y_m=float(data.get("y_m", 34.0)),
                        touches=max(role_touches.get(role, 0), 1 if role in role_positions else 0),
                        passes_made=passes_made.get(role, 0),
                        passes_received=passes_recv.get(role, 0),
                        degree_centrality=round(float(deg_c.get(role, 0.0)), 3),
                        betweenness_centrality=round(float(bet_c.get(role, 0.0)), 3),
                    )
                )

            edges_out: List[TeamNetworkEdge] = [
                TeamNetworkEdge(
                    source=u,
                    target=v,
                    pass_count=int(d["weight"]),
                    progressive_count=int(d["progressive_count"]),
                    avg_distance_m=float(d["avg_distance_m"]),
                )
                for u, v, d in sorted(G.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
            ]

            primary_hub = "N/A"
            if nodes_out:
                hub_node = max(
                    nodes_out,
                    key=lambda n: (n.passes_made + n.passes_received, n.degree_centrality, n.touches),
                )
                primary_hub = hub_node.role

            out[tid] = TeamNetworkSummary(
                team_name=team_names[tid],
                nodes=nodes_out,
                edges=edges_out,
                network_density=round(density, 3),
                centralization_index=round(float(np.clip(centralization, 0.0, 1.0)), 3),
                clustering_coefficient=round(clustering, 3),
                primary_hub_role=primary_hub,
                open_passing_lanes_avg=avg_open_lanes.get(tid, 0.0),
            )

        return out
