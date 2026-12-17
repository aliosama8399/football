"""
Rule-Based Football Tactical Knowledge Engine.

Evaluates two opposing teams comparatively using scale-invariant rates (safe for
both 20-second clips and full 90-minute matches), channel geometry, network hubs,
and half-by-half period trends so each team receives distinct, football-specific
Strengths and Weaknesses rather than identical static templates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from vision.schemas import (
    AttackProfileMetrics,
    DefenseProfileMetrics,
    PassMetrics,
    PossessionMetrics,
    StrengthWeaknessItem,
    TacticalPeriodSummary,
    TeamNetworkSummary,
)

_BACKLINE_ROLES = {"GK", "LB", "LCB", "RCB", "RB"}
_MIDFIELD_ROLES = {"CDM", "LCM", "RCM", "CM", "MID"}
_FRONTLINE_ROLES = {"LW", "RW", "ST"}


@dataclass
class TeamMatchSnapshot:
    """Normalized per-team tactical snapshot with scale-invariant match rates."""

    team_id: int
    team_name: str
    poss: PossessionMetrics
    passes: PassMetrics
    network: TeamNetworkSummary
    atk: AttackProfileMetrics
    dfn: DefenseProfileMetrics

    @property
    def exposed_gap_rate_pct(self) -> float:
        denom = max(1, int(self.dfn.frames_observed or 0))
        return 100.0 * float(self.dfn.exposed_channels_count) / float(denom)

    @property
    def turnover_rate_pct(self) -> float:
        if self.passes.total_passes <= 0:
            return 0.0
        return 100.0 * float(self.passes.turnovers) / float(self.passes.total_passes)

    @property
    def prog_pass_rate_pct(self) -> float:
        if self.passes.completed_passes <= 0:
            return 0.0
        return 100.0 * float(self.passes.progressive_passes) / float(self.passes.completed_passes)

    @property
    def final_third_rate_pct(self) -> float:
        if self.passes.completed_passes <= 0:
            return 0.0
        return 100.0 * float(self.passes.final_third_entries) / float(self.passes.completed_passes)

    @property
    def hub_zone(self) -> str:
        hub = (self.network.primary_hub_role or "").upper()
        if hub in _BACKLINE_ROLES:
            return "backline"
        if hub in _FRONTLINE_ROLES:
            return "frontline"
        if hub == "CDM":
            return "pivot"
        if hub in _MIDFIELD_ROLES:
            return "interior"
        return "unknown"

    @property
    def dominant_channel(self) -> Tuple[str, float]:
        channels = [
            ("Left Wing", float(self.atk.left_channel_pct)),
            ("Central & Half-Spaces", float(self.atk.center_halfspace_pct)),
            ("Right Wing", float(self.atk.right_channel_pct)),
        ]
        return max(channels, key=lambda c: c[1])

    @property
    def weakest_wing(self) -> Tuple[str, float]:
        wings = [
            ("Left Wing", float(self.atk.left_channel_pct)),
            ("Right Wing", float(self.atk.right_channel_pct)),
        ]
        return min(wings, key=lambda c: c[1])


@dataclass
class _RuleCandidate:
    family: str
    item: StrengthWeaknessItem
    priority: float


def compute_tactical_kpis(snap: TeamMatchSnapshot) -> Dict[str, float]:
    """Compute calibrated 0-100 KPI scores safe across clips and 90-minute matches."""
    poss, passes, network, atk, dfn = snap.poss, snap.passes, snap.network, snap.atk, snap.dfn

    ball_retention = float(
        np.clip(0.45 * poss.possession_pct + 0.55 * (passes.pass_accuracy_pct or poss.possession_pct), 0, 100)
    )
    prog_ratio = (passes.progressive_passes / max(1, passes.completed_passes)) * 100.0
    progression_threat = float(
        np.clip(0.55 * prog_ratio + 0.45 * poss.attacking_third_pct + min(30.0, passes.box_passes * 3.0), 0, 100)
    )
    network_balance = float(
        np.clip(network.network_density * 70.0 + (1.0 - network.centralization_index) * 55.0, 0, 100)
    )
    width_utilization = float(np.clip((atk.width_m / 58.0) * 100.0, 0, 100))

    if dfn.hull_area_m2 <= 0:
        def_compactness = 55.0
    else:
        def_compactness = float(np.clip(105.0 - max(0.0, dfn.hull_area_m2 - 550.0) / 14.0, 15, 98))

    max_gap = max(dfn.def_mid_gap_m, dfn.mid_att_gap_m)
    gap_rate_pen = min(48.0, snap.exposed_gap_rate_pct * 0.60) if dfn.frames_observed > 0 else min(45.0, dfn.exposed_channels_count * 2.5)
    line_discipline = float(np.clip(100.0 - max(0.0, max_gap - 9.0) * 4.2 - gap_rate_pen, 10, 98))
    pressing_aggression = float(
        np.clip(dfn.pressing_intensity * 35.0 + max(0.0, dfn.defensive_line_height_m - 25.0) * 1.2, 10, 98)
    )

    return {
        "ball_retention": round(ball_retention, 1),
        "progression_threat": round(progression_threat, 1),
        "network_balance": round(network_balance, 1),
        "width_utilization": round(width_utilization, 1),
        "defensive_compactness": round(def_compactness, 1),
        "line_discipline": round(line_discipline, 1),
        "pressing_aggression": round(pressing_aggression, 1),
    }


def _period_trends(
    team_id: int,
    periods: Optional[List[TacticalPeriodSummary]],
) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    """Return (h2_vs_h1_poss_delta, h2_vs_h1_line_drop_m, h2_gap_spike) when both halves exist."""
    if not periods:
        return None, None, None
    h1 = [p for p in periods if p.half == 1 and p.tactical_frames > 0]
    h2 = [p for p in periods if p.half == 2 and p.tactical_frames > 0]
    if not h1 or not h2:
        return None, None, None

    p1 = float(np.mean([p.possession_pct_a if team_id == 1 else p.possession_pct_b for p in h1]))
    p2 = float(np.mean([p.possession_pct_a if team_id == 1 else p.possession_pct_b for p in h2]))
    l1 = float(np.mean([p.def_line_height_a_m if team_id == 1 else p.def_line_height_b_m for p in h1]))
    l2 = float(np.mean([p.def_line_height_a_m if team_id == 1 else p.def_line_height_b_m for p in h2]))
    g1 = sum(p.exposed_gaps_a if team_id == 1 else p.exposed_gaps_b for p in h1)
    g2 = sum(p.exposed_gaps_a if team_id == 1 else p.exposed_gaps_b for p in h2)
    return (p2 - p1), (l1 - l2), (g2 - g1)


def _evaluate_strength_rules(
    snap: TeamMatchSnapshot,
    opp: Optional[TeamMatchSnapshot],
    kpis: Dict[str, float],
    periods: Optional[List[TacticalPeriodSummary]],
) -> List[_RuleCandidate]:
    cands: List[_RuleCandidate] = []
    poss, passes, network, atk, dfn = snap.poss, snap.passes, snap.network, snap.atk, snap.dfn

    # Rule 1: Defensive Archetype — Aggressive High-Line Press vs Compact Mid/Low-Block Shell
    opp_line = opp.dfn.defensive_line_height_m if opp else 34.0
    if dfn.block_type == "High Press" or (dfn.defensive_line_height_m >= 42.0 and (opp is None or dfn.defensive_line_height_m - opp_line >= 4.0)):
        lead = max(0.0, dfn.defensive_line_height_m - opp_line)
        cands.append(
            _RuleCandidate(
                family="def_posture",
                priority=84.0 + min(25.0, lead * 2.5),
                item=StrengthWeaknessItem(
                    category="Pressing & Territory",
                    title=f"Aggressive High-Line Press ({dfn.defensive_line_height_m:.1f}m Line)",
                    evidence=(
                        f"{snap.team_name} squeezed play up to {dfn.defensive_line_height_m:.1f}m in {dfn.formation} "
                        f"({f'+{lead:.1f}m higher than {opp.team_name}' if opp else 'high territorial squeeze'}), "
                        f"maintaining a {dfn.def_mid_gap_m:.1f}m DEF-MID distance."
                    ),
                    severity_or_score=kpis["pressing_aggression"],
                ),
            )
        )
    elif dfn.hull_area_m2 > 0 and dfn.hull_area_m2 <= 860.0 and (
        (opp is not None and dfn.hull_area_m2 <= opp.dfn.hull_area_m2 - 20.0)
        or dfn.exposed_channels_count <= 2
        or dfn.block_type in ("Mid-Block", "Low-Block")
    ):
        tight_edge = max(0.0, (opp.dfn.hull_area_m2 - dfn.hull_area_m2) if opp else 100.0)
        cands.append(
            _RuleCandidate(
                family="def_posture",
                priority=76.0 + min(20.0, tight_edge * 0.25),
                item=StrengthWeaknessItem(
                    category="Defensive Structure",
                    title=f"Compact {dfn.block_type} Shell ({dfn.hull_area_m2:.0f} m² Hull)",
                    evidence=(
                        f"Out of possession in {dfn.formation}, {snap.team_name} held a compact {dfn.hull_area_m2:.0f} m² block "
                        f"at {dfn.defensive_line_height_m:.1f}m ({dfn.def_mid_gap_m:.1f}m DEF-MID separation"
                        f"{f', {tight_edge:.0f} m² tighter than {opp.team_name}' if opp and tight_edge > 0 else ''})."
                    ),
                    severity_or_score=kpis["defensive_compactness"],
                ),
            )
        )

    # Rule 2: Progression Style — Final-Third Territorial Dominance vs Direct Vertical Transitions
    f3_advantage = (passes.final_third_entries / max(1, opp.passes.final_third_entries)) if opp else 1.5
    if (opp is not None and f3_advantage >= 1.25 and passes.final_third_entries >= 10) or (
        opp is None and (poss.attacking_third_pct >= 28.0 or passes.final_third_entries >= 5)
    ):
        cands.append(
            _RuleCandidate(
                family="progression",
                priority=82.0 + min(24.0, (f3_advantage - 1.0) * 18.0 + poss.attacking_third_pct * 0.25),
                item=StrengthWeaknessItem(
                    category="Final-Third Entry",
                    title=f"Final-Third Territorial Dominance ({passes.final_third_entries} Entries)",
                    evidence=(
                        f"{snap.team_name} pinned play forward with {passes.final_third_entries} final-third entries and "
                        f"{poss.attacking_third_pct:.1f}% attacking-third share ({passes.progressive_passes} progressive passes"
                        f"{f' vs {opp.passes.final_third_entries} by {opp.team_name}' if opp else ''})."
                    ),
                    severity_or_score=kpis["progression_threat"],
                ),
            )
        )
    elif passes.progressive_passes >= 2 and (
        opp is None
        or passes.progressive_passes > opp.passes.progressive_passes
        or snap.prog_pass_rate_pct > opp.prog_pass_rate_pct + 1.0
        or atk.depth_m > opp.atk.depth_m + 1.5
    ):
        prog_edge = (snap.prog_pass_rate_pct - opp.prog_pass_rate_pct) if opp else 4.0
        cands.append(
            _RuleCandidate(
                family="progression",
                priority=78.0 + min(22.0, max(0.0, prog_edge) * 3.0 + passes.progressive_passes * 0.12),
                item=StrengthWeaknessItem(
                    category="Attacking Progression",
                    title=f"Direct Vertical Progression ({passes.progressive_passes} Prog. Passes)",
                    evidence=(
                        f"Stretching vertically to {atk.depth_m:.1f}m depth, {snap.team_name} hit {passes.progressive_passes} progressive passes "
                        f"({snap.prog_pass_rate_pct:.1f}% of completions) and {passes.final_third_entries} final-third entries."
                    ),
                    severity_or_score=kpis["progression_threat"],
                ),
            )
        )

    # Rule 3: Spatial Attacking Channels — Balanced Tri-Channel vs Central Overload vs Wing Overload
    l_pct, c_pct, r_pct = atk.left_channel_pct, atk.center_halfspace_pct, atk.right_channel_pct
    if c_pct >= 48.0:
        c_edge = (c_pct - opp.atk.center_halfspace_pct) if opp else (c_pct - 40.0)
        cands.append(
            _RuleCandidate(
                family="channels",
                priority=77.0 + min(20.0, max(0.0, c_edge) * 1.1),
                item=StrengthWeaknessItem(
                    category="Half-Space Control",
                    title=f"Central & Half-Space Overload ({c_pct:.1f}%)",
                    evidence=(
                        f"In {atk.formation}, {snap.team_name} funneled {c_pct:.1f}% of attacking progression through central/half-space pockets "
                        f"({atk.width_m:.1f}m width, {l_pct:.1f}% left / {r_pct:.1f}% right)."
                    ),
                    severity_or_score=kpis["width_utilization"],
                ),
            )
        )
    elif atk.width_m >= 40.0 and min(l_pct, r_pct) >= 24.0 and c_pct < 48.0:
        bal_bonus = max(0.0, atk.width_m - (opp.atk.width_m if opp else 40.0))
        cands.append(
            _RuleCandidate(
                family="channels",
                priority=79.0 + min(18.0, bal_bonus * 2.0 + (atk.width_m - 40.0) * 0.8),
                item=StrengthWeaknessItem(
                    category="Attacking Width",
                    title=f"Balanced Tri-Channel Stretching ({atk.width_m:.1f}m Width)",
                    evidence=(
                        f"{snap.team_name}'s {atk.formation} stretched the pitch to {atk.width_m:.1f}m with threat distributed across "
                        f"Left ({l_pct:.1f}%), Center ({c_pct:.1f}%), and Right ({r_pct:.1f}%)."
                    ),
                    severity_or_score=kpis["width_utilization"],
                ),
            )
        )
    elif max(l_pct, r_pct) >= 36.0:
        dom_lbl, dom_val = snap.dominant_channel
        cands.append(
            _RuleCandidate(
                family="channels",
                priority=74.0 + min(16.0, (dom_val - 34.0)),
                item=StrengthWeaknessItem(
                    category="Flank Focus",
                    title=f"{dom_lbl} Isolation ({dom_val:.1f}%)",
                    evidence=(
                        f"{snap.team_name} overloaded the {dom_lbl.lower()} ({dom_val:.1f}% of progression) across {atk.width_m:.1f}m attacking width."
                    ),
                    severity_or_score=kpis["width_utilization"],
                ),
            )
        )

    # Rule 4: Playmaking Hub Role & Network Structure (Midfield Pivot vs Deep Back-Line Launchpad)
    hub = network.primary_hub_role
    if network.network_density >= 0.18 or network.open_passing_lanes_avg >= 2.2:
        if snap.hub_zone in ("interior", "pivot", "frontline"):
            cands.append(
                _RuleCandidate(
                    family="network",
                    priority=75.0 + min(15.0, (1.0 - network.centralization_index) * 15.0),
                    item=StrengthWeaknessItem(
                        category="Team Network",
                        title=f"Front-Foot {hub} Passing Hub ({network.open_passing_lanes_avg:.1f} Lanes)",
                        evidence=(
                            f"Low centralization ({network.centralization_index:.2f}) routed through midfield hub {hub}, "
                            f"sustaining {network.open_passing_lanes_avg:.1f} open passing lanes/frame."
                        ),
                        severity_or_score=kpis["network_balance"],
                    ),
                )
            )
        elif snap.hub_zone == "backline":
            cands.append(
                _RuleCandidate(
                    family="network",
                    priority=72.0 + min(14.0, (1.0 - network.centralization_index) * 14.0),
                    item=StrengthWeaknessItem(
                        category="Team Network",
                        title=f"Deep Back-Line Distributor ({hub} Launchpad)",
                        evidence=(
                            f"With {network.centralization_index:.2f} centralization and {network.open_passing_lanes_avg:.1f} open lanes/frame, "
                            f"{snap.team_name} bypassed pressure from {hub} directly into forward outlets."
                        ),
                        severity_or_score=kpis["network_balance"],
                    ),
                )
            )

    # Rule 5: Ball Retention & Circulation Accuracy
    acc_edge = (passes.pass_accuracy_pct - opp.passes.pass_accuracy_pct) if opp else 5.0
    if poss.possession_pct >= 54.0 or (passes.total_passes > 0 and acc_edge >= 4.0) or passes.pass_accuracy_pct >= 74.0:
        cands.append(
            _RuleCandidate(
                family="retention",
                priority=76.0 + min(20.0, max(0.0, poss.possession_pct - 50.0) + max(0.0, acc_edge) * 1.5),
                item=StrengthWeaknessItem(
                    category="Possession & Control",
                    title=f"Controlled Ball Circulation ({passes.pass_accuracy_pct:.1f}% Acc)",
                    evidence=(
                        f"{snap.team_name} held {poss.possession_pct:.1f}% possession ({passes.completed_passes}/{passes.total_passes} completed"
                        f"{f', +{acc_edge:.1f}% higher accuracy than {opp.team_name}' if opp and acc_edge > 0 else ''})."
                    ),
                    severity_or_score=kpis["ball_retention"],
                ),
            )
        )

    # Rule 6: Aggressive Pressing Density
    if dfn.pressing_intensity >= 1.2:
        cands.append(
            _RuleCandidate(
                family="pressing",
                priority=73.0 + min(15.0, (dfn.pressing_intensity - 1.0) * 10.0),
                item=StrengthWeaknessItem(
                    category="Pressing",
                    title=f"Ball-Oriented Counter-Press ({dfn.pressing_intensity:.2f}/frame)",
                    evidence=(
                        f"Averaged {dfn.pressing_intensity:.2f} defenders within 5m of the ball carrier at {dfn.defensive_line_height_m:.1f}m line height."
                    ),
                    severity_or_score=kpis["pressing_aggression"],
                ),
            )
        )

    # Rule 7: Second-Half Momentum Surge (90-minute timelines)
    poss_delta, _, _ = _period_trends(snap.team_id, periods)
    if poss_delta is not None and poss_delta >= 5.0:
        cands.append(
            _RuleCandidate(
                family="momentum",
                priority=71.0 + min(12.0, poss_delta),
                item=StrengthWeaknessItem(
                    category="Match Adaptation",
                    title=f"Second-Half Territory Surge (+{poss_delta:.1f}% Poss)",
                    evidence=f"{snap.team_name} increased ball control by +{poss_delta:.1f}% in the second half relative to the first half.",
                    severity_or_score=round(min(95.0, 65.0 + poss_delta * 2.0), 1),
                ),
            )
        )

    return cands


def _evaluate_weakness_rules(
    snap: TeamMatchSnapshot,
    opp: Optional[TeamMatchSnapshot],
    kpis: Dict[str, float],
    periods: Optional[List[TacticalPeriodSummary]],
) -> List[_RuleCandidate]:
    cands: List[_RuleCandidate] = []
    poss, passes, network, atk, dfn = snap.poss, snap.passes, snap.network, snap.atk, snap.dfn
    max_gap = max(dfn.def_mid_gap_m, dfn.mid_att_gap_m)

    # Rule W1: Space-in-Behind High Defensive Line
    if dfn.defensive_line_height_m >= 43.0 and (dfn.exposed_channels_count >= 2 or dfn.block_type == "High Press"):
        behind_m = max(10.0, 105.0 - dfn.defensive_line_height_m)
        gap_rate = snap.exposed_gap_rate_pct
        cands.append(
            _RuleCandidate(
                family="space_behind",
                priority=86.0 + min(15.0, (dfn.defensive_line_height_m - 42.0) * 2.0),
                item=StrengthWeaknessItem(
                    category="Transition Vulnerability",
                    title=f"Space-in-Behind Risk Behind {dfn.defensive_line_height_m:.1f}m Line",
                    evidence=(
                        f"Pushing to {dfn.defensive_line_height_m:.1f}m leaves ~{behind_m:.0f}m behind the {dfn.formation} back line, "
                        f"with {dfn.exposed_channels_count} transition channel splits ({gap_rate:.1f}% of defending frames)."
                    ),
                    severity_or_score=round(min(98.0, 58.0 + (dfn.defensive_line_height_m - 40.0) * 3.5), 1),
                ),
            )
        )

    # Rule W2: Exposed Inter-Defender Channels (> 16m)
    is_high_gap_rate = snap.exposed_gap_rate_pct >= 8.0 or (dfn.frames_observed <= 120 and dfn.exposed_channels_count >= 2)
    if is_high_gap_rate or (opp is not None and dfn.exposed_channels_count > opp.dfn.exposed_channels_count and dfn.exposed_channels_count >= 2):
        opp_gap_diff = (dfn.exposed_channels_count - opp.dfn.exposed_channels_count) if opp else 0
        gap_bonus = 18.0 if (opp and opp_gap_diff > 0) else 0.0
        title = (
            f"Wide {dfn.block_type} Channel Separation (> 16m)"
            if dfn.block_type != "High Press"
            else "Exposed Inter-Defender Channels (> 16m)"
        )
        cands.append(
            _RuleCandidate(
                family="channel_gaps",
                priority=76.0 + gap_bonus + min(15.0, snap.exposed_gap_rate_pct * 0.25),
                item=StrengthWeaknessItem(
                    category="Defensive Vulnerability",
                    title=title,
                    evidence=(
                        f"Recorded {dfn.exposed_channels_count} alerts ({snap.exposed_gap_rate_pct:.1f}% of {max(1, dfn.frames_observed)} "
                        f"defending frames) where adjacent {dfn.formation} defenders drifted > 16m apart."
                    ),
                    severity_or_score=round(min(96.0, 48.0 + min(48.0, snap.exposed_gap_rate_pct * 0.8 + dfn.exposed_channels_count * 0.002)), 1),
                ),
            )
        )

    # Rule W3: Build-Up Turnovers — Distinguish Press Disruption vs High-Risk Final-Third Ambition
    turnover_rate = snap.turnover_rate_pct
    if passes.turnovers >= 2 and (turnover_rate >= 32.0 or (passes.total_passes > 0 and passes.pass_accuracy_pct < 65.0)):
        facing_high_press = opp is not None and opp.dfn.defensive_line_height_m >= 41.0
        lower_acc = opp is not None and passes.pass_accuracy_pct < opp.passes.pass_accuracy_pct - 2.0
        if facing_high_press or lower_acc:
            cands.append(
                _RuleCandidate(
                    family="ball_security",
                    priority=82.0 + min(16.0, max(0.0, 62.0 - passes.pass_accuracy_pct) * 1.1),
                    item=StrengthWeaknessItem(
                        category="Press Resistance",
                        title=f"Build-Up Disruption Under High Press ({passes.pass_accuracy_pct:.1f}% Acc)",
                        evidence=(
                            f"Under {opp.team_name if opp else 'intense'} pressure ({opp.dfn.defensive_line_height_m:.1f}m line), "
                            f"{snap.team_name} conceded {passes.turnovers} turnovers ({turnover_rate:.1f}% loss rate, "
                            f"{passes.pass_accuracy_pct:.1f}% completion)."
                        ),
                        severity_or_score=round(min(95.0, 45.0 + turnover_rate * 0.85), 1),
                    ),
                )
            )
        else:
            cands.append(
                _RuleCandidate(
                    family="ball_security",
                    priority=77.0 + min(14.0, turnover_rate * 0.25),
                    item=StrengthWeaknessItem(
                        category="Possession Risk",
                        title=f"High-Risk Final-Third Turnovers ({turnover_rate:.1f}% Loss Rate)",
                        evidence=(
                            f"Forcing {passes.final_third_entries} aggressive entries cost {snap.team_name} {passes.turnovers} turnovers "
                            f"({passes.pass_accuracy_pct:.1f}% completion), triggering opponent counter-attacks."
                        ),
                        severity_or_score=round(min(92.0, 42.0 + turnover_rate * 0.80), 1),
                    ),
                )
            )

    # Rule W4: Attacking Flank Asymmetry (one wing starved while center/other wing overloaded)
    weak_wing_lbl, weak_wing_pct = snap.weakest_wing
    dom_lbl, dom_pct = snap.dominant_channel
    if atk.frames_observed >= 10 and weak_wing_pct < 22.0 and dom_pct >= 46.0:
        cands.append(
            _RuleCandidate(
                family="channel_balance",
                priority=80.0 + min(16.0, (24.0 - weak_wing_pct) * 1.8),
                item=StrengthWeaknessItem(
                    category="Channel Balance",
                    title=f"Flank Asymmetry — {weak_wing_lbl} Under-Utilized ({weak_wing_pct:.1f}%)",
                    evidence=(
                        f"{snap.team_name} routed {dom_pct:.1f}% via {dom_lbl} while the {weak_wing_lbl.lower()} saw only "
                        f"{weak_wing_pct:.1f}% involvement, easing opponent horizontal shifting."
                    ),
                    severity_or_score=round(min(90.0, 52.0 + (25.0 - weak_wing_pct) * 3.0), 1),
                ),
            )
        )

    # Rule W5: Deep Build-Up Pinning (defensive hub + lower territory/high opp press)
    if snap.hub_zone == "backline" and (
        (opp is not None and opp.dfn.defensive_line_height_m >= 40.0)
        or poss.attacking_third_pct < 22.0
    ):
        cands.append(
            _RuleCandidate(
                family="build_up_depth",
                priority=79.0 + (6.0 if opp and opp.dfn.defensive_line_height_m >= 42.0 else 0.0),
                item=StrengthWeaknessItem(
                    category="Build-Up Progression",
                    title=f"Deep Build-Up Pinning Around {network.primary_hub_role}",
                    evidence=(
                        f"{snap.team_name}'s primary passing hub stayed deep at {network.primary_hub_role} "
                        f"with only {poss.attacking_third_pct:.1f}% possession in the attacking third."
                    ),
                    severity_or_score=round(min(88.0, 75.0 - poss.attacking_third_pct), 1),
                ),
            )
        )

    # Rule W6: Inter-Line Pocket Exposure
    if max_gap >= 14.5:
        cands.append(
            _RuleCandidate(
                family="line_gap",
                priority=74.0 + min(16.0, (max_gap - 14.0) * 2.5),
                item=StrengthWeaknessItem(
                    category="Line Compactness",
                    title=f"Vertical Pocket Exposure ({max_gap:.1f}m Between Units)",
                    evidence=(
                        f"Line separation reached {max_gap:.1f}m (DEF-MID {dfn.def_mid_gap_m:.1f}m / MID-ATT {dfn.mid_att_gap_m:.1f}m), "
                        f"inviting line-breaking passes between units."
                    ),
                    severity_or_score=round(min(94.0, max_gap * 3.5), 1),
                ),
            )
        )

    # Rule W7: Network Bottleneck / Narrow Footprint / Bloated Hull
    if network.centralization_index > 0.55:
        cands.append(
            _RuleCandidate(
                family="hub_bottleneck",
                priority=73.0 + network.centralization_index * 15.0,
                item=StrengthWeaknessItem(
                    category="Network Fragility",
                    title=f"Over-Reliance on {network.primary_hub_role}",
                    evidence=f"Network centralization {network.centralization_index:.2f} shows heavy dependency on {network.primary_hub_role}; marking this hub disrupts build-up.",
                    severity_or_score=round(network.centralization_index * 100.0, 1),
                ),
            )
        )
    if 0 < atk.width_m < 32.0:
        cands.append(
            _RuleCandidate(
                family="narrow_attack",
                priority=72.0 + (32.0 - atk.width_m),
                item=StrengthWeaknessItem(
                    category="Attacking Width",
                    title=f"Narrow Attacking Footprint ({atk.width_m:.1f}m)",
                    evidence=f"Attacking width averaged {atk.width_m:.1f}m, allowing opponents to stay compact centrally.",
                    severity_or_score=round(100.0 - kpis["width_utilization"], 1),
                ),
            )
        )
    if dfn.hull_area_m2 > 1150.0:
        cands.append(
            _RuleCandidate(
                family="stretched_block",
                priority=74.0 + min(15.0, (dfn.hull_area_m2 - 1150.0) / 30.0),
                item=StrengthWeaknessItem(
                    category="Defensive Compactness",
                    title=f"Stretched Defensive Block ({dfn.hull_area_m2:.0f} m²)",
                    evidence=f"Defensive convex hull expanded to {dfn.hull_area_m2:.0f} m² (depth {dfn.depth_m:.1f}m), opening internal pockets.",
                    severity_or_score=round(100.0 - kpis["defensive_compactness"], 1),
                ),
            )
        )

    # Rule W8: Second-Half Defensive Line Drop / Fatigue
    _, line_drop, gap_spike = _period_trends(snap.team_id, periods)
    if line_drop is not None and line_drop >= 3.5 and (gap_spike or 0) > 0:
        cands.append(
            _RuleCandidate(
                family="fatigue",
                priority=73.0 + min(14.0, line_drop * 1.5),
                item=StrengthWeaknessItem(
                    category="Endurance & Shape",
                    title=f"Second-Half Block Drop (-{line_drop:.1f}m Line)",
                    evidence=f"{snap.team_name}'s defensive line sank -{line_drop:.1f}m in the second half while exposed gaps rose by +{gap_spike}.",
                    severity_or_score=round(min(92.0, 62.0 + line_drop * 4.0), 1),
                ),
            )
        )

    return cands


def _pick_distinct_for_pair(
    cands_a: List[_RuleCandidate],
    cands_b: List[_RuleCandidate],
    limit: int = 3,
) -> Tuple[List[StrengthWeaknessItem], List[StrengthWeaknessItem]]:
    """
    Select top distinct insights per team while preventing identical rule families/titles
    from being duplicated across both teams in the same match report.
    """
    sorted_a = sorted(cands_a, key=lambda c: (c.priority, c.item.severity_or_score), reverse=True)
    sorted_b = sorted(cands_b, key=lambda c: (c.priority, c.item.severity_or_score), reverse=True)

    picked_a: List[_RuleCandidate] = []
    picked_b: List[_RuleCandidate] = []

    used_fam_a: set[str] = set()
    used_fam_b: set[str] = set()

    # Merge-sort both candidate streams globally by priority so the team with the
    # stronger comparative evidence wins any shared rule family/title first!
    combined = sorted(
        [(1, c) for c in sorted_a] + [(2, c) for c in sorted_b],
        key=lambda x: (x[1].priority, x[1].item.severity_or_score),
        reverse=True,
    )
    claimed_titles: set[str] = set()

    for tid, cand in combined:
        target_list = picked_a if tid == 1 else picked_b
        used_fams = used_fam_a if tid == 1 else used_fam_b
        if len(target_list) >= limit:
            continue
        if cand.family in used_fams:
            continue
        norm_title = cand.item.title.split("(")[0].strip().lower()
        if norm_title in claimed_titles:
            continue
        target_list.append(cand)
        used_fams.add(cand.family)
        claimed_titles.add(norm_title)

    # Top up individually only if fewer than `limit` and remaining candidates exist without exact title clash
    for tid, pool, target_list, used_fams in (
        (1, sorted_a, picked_a, used_fam_a),
        (2, sorted_b, picked_b, used_fam_b),
    ):
        other_titles = {c.item.title.strip().lower() for c in (picked_b if tid == 1 else picked_a)}
        for cand in pool:
            if len(target_list) >= limit:
                break
            if cand.family not in used_fams and cand.item.title.strip().lower() not in other_titles:
                target_list.append(cand)
                used_fams.add(cand.family)

    return [c.item for c in picked_a], [c.item for c in picked_b]


def evaluate_single_snapshot(snap: TeamMatchSnapshot) -> Tuple[Dict[str, float], List[StrengthWeaknessItem], List[StrengthWeaknessItem]]:
    """Evaluate one team standalone using scale-invariant rules."""
    kpis = compute_tactical_kpis(snap)
    s_cands = sorted(_evaluate_strength_rules(snap, None, kpis, None), key=lambda c: c.priority, reverse=True)
    w_cands = sorted(_evaluate_weakness_rules(snap, None, kpis, None), key=lambda c: c.priority, reverse=True)
    return kpis, [c.item for c in s_cands[:3]], [c.item for c in w_cands[:3]]


def evaluate_matchup_snapshots(
    snap_a: TeamMatchSnapshot,
    snap_b: TeamMatchSnapshot,
    periods: Optional[List[TacticalPeriodSummary]] = None,
) -> Dict[int, Tuple[Dict[str, float], List[StrengthWeaknessItem], List[StrengthWeaknessItem]]]:
    """Evaluate both teams comparatively and guarantee distinct, matchup-grounded insights."""
    kpis_a = compute_tactical_kpis(snap_a)
    kpis_b = compute_tactical_kpis(snap_b)

    s_a_raw = _evaluate_strength_rules(snap_a, snap_b, kpis_a, periods)
    s_b_raw = _evaluate_strength_rules(snap_b, snap_a, kpis_b, periods)
    w_a_raw = _evaluate_weakness_rules(snap_a, snap_b, kpis_a, periods)
    w_b_raw = _evaluate_weakness_rules(snap_b, snap_a, kpis_b, periods)

    s_a, s_b = _pick_distinct_for_pair(s_a_raw, s_b_raw, limit=3)
    w_a, w_b = _pick_distinct_for_pair(w_a_raw, w_b_raw, limit=3)

    return {
        1: (kpis_a, s_a, w_a),
        2: (kpis_b, s_b, w_b),
    }
