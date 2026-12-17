"""
Strengths & Weaknesses Diagnosis Engine.

Computes scale-invariant 0-100 tactical KPI scores and evidence-backed
Strength/Weakness cards from Possession, Pass Networks, Attack Shape, and
Defensive Block geometry using `vision/analytics/tactical_rules.py`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from vision.analytics.tactical_rules import (
    TeamMatchSnapshot,
    evaluate_matchup_snapshots,
    evaluate_single_snapshot,
)
from vision.schemas import (
    AttackProfileMetrics,
    DefenseProfileMetrics,
    PassMetrics,
    PossessionMetrics,
    StrengthWeaknessItem,
    TacticalPeriodSummary,
    TeamNetworkSummary,
)


def _guarantee_non_empty(
    team_name: str,
    kpis: Dict[str, float],
    strengths: List[StrengthWeaknessItem],
    weaknesses: List[StrengthWeaknessItem],
    atk: AttackProfileMetrics,
    dfn: DefenseProfileMetrics,
    passes: PassMetrics,
) -> Tuple[List[StrengthWeaknessItem], List[StrengthWeaknessItem]]:
    if not strengths:
        best_k = max(kpis, key=kpis.get)
        strengths.append(
            StrengthWeaknessItem(
                category="Tactical Baseline",
                title=f"{team_name}: Relative Edge in {best_k.replace('_', ' ').title()}",
                evidence=(
                    f"{team_name} scored {kpis[best_k]:.1f}/100 in {best_k.replace('_', ' ')} "
                    f"across {atk.frames_observed + dfn.frames_observed} tactical frames."
                ),
                severity_or_score=kpis[best_k],
            )
        )
    if not weaknesses:
        worst_k = min(kpis, key=kpis.get)
        weaknesses.append(
            StrengthWeaknessItem(
                category="Optimization Target",
                title=f"{team_name}: Refine {worst_k.replace('_', ' ').title()}",
                evidence=(
                    f"Lowest KPI was {worst_k.replace('_', ' ')} ({kpis[worst_k]:.1f}/100); "
                    f"monitor spacing ({dfn.def_mid_gap_m:.1f}m DEF-MID) and progression ({passes.progressive_passes} prog passes)."
                ),
                severity_or_score=round(100.0 - kpis[worst_k], 1),
            )
        )
    return strengths, weaknesses


class TacticalStrengthsWeaknessesEngine:
    """Evaluates team tactical strengths, weaknesses, and 0-100 KPI scorecard."""

    @staticmethod
    def evaluate_team(
        team_name: str,
        poss: PossessionMetrics,
        passes: PassMetrics,
        network: TeamNetworkSummary,
        atk: AttackProfileMetrics,
        dfn: DefenseProfileMetrics,
        team_id: int = 1,
    ) -> Tuple[Dict[str, float], List[StrengthWeaknessItem], List[StrengthWeaknessItem]]:
        """Evaluate a single team standalone (backwards-compatible entry point)."""
        snap = TeamMatchSnapshot(
            team_id=team_id,
            team_name=team_name,
            poss=poss,
            passes=passes,
            network=network,
            atk=atk,
            dfn=dfn,
        )
        kpis, strengths, weaknesses = evaluate_single_snapshot(snap)
        strengths, weaknesses = _guarantee_non_empty(team_name, kpis, strengths, weaknesses, atk, dfn, passes)
        return kpis, strengths, weaknesses

    @staticmethod
    def evaluate_matchup(
        team_a: Tuple[str, PossessionMetrics, PassMetrics, TeamNetworkSummary, AttackProfileMetrics, DefenseProfileMetrics],
        team_b: Tuple[str, PossessionMetrics, PassMetrics, TeamNetworkSummary, AttackProfileMetrics, DefenseProfileMetrics],
        periods: Optional[List[TacticalPeriodSummary]] = None,
    ) -> Dict[int, Tuple[Dict[str, float], List[StrengthWeaknessItem], List[StrengthWeaknessItem]]]:
        """Evaluate Team A and Team B comparatively so each team receives distinct matchup-specific insights."""
        snap_a = TeamMatchSnapshot(1, *team_a)
        snap_b = TeamMatchSnapshot(2, *team_b)
        raw = evaluate_matchup_snapshots(snap_a, snap_b, periods=periods)

        out: Dict[int, Tuple[Dict[str, float], List[StrengthWeaknessItem], List[StrengthWeaknessItem]]] = {}
        for tid, snap in ((1, snap_a), (2, snap_b)):
            kpis, strengths, weaknesses = raw[tid]
            strengths, weaknesses = _guarantee_non_empty(
                snap.team_name, kpis, strengths, weaknesses, snap.atk, snap.dfn, snap.passes
            )
            out[tid] = (kpis, strengths, weaknesses)
        return out
