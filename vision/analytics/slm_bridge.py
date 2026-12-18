"""
Sequential SLM Post-Match Tactical Report Bridge.

Runs ONLY after the CV pipeline finishes and GPU memory is freed so the fine-tuned
Qwen SLM (`aliosama8399/football-analysisN`) / configured provider does not collide
with YOLO on 6 GB VRAM.
"""

from __future__ import annotations

import gc
import logging
import socket
from typing import Any, List, Optional, Tuple
from urllib.parse import urlparse

import torch

from vision.schemas import TacticalPeriodSummary, TeamTacticalProfile

logger = logging.getLogger(__name__)


def _is_http_provider_reachable(llm: Any) -> bool:
    """Fast TCP probe (<0.4s) so offline local sidecars (vLLM/Ollama/TRT-LLM) fall back immediately."""
    api_url = getattr(llm, "api_url", None)
    if not api_url or not isinstance(api_url, str) or not api_url.startswith("http"):
        return True
    try:
        parsed = urlparse(api_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def _build_slm_prompt(
    team_a: TeamTacticalProfile,
    team_b: TeamTacticalProfile,
    tactical_frames: int,
    periods: Optional[List[TacticalPeriodSummary]] = None,
    kg_club_context: str = "",
) -> str:
    """Build a compact (< 3,500 chars) factual prompt safe for 2048-token SLM context."""

    def _fmt_team(t: TeamTacticalProfile) -> str:
        top_s = "; ".join(f"{s.title} ({s.evidence})" for s in t.strengths[:2])
        top_w = "; ".join(f"{w.title} ({w.evidence})" for w in t.weaknesses[:2])
        return (
            f"### {t.team_name}\n"
            f"- Possession: {t.possession.possession_pct:.1f}% "
            f"(Def 3rd {t.possession.defensive_third_pct:.0f}%, Mid 3rd {t.possession.middle_third_pct:.0f}%, Att 3rd {t.possession.attacking_third_pct:.0f}%)\n"
            f"- Passing & Network: {t.passes.completed_passes}/{t.passes.total_passes} ({t.passes.pass_accuracy_pct:.1f}%), "
            f"Prog={t.passes.progressive_passes}, Box={t.passes.box_passes}, Turnovers={t.passes.turnovers}, "
            f"Hub={t.network.primary_hub_role}, Density={t.network.network_density:.2f}, Centralization={t.network.centralization_index:.2f}, OpenLanes={t.network.open_passing_lanes_avg:.1f}\n"
            f"- Attack Shape: Formation {t.attack_shape.formation}, Width={t.attack_shape.width_m:.1f}m, Depth={t.attack_shape.depth_m:.1f}m, "
            f"Channels(L/C/R)={t.attack_shape.left_channel_pct:.0f}%/{t.attack_shape.center_halfspace_pct:.0f}%/{t.attack_shape.right_channel_pct:.0f}%, "
            f"Directness={t.attack_shape.directness_index:.2f}, CounterSpd={t.attack_shape.counter_attack_speed_mps:.1f}m/s\n"
            f"- Defense Shape: {t.defense_shape.block_type} ({t.defense_shape.formation}), LineHeight={t.defense_shape.defensive_line_height_m:.1f}m, "
            f"Hull={t.defense_shape.hull_area_m2:.0f}m2, DEF-MID Gap={t.defense_shape.def_mid_gap_m:.1f}m, MID-ATT Gap={t.defense_shape.mid_att_gap_m:.1f}m, "
            f"Pressing={t.defense_shape.pressing_intensity:.2f}, ExposedChannels={t.defense_shape.exposed_channels_count}\n"
            f"- Key Strengths: {top_s}\n"
            f"- Key Weaknesses: {top_w}"
        )

    timeline_block = ""
    if periods:
        lines = []
        for p in periods[:8]:
            lines.append(
                f"- {p.period_label} (H{p.half}): Poss {p.possession_pct_a:.0f}%/{p.possession_pct_b:.0f}%, "
                f"Passes {p.passes_completed_a}/{p.passes_completed_b}, "
                f"Shapes {p.atk_formation_a}/{p.def_formation_a} vs {p.atk_formation_b}/{p.def_formation_b}, "
                f"Gaps {p.exposed_gaps_a}/{p.exposed_gaps_b}"
            )
        timeline_block = "\n\n### Chronological 15-Min Evolution\n" + "\n".join(lines)

    kg_block = ""
    if kg_club_context and kg_club_context.strip():
        kg_block = "\n\n### Pre-Match Club Tactical Baseline\n" + kg_club_context.strip()[:450]

    return (
        f"You are an elite football tactical video analyst. Based STRICTLY on the computer-vision telemetry extracted from "
        f"{tactical_frames} tactical camera frames below, write a concise 4-section tactical report.\n"
        f"Do NOT invent player names or fake goals. Cite the exact possession %, formations, channel %, line heights, and network hubs.\n\n"
        f"{_fmt_team(team_a)}\n\n{_fmt_team(team_b)}{timeline_block}{kg_block}\n\n"
        f"Output exactly these 4 headings:\n"
        f"**1. POSSESSION & TEAM NETWORK CONTROL**\n"
        f"**2. ATTACKING PATTERNS & CHANNEL PROGRESSION**\n"
        f"**3. DEFENSIVE BLOCK, COMPACTNESS & EXPOSED GAPS**\n"
        f"**4. COACHING ADJUSTMENTS (STRENGTHS TO EXPLOIT & WEAKNESSES TO FIX)**"
    )


def _deterministic_coaching_fallback(team_a: TeamTacticalProfile, team_b: TeamTacticalProfile) -> str:
    """High-precision deterministic tactical report if local/cloud SLM servers are offline."""
    dom_team = team_a if team_a.possession.possession_pct >= team_b.possession.possession_pct else team_b
    other_team = team_b if dom_team is team_a else team_a

    def _pref_ch(t: TeamTacticalProfile) -> str:
        ch = [
            ("Left Flank", t.attack_shape.left_channel_pct),
            ("Central/Half-Spaces", t.attack_shape.center_halfspace_pct),
            ("Right Flank", t.attack_shape.right_channel_pct),
        ]
        name, pct = max(ch, key=lambda x: x[1])
        return f"{name} ({pct:.1f}%)"

    return (
        f"**1. POSSESSION & TEAM NETWORK CONTROL**\n"
        f"{dom_team.team_name} controlled {dom_team.possession.possession_pct:.1f}% of tactical-camera possession "
        f"({dom_team.passes.completed_passes}/{dom_team.passes.total_passes} passes, {dom_team.passes.pass_accuracy_pct:.1f}% accuracy), "
        f"routing progression primarily through {dom_team.network.primary_hub_role} "
        f"(network density {dom_team.network.network_density:.2f}, centralization {dom_team.network.centralization_index:.2f}). "
        f"{other_team.team_name} held {other_team.possession.possession_pct:.1f}% possession with {other_team.passes.progressive_passes} progressive passes.\n\n"
        f"**2. ATTACKING PATTERNS & CHANNEL PROGRESSION**\n"
        f"In possession, {team_a.team_name} shaped in {team_a.attack_shape.formation} ({team_a.attack_shape.width_m:.1f}m width, "
        f"directness {team_a.attack_shape.directness_index:.2f}) targeting {_pref_ch(team_a)}, "
        f"while {team_b.team_name} attacked in {team_b.attack_shape.formation} ({team_b.attack_shape.width_m:.1f}m width) "
        f"favoring {_pref_ch(team_b)}.\n\n"
        f"**3. DEFENSIVE BLOCK, COMPACTNESS & EXPOSED GAPS**\n"
        f"Out of possession, {team_a.team_name} operated a {team_a.defense_shape.block_type} at {team_a.defense_shape.defensive_line_height_m:.1f}m "
        f"(hull {team_a.defense_shape.hull_area_m2:.0f} m², DEF-MID gap {team_a.defense_shape.def_mid_gap_m:.1f}m, "
        f"{team_a.defense_shape.exposed_channels_count} exposed channel alerts). "
        f"{team_b.team_name} defended in a {team_b.defense_shape.block_type} at {team_b.defense_shape.defensive_line_height_m:.1f}m "
        f"(hull {team_b.defense_shape.hull_area_m2:.0f} m², {team_b.defense_shape.exposed_channels_count} exposed channel alerts).\n\n"
        f"**4. COACHING ADJUSTMENTS (STRENGTHS TO EXPLOIT & WEAKNESSES TO FIX)**\n"
        f"For {team_a.team_name}: leverage {team_a.strengths[0].title} while addressing {team_a.weaknesses[0].title}. "
        f"For {team_b.team_name}: reinforce {team_b.weaknesses[0].title} and press {team_a.network.primary_hub_role} to disrupt their primary network link."
    )


def generate_slm_tactical_summary(
    team_a: TeamTacticalProfile,
    team_b: TeamTacticalProfile,
    tactical_frames: int,
    rag_system: Any = None,
    periods: Optional[List[TacticalPeriodSummary]] = None,
    kg_club_context: str = "",
) -> Tuple[str, str]:
    """
    Feed extracted CV tactical metrics into the fine-tuned SLM after clearing CV VRAM.
    Returns (report_text, provider_used).
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prompt = _build_slm_prompt(
        team_a,
        team_b,
        tactical_frames,
        periods=periods,
        kg_club_context=kg_club_context,
    )
    sys_prompt = (
        "You are an elite football tactical video analyst. Ground every tactical insight strictly in the "
        "computer-vision match telemetry provided. Never fabricate player names, goals, or unseen stats."
    )

    # 1. Try existing app.state.rag_system.llm if active
    candidates = []
    if rag_system is not None and getattr(rag_system, "llm", None) is not None:
        candidates.append(("rag_active_llm", rag_system.llm))

    # 2. Try configured default provider, then local ONNX if present
    if not candidates:
        try:
            from models.llm_providers import get_llm_provider

            prov = get_llm_provider()
            if prov is not None:
                candidates.append((getattr(prov, "provider_name", "configured"), prov))
        except Exception as exc:
            logger.debug("Default LLM provider init skipped: %s", exc)

    # 3. Also check local ONNX artifact if primary sidecar (e.g. vLLM) is offline
    try:
        from models.llm_providers.onnx import OnnxLLMProvider

        onnx_prov = OnnxLLMProvider()
        if onnx_prov.model_path.exists():
            candidates.append(("onnx_local_slm", onnx_prov))
    except Exception:
        pass

    from eval.langfuse_client import flush_traces, trace_step

    for label, llm in candidates:
        if not _is_http_provider_reachable(llm):
            logger.info("SLM provider %s endpoint offline; skipping quickly.", label)
            continue
        with trace_step(
            "vision_tactical_slm_report",
            as_type="generation",
            model=str(label),
            input=prompt[:1200],
            metadata={
                "team_a": team_a.team_name,
                "team_b": team_b.team_name,
                "tactical_frames": tactical_frames,
            },
        ) as span:
            try:
                if hasattr(llm, "generate"):
                    text = llm.generate(prompt, system_prompt=sys_prompt)
                elif hasattr(llm, "_call_api"):
                    text = llm._call_api(prompt)
                else:
                    continue
                cleaned = (text or "").strip()
                if cleaned and not cleaned.startswith("[") and "API error" not in cleaned and len(cleaned) > 80:
                    used = getattr(llm, "provider_name", label)
                    span.update(output=cleaned[:600])
                    flush_traces()
                    return cleaned, str(used)
            except Exception as exc:
                logger.warning("SLM provider %s failed during tactical summary (%s); trying next.", label, exc)

    fallback_report = _deterministic_coaching_fallback(team_a, team_b)
    with trace_step(
        "vision_tactical_slm_report",
        as_type="generation",
        model="deterministic_tactical_synthesizer",
        input=prompt[:1200],
        metadata={"team_a": team_a.team_name, "team_b": team_b.team_name, "tactical_frames": tactical_frames},
    ) as span:
        span.update(output=fallback_report[:600])
    flush_traces()
    return fallback_report, "deterministic_tactical_synthesizer"
