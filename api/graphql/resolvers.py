import asyncio
import strawberry
from typing import List, Optional
from fastapi import HTTPException
from api.graphql.types import (TeamNode, MatchRelation, Best11Entry,
                               Best11Sub, Best11Result, Best11Season,
                               Best11H2H, KBBundle, KBAnswer, KBSource,
                               ScoutResult, ScoutCandidate, ScoutStats,
                               ScoutTransfer, VisionJobItem, VisionJobReport)
from api.graph_db import get_graph_db
from api.repositories.graph_repo import TeamGraphRepository
from data._config import resolve_default_player_season

def _get_repo() -> TeamGraphRepository:
    """Helper to resolve TeamGraphRepository inside execution context."""
    return TeamGraphRepository(get_graph_db())

def _get_kb_repo():
    """Helper to resolve the KnowledgeBase repository inside execution context."""
    from api.dependencies import get_kb_repo
    return get_kb_repo()

def _kb_sources(srcs) -> List[KBSource]:
    return [KBSource(
        ref=s.get("ref", ""), title=s.get("title", ""), text=s.get("text", ""),
        source_type=s.get("source_type", ""), team=s.get("team"),
        league=s.get("league"), season=s.get("season"), doc_id=s.get("doc_id"),
    ) for s in srcs]

def _match_relation(m: dict) -> MatchRelation:
    dt = m.get("date")
    return MatchRelation(
        date=str(dt) if dt else "",
        home_team=m.get("home_team", ""),
        away_team=m.get("away_team", ""),
        home_goals=int(m.get("home_goals", 0)),
        away_goals=int(m.get("away_goals", 0)),
        result=m.get("result", "D"),
        home_xg=float(m["home_xg"]) if m.get("home_xg") is not None else None,
        away_xg=float(m["away_xg"]) if m.get("away_xg") is not None else None,
        league=m.get("league", "Unknown"),
        season=m.get("season", "Unknown")
    )

@strawberry.type
class Query:
    @strawberry.field
    async def team_profile(self, name: str) -> Optional[TeamNode]:
        """Query tactical profile and performance averages for a team name."""
        def _fetch():
            repo = _get_repo()
            return repo.get_team_profile(name)

        profile = await asyncio.to_thread(_fetch)
        if not profile:
            return None

        return TeamNode(
            name=profile.get("name") or name,
            league=profile.get("league", "Unknown"),
            total_matches=int(profile.get("total_matches", 0)),
            win_rate=float(profile.get("win_rate", 0.0)),
            draw_rate=float(profile.get("draw_rate", 0.0)),
            loss_rate=float(profile.get("loss_rate", 0.0)),
            clean_sheet_rate=float(profile.get("clean_sheet_rate", 0.0)),
            avg_goals_home=float(profile.get("avg_goals_home", 0.0)),
            avg_goals_away=float(profile.get("avg_goals_away", 0.0)),
            avg_xg=float(profile.get("avg_xg", 0.0)),
            avg_xga=float(profile.get("avg_xga", 0.0)),
            avg_shots=float(profile.get("avg_shots", 0.0)),
            avg_shots_against=float(profile.get("avg_shots_against", 0.0)),
            avg_sot=float(profile.get("avg_sot", 0.0)),
            avg_sot_against=float(profile.get("avg_sot_against", 0.0)),
            avg_corners=float(profile.get("avg_corners", 0.0)),
            avg_fouls=float(profile.get("avg_fouls", 0.0)),
            avg_yellows=float(profile.get("avg_yellows", 0.0)),
            attack_tactic=profile.get("attack_tactic"),
            defense_tactic=profile.get("defense_tactic"),
            attack_headline=profile.get("attack_headline"),
            defense_headline=profile.get("defense_headline"),
            strengths=profile.get("strengths") or [],
            weaknesses=profile.get("weaknesses") or []
        )

    @strawberry.field
    async def head_to_head(self, team_a: str, team_b: str, limit: int = 10) -> List[MatchRelation]:
        """Query head-to-head match history between two specific teams."""
        def _fetch():
            repo = _get_repo()
            return repo.get_head_to_head(team_a, team_b, limit=limit)

        matches = await asyncio.to_thread(_fetch)
        return [_match_relation(m) for m in matches]

    @strawberry.field
    async def recent_form(self, team_name: str, limit: int = 5) -> List[MatchRelation]:
        """Query recent form matches for a team."""
        def _fetch():
            repo = _get_repo()
            return repo.get_recent_form(team_name, n=limit)

        matches = await asyncio.to_thread(_fetch)
        return [_match_relation(m) for m in matches]

    @strawberry.field
    async def matches_between(self, team_a: str, team_b: str,
                              league: Optional[str] = None,
                              season: Optional[str] = None,
                              limit: int = 10) -> List[MatchRelation]:
        """Matches between two teams, optionally scoped to one league-season
        (e.g. league='Premier_League', season='2425') — backed by the
        processed match dataset."""
        def _fetch():
            store = _get_kb_repo()
            return store.head_to_head(team_a, team_b, limit=limit,
                                      league=league, season=season)

        matches = await asyncio.to_thread(_fetch)
        return [_match_relation(m) for m in matches]

    @strawberry.field
    async def best11(self, team: str, league: str,
                     season: Optional[str] = None,
                     formation: str = "auto",
                     date: Optional[str] = None,
                     opponent: Optional[str] = None) -> Optional[Best11Result]:
        """Best XI for a team & season from team-share player ratings.

        formation: 'auto' (default) fits the strongest shape to the squad
        (4-3-3 / 4-2-3-1 / 4-4-2 / 3-5-2), or a specific formation.
        opponent: when set, ratings are blended 70/30 with the player's
        head-to-head performance against that opponent, so the XI is
        match-specific; each entry carries season and H2H stat blocks.
        league is the config league name (Premier_League, La_Liga, ...).
        date (ISO 'YYYY-MM-DD') switches to through-the-season ratings:
        per-match player stats and team totals cumulated up to that date,
        so the lineup for a specific fixture never uses future data.
        Squad fetch is cached on disk; first call for a team may scrape
        FBRef/understat, so this runs off the event loop.
        """
        from api.dependencies import get_best11_api_service
        resolved_season = season or resolve_default_player_season()
        try:
            result = await get_best11_api_service().recommend(
                team, league, resolved_season, formation, date, opponent)
        except HTTPException as e:
            return Best11Result(team=team, league_code="", season=resolved_season,
                                formation=formation, error=e.detail)
        except Exception as e:
            return Best11Result(team=team, league_code="", season=resolved_season,
                                formation=formation, error=str(e))
        return Best11Result(
            team=result.team,
            league_code=result.league_code,
            season=result.season,
            formation=result.formation,
            lineup=[Best11Entry(
                slot=e.slot, name=e.name,
                position=e.position, rating=float(e.rating),
                minutes=int(e.minutes or 0), flex=bool(e.flex),
                top_shares=e.top_shares or [],
                season=Best11Season(**e.season)
                if e.season else None,
                h2h=Best11H2H(**e.h2h) if e.h2h else None,
            ) for e in result.lineup],
            captain=result.captain,
            subs=[Best11Sub(
                slot=s.slot, out=s.out, in_=s.in_,
                rating_delta=float(s.rating_delta),
                reason=s.reason,
            ) for s in result.subs],
            bench=[{"name": b.name, "position": b.position,
                    "rating": b.rating, "minutes": b.minutes}
                   for b in result.bench],
            notes=result.notes,
            error=None,
        )

    @strawberry.field
    async def scout(self, position: str, league: str = "all",
                    season: Optional[str] = None, youth: bool = False,
                    top: int = 5,
                    team_needing: Optional[str] = None,
                    refresh: bool = False) -> ScoutResult:
        """Top-N scouting candidates to sign.

        position: GK | DF | MF | FW. league: 'all' (5 leagues) or a
        league code (E0/SP1/D1/I1/F1). youth: only players ≤ 19.
        team_needing: your team — excluded from the pool so you scout
        the competition. Stats come from API-Football (cached 24h);
        the identity pool from football-data.org squads.
        """
        from api.dependencies import get_scout_api_service
        resolved_season = season or resolve_default_player_season()
        try:
            result = await get_scout_api_service().scout(
                league, resolved_season, position, youth, top, team_needing, refresh)
        except HTTPException as e:
            return ScoutResult(season=resolved_season, position=position,
                               youth=youth, error=e.detail)
        except Exception as e:
            return ScoutResult(season=resolved_season, position=position,
                               youth=youth, error=str(e))
        return ScoutResult(
            season=result.season,
            position=result.position,
            youth=result.youth,
            leagues=result.leagues,
            pool_size=result.pool_size,
            top=result.top,
            candidates=[ScoutCandidate(
                rank=c.rank, name=c.name, team=c.team, league=c.league,
                position=c.position, age=c.age, nationality=c.nationality,
                shirt_number=c.shirt_number,
                stats=ScoutStats(**c.stats.dict()) if c.stats else None,
                transfer=ScoutTransfer(**c.transfer.dict()) if c.transfer else None,
                score=c.score,
                score_breakdown=c.score_breakdown,
            ) for c in result.candidates],
            notes=result.notes,
            error=None,
        )

    @strawberry.field
    async def league_teams(self, league: str, season: Optional[str] = None) -> List[str]:
        """Query names of all teams competing in a league, optionally filtered by season."""
        def _fetch():
            repo = _get_repo()
            return repo.get_league_teams(league, season=season)

        return await asyncio.to_thread(_fetch)

    # ── Knowledge Base ────────────────────────────────────────────────────────

    @strawberry.field
    async def kb_retrieve(self, question: str, prefer_prediction: bool = False) -> KBBundle:
        """Retrieve the KB context bundle for a question — no LLM involved."""
        def _fetch():
            return _get_kb_repo().retrieve(question, prefer_prediction=prefer_prediction)

        bundle = await asyncio.to_thread(_fetch)
        return KBBundle(
            question=bundle.question,
            intent=bundle.intent,
            teams=bundle.teams,
            league=bundle.league,
            season=bundle.season,
            facts=bundle.facts,
            tables=bundle.tables,
            vector_hits=bundle.vector_hits,
            sources=_kb_sources([s.to_json() for s in bundle.sources]),
        )

    @strawberry.field
    async def kb_ask(self, question: str, llm_provider: Optional[str] = None,
                     prefer_prediction: bool = False) -> KBAnswer:
        """Ask the KB. llm_provider=None → structured answer without any LLM."""
        def _fetch():
            return _get_kb_repo().ask(question, llm_name=llm_provider,
                                      prefer_prediction=prefer_prediction)

        answer = await asyncio.to_thread(_fetch)
        return KBAnswer(
            content=answer.content,
            provider=answer.provider,
            error=answer.error,
            sources=_kb_sources([s.to_json() for s in answer.bundle.sources]),
        )

    # ── Tactical Camera Vision ────────────────────────────────────────────────

    @strawberry.field
    async def vision_jobs(self, limit: int = 20) -> List[VisionJobItem]:
        """List recent tactical camera vision analysis jobs."""
        from api.dependencies import get_vision_api_service

        rows = await asyncio.to_thread(get_vision_api_service().list_jobs, max(1, min(100, limit)))
        return [
            VisionJobItem(
                job_id=str(r.get("job_id", "")),
                video_id=str(r.get("video_id", "")),
                status=str(r.get("status", "UNKNOWN")),
                progress_pct=int(r.get("progress_pct", 0) or 0),
                stage_name=str(r.get("stage_name", "")),
                started_at=str(r.get("started_at", "")),
                duration_s=float(r.get("duration_s", 0.0) or 0.0),
            )
            for r in rows
        ]

    @strawberry.field
    async def vision_job(self, job_id: str) -> Optional[VisionJobReport]:
        """Fetch full tactical camera vision job status and report summary."""
        from api.dependencies import get_vision_api_service

        try:
            st = await asyncio.to_thread(get_vision_api_service().get_job_status, job_id)
        except FileNotFoundError:
            return None

        res = st.result
        return VisionJobReport(
            job_id=st.job_id,
            video_id=st.video_id,
            status=st.status,
            stage_index=st.stage_index,
            stage_name=st.stage_name,
            progress_pct=st.progress_pct,
            processed_frames=st.processed_frames,
            total_frames=st.total_frames,
            current_window=st.current_window,
            total_windows=st.total_windows,
            fps_throughput=st.fps_throughput,
            detector_used=res.scene_summary.detector_used if res else None,
            slm_tactical_report=res.slm_tactical_report if res else None,
            annotated_video_url=res.annotated_video_url if res else None,
            summary=res.model_dump() if res else None,
            error=st.error,
        )
