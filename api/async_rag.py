from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from rag.rag_orchestrator import FootballRAGSystem


class AsyncRAGWrapper:
    """
    Asynchronous wrapper for FootballRAGSystem.
    Offloads blocking CPU-intensive and I/O-bound (sync psycopg2 / GNN loading / FAISS searches)
    RAG system operations to a ThreadPoolExecutor, ensuring the FastAPI event loop remains unblocked.
    """
    def __init__(self, rag_system: FootballRAGSystem):
        self.rag = rag_system
        self._executor = ThreadPoolExecutor(max_workers=4)

    async def query(self, question: str) -> str:
        """Asynchronously execute a general RAG query."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.rag.query, question)

    async def predict_match(
        self,
        home_team: str,
        away_team: str,
        as_of: Optional[str] = None,
        gnn_prediction: Optional[dict] = None,
    ) -> str:
        """
        Asynchronously execute the match prediction pipeline (GNN + LLM analysis).
        Accepts optional pre-computed `gnn_prediction` to prevent redundant GNN inference.
        """
        loop = asyncio.get_running_loop()
        fn = partial(
            self.rag.predict_match,
            home_team,
            away_team,
            as_of=as_of,
            gnn_prediction=gnn_prediction,
        )
        return await loop.run_in_executor(self._executor, fn)

    async def get_team_report(self, team_name: str) -> str:
        """Asynchronously generate a comprehensive team tactical report."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.rag.get_team_report, team_name)

    async def compare_teams(self, team_a: str, team_b: str) -> str:
        """Asynchronously run detailed comparison analysis between two teams."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.rag.compare_teams, team_a, team_b)

    async def predict_structured(self, home_team: str, away_team: str) -> Optional[dict]:
        """Asynchronously run GNN (Expert 1) prediction returning structured outcome & probabilities."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.rag.predict_structured, home_team, away_team)

    async def predict_live_match(self, home_team: str, away_team: str, live_context: dict) -> str:
        """Asynchronously run the live in-match prediction narrative (GNN prior + live state + LLM)."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self.rag.predict_live_match, home_team, away_team, live_context
        )

    async def get_team_profile(self, team_name: str) -> Optional[dict]:
        """Asynchronously fetch a team profile (season averages) from the KG provider."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.rag.kg.get_team_profile, team_name)

    async def generate_direct(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        teams: Optional[List[str]] = None,
        include_kg: bool = False,
    ) -> dict:
        """Asynchronously invoke the fine-tuned SLM directly for simulator/dossier generation."""
        loop = asyncio.get_running_loop()
        fn = partial(
            self.rag.generate_direct,
            prompt,
            system_prompt=system_prompt,
            teams=teams,
            include_kg=include_kg,
        )
        return await loop.run_in_executor(self._executor, fn)

    def get_available_teams(self) -> List[str]:
        """Fetch available team list (runs fast in-memory, no offloading needed)."""
        return self.rag.get_available_teams()
