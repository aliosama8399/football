"""
Football RAG System
====================
Hybrid Knowledge Graph + Vector retrieval with provider-based architecture.

Quick start:
    from rag import FootballRAGSystem

    rag    = FootballRAGSystem()                          # reads llm_config.yaml
    rag_g  = FootballRAGSystem(llm="gemini")              # switch to Gemini
    rag_pg = FootballRAGSystem(kg="postgres", llm="ollama")  # PostgreSQL + Ollama

    answer = rag.query("How does Arsenal attack?")
    answer = rag.predict_match("Arsenal", "Chelsea")
    answer = rag.get_team_report("Liverpool")
    answer = rag.compare_teams("Barcelona", "Real Madrid")
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rag.providers import get_kg_provider, get_vector_provider
    from rag.rag_orchestrator import FootballRAGSystem

__all__ = ["FootballRAGSystem", "get_kg_provider", "get_vector_provider"]


def __getattr__(name: str) -> Any:
    if name == "FootballRAGSystem":
        from rag.rag_orchestrator import FootballRAGSystem
        return FootballRAGSystem
    if name == "get_kg_provider":
        from rag.providers import get_kg_provider
        return get_kg_provider
    if name == "get_vector_provider":
        from rag.providers import get_vector_provider
        return get_vector_provider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
