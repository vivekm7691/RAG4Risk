"""Phase 6.2 agent memory wrapper (neo4j-agent-memory optional)."""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Protocol, runtime_checkable

from app.config import settings

logger = logging.getLogger(__name__)


@runtime_checkable
class AgentMemoryClient(Protocol):
    async def add_run_message(self, session_id: str, role: str, content: str) -> None: ...

    async def add_fact(self, text: str, *, project_name: str) -> None: ...

    async def recall(self, query: str, *, session_id: str, limit: int = 8) -> str: ...

    async def record_rejection(self, text: str, *, project_name: str, note: str) -> None: ...


class DisabledMemoryClient:
    """No-op when AGENT_MEMORY_ENABLED is false or the library is unavailable."""

    async def add_run_message(self, session_id: str, role: str, content: str) -> None:
        return None

    async def add_fact(self, text: str, *, project_name: str) -> None:
        return None

    async def recall(self, query: str, *, session_id: str, limit: int = 8) -> str:
        return ""

    async def record_rejection(self, text: str, *, project_name: str, note: str) -> None:
        return None


class Neo4jAgentMemoryClient:
    """Thin adapter over neo4j-agent-memory MemoryClient when installed."""

    def __init__(self, client: Any):
        self._client = client

    async def add_run_message(self, session_id: str, role: str, content: str) -> None:
        try:
            st = self._client.short_term
            if hasattr(st, "add_message"):
                await _maybe_await(st.add_message(session_id=session_id, role=role, content=content))
        except Exception as exc:
            logger.warning("agent memory short_term failed: %s", exc)

    async def add_fact(self, text: str, *, project_name: str) -> None:
        try:
            lt = self._client.long_term
            if hasattr(lt, "add_fact"):
                await _maybe_await(lt.add_fact(text=text, metadata={"project_name": project_name}))
        except Exception as exc:
            logger.warning("agent memory long_term failed: %s", exc)

    async def recall(self, query: str, *, session_id: str, limit: int = 8) -> str:
        try:
            if hasattr(self._client, "get_context"):
                ctx = await _maybe_await(
                    self._client.get_context(query=query, session_id=session_id, limit=limit)
                )
                return str(ctx or "")
        except Exception as exc:
            logger.warning("agent memory recall failed: %s", exc)
        return ""

    async def record_rejection(self, text: str, *, project_name: str, note: str) -> None:
        await self.add_fact(
            f"REJECTED risk candidate for project={project_name}: {text}. Note: {note}",
            project_name=project_name,
        )


async def _maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


_memory_singleton: Optional[AgentMemoryClient] = None


def memory_session_id(project_name: str) -> str:
    return f"risk-agent:{project_name.strip()}"


async def get_agent_memory() -> AgentMemoryClient:
    global _memory_singleton
    if _memory_singleton is not None:
        return _memory_singleton

    if not settings.AGENT_MEMORY_ENABLED:
        _memory_singleton = DisabledMemoryClient()
        return _memory_singleton

    try:
        from neo4j_agent_memory import MemoryClient, MemorySettings  # type: ignore
    except Exception as exc:
        logger.warning("neo4j-agent-memory unavailable (%s); using DisabledMemoryClient", exc)
        _memory_singleton = DisabledMemoryClient()
        return _memory_singleton

    try:
        mem_settings = MemorySettings(
            backend="bolt",
            neo4j={
                "uri": settings.NEO4J_URI,
                "username": settings.NEO4J_USER,
                "password": settings.NEO4J_PASSWORD,
                "database": settings.NEO4J_DATABASE,
            },
            llm=f"ollama/{settings.OLLAMA_MODEL}",
            embedding=f"sentence-transformers/{settings.EMBEDDING_MODEL}",
        )
        client = MemoryClient(mem_settings)
        _memory_singleton = Neo4jAgentMemoryClient(client)
        logger.info("Agent memory enabled (neo4j-agent-memory)")
    except Exception as exc:
        logger.warning("Failed to init neo4j-agent-memory (%s); disabled", exc)
        _memory_singleton = DisabledMemoryClient()

    return _memory_singleton


def reset_agent_memory_for_tests() -> None:
    global _memory_singleton
    _memory_singleton = None
