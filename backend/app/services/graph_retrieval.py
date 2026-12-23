"""Phase 3–5.3: graph-augmented chunk retrieval (vector seeds + Neo4j expansion + Qdrant hydrate)."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from app.config import settings
from app.models.graph import extract_contract_ids
from app.services.graph_store import get_graph_store, is_graph_reachable
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

_VALID_MERGE_STRATEGIES = frozenset({"append", "rrf", "diversity"})
_VALID_GRAPH_SEED_MODES = frozenset({"vector", "entity", "both"})
_RRF_K = 60

# Edges that earn full RRF graph weight (entity / cross-doc / extract provenance)
_SEMANTIC_PATH_RELS = frozenset(
    {
        "EXTRACTED_FROM",
        "IMPLEMENTS",
        "SAME_AS",
        "ADDRESSES",
        "DESCRIBES_CURRENT_STATE_OF",
        "TRACES_TO",
        "GAPS",
        "DEFINES",
        "HAS_DELIVERABLE",
        "HAS_MILESTONE",
        "PRODUCES",
        "IS_RESPONSIBLE_FOR",
        "ASSOCIATED_WITH",
        "MITIGATES",
        "REFERENCES",
        "RELATES_TO",
        "DESCRIBES",
        "IMPLIES_ASSUMPTION",
        "REQUIRES_ACCEPTANCE_OF",
        "REFERENCES_REQUIREMENT",
        "FROM_ROW",
        "RECORDED_IN",
    }
)

_PATH_TARGET_RE = re.compile(r"->\s*(.+)\s*$")
PATH_KIND_SEMANTIC = "semantic"
PATH_KIND_STRUCTURAL = "structural"

# Generic lexical seeding: content-bearing tokens from any user question
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+|[DdMm]-\d+|\d{1,3}")
_LUCENE_ESCAPE_RE = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')
_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "activities",
        "activity",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "deliverable",
        "deliverables",
        "describe",
        "do",
        "document",
        "documents",
        "does",
        "explain",
        "for",
        "from",
        "how",
        "implement",
        "implementation",
        "implements",
        "in",
        "into",
        "is",
        "it",
        "list",
        "me",
        "milestone",
        "milestones",
        "need",
        "needs",
        "of",
        "on",
        "or",
        "our",
        "please",
        "project",
        "requirement",
        "requirements",
        "scope",
        "should",
        "show",
        "solution",
        "solutions",
        "sow",
        "statement",
        "tell",
        "the",
        "this",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "work",
        "would",
    }
)


def lexical_query_terms(query: str) -> List[str]:
    """Content tokens for entity search (not tied to a specific deliverable id)."""
    seen: Set[str] = set()
    out: List[str] = []
    for raw in _QUERY_TOKEN_RE.findall(query or ""):
        tok = raw.strip()
        if not tok:
            continue
        key = tok.lower()
        if key in _QUERY_STOPWORDS or key in seen:
            continue
        seen.add(key)
        out.append(tok)
    for cid in sorted(extract_contract_ids(query or "")):
        if cid.lower() not in seen:
            seen.add(cid.lower())
            out.append(cid)
    return out


def lucene_query_from_terms(terms: List[str]) -> str:
    """OR-query for Neo4j full-text; drops Lucene-special characters."""
    parts: List[str] = []
    for t in terms:
        if not t or t.isdigit():
            continue
        escaped = _LUCENE_ESCAPE_RE.sub(r"\\\1", t)
        if escaped:
            parts.append(escaped)
    return " OR ".join(parts)


def _numeric_id_suffixes(terms: List[str]) -> List[str]:
    """Bare numbers in the question may match contract_id suffixes (D-12, M-3, …)."""
    return [t for t in terms if t.isdigit() and 1 <= len(t) <= 3]


class GraphAugmentationResult(BaseModel):
    """Merged retrieval output after optional graph expansion."""

    chunks: List[Dict[str, Any]] = Field(default_factory=list)
    added_chunk_ids: List[str] = Field(default_factory=list)
    paths_summary: List[str] = Field(default_factory=list)
    graph_context_lines: List[str] = Field(default_factory=list)
    vector_chunk_count: int = 0
    graph_added_count: int = 0
    seed_count: int = 0
    text_seed_count: int = 0
    degraded: bool = False
    degrade_reason: Optional[str] = None
    timing_ms: Dict[str, float] = Field(default_factory=dict)
    merge_strategy: str = "append"
    chunk_sources: Dict[str, str] = Field(
        default_factory=dict,
        description="chunk_id -> vector | both | graph | graph_semantic | graph_structural",
    )
    seed_mode: str = "both"


def _chunk_id_from_result(chunk: Dict[str, Any]) -> Optional[str]:
    return (chunk.get("metadata") or {}).get("chunk_id")


def _normalize_merge_strategy(value: Optional[str]) -> str:
    strategy = (value or settings.GRAPH_MERGE_STRATEGY or "append").strip().lower()
    if strategy not in _VALID_MERGE_STRATEGIES:
        logger.warning("Unknown GRAPH_MERGE_STRATEGY=%r; using append", value)
        return "append"
    return strategy


def normalize_graph_seed_mode(value: Optional[str]) -> str:
    mode = (value or "both").strip().lower()
    if mode not in _VALID_GRAPH_SEED_MODES:
        logger.warning("Unknown graph_seed_mode=%r; using both", value)
        return "both"
    return mode


def _rels_from_path(path: str) -> List[str]:
    """Parse relationship type names from a paths_summary string."""
    raw = (path or "").strip()
    if "->" not in raw:
        return []
    left = raw.rsplit("->", 1)[0]
    # Neo4j summaries look like: …-CONTAINS_CHUNK-CONTAINS_CHUNK  or  …-EXTRACTED_FROM
    left = left.lstrip(".…").lstrip("-")
    if not left:
        return []
    return [p for p in left.split("-") if p]


def _chunk_id_from_path(path: str) -> Optional[str]:
    m = _PATH_TARGET_RE.search(path or "")
    if not m:
        return None
    target = m.group(1).strip()
    if target.startswith("chunk:"):
        return target.split(":", 1)[1] or None
    return None


def classify_path_kind(path: str) -> str:
    """Return semantic if any allowlisted edge appears; else structural."""
    rels = _rels_from_path(path)
    if any(r in _SEMANTIC_PATH_RELS for r in rels):
        return PATH_KIND_SEMANTIC
    return PATH_KIND_STRUCTURAL


def path_kinds_for_chunks(
    paths_summary: List[str],
    candidate_chunk_ids: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Map chunk_id -> semantic|structural from paths_summary (fallback / tests).

    If a chunk appears on both kinds of paths, semantic wins.
    Prefer GraphNeighborhoodResult.chunk_path_kinds from the store when available.
    """
    kinds: Dict[str, str] = {}
    for path in paths_summary or []:
        cid = _chunk_id_from_path(path)
        if not cid:
            continue
        kind = classify_path_kind(path)
        prev = kinds.get(cid)
        if prev == PATH_KIND_SEMANTIC:
            continue
        kinds[cid] = kind
    return kinds


def merge_path_kinds(*kind_maps: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Merge path-kind maps; semantic wins over structural."""
    out: Dict[str, str] = {}
    for m in kind_maps:
        if not m:
            continue
        for cid, kind in m.items():
            if not cid:
                continue
            if out.get(cid) == PATH_KIND_SEMANTIC:
                continue
            out[cid] = kind
    return out


def _rrf_graph_weight(path_kind: Optional[str]) -> float:
    """Weight for the graph half of RRF based on path provenance."""
    semantic_w = float(getattr(settings, "GRAPH_RRF_SEMANTIC_WEIGHT", 1.0) or 1.0)
    structural_w = float(getattr(settings, "GRAPH_RRF_STRUCTURAL_WEIGHT", 0.25) or 0.25)
    if path_kind == PATH_KIND_STRUCTURAL:
        return structural_w
    return semantic_w


def _seed_chunk_ids(
    vector_chunks: List[Dict[str, Any]],
    project_name: str,
    *,
    seed_chunk_ids: Optional[List[str]] = None,
) -> List[str]:
    """Use current-project vector hits (or explicit override) as graph expansion seeds."""
    max_seeds = max(1, settings.GRAPH_MAX_SEEDS)
    if seed_chunk_ids is not None:
        return [cid for cid in seed_chunk_ids if cid][:max_seeds]

    pname = project_name.strip()
    seeds: List[str] = []
    for chunk in vector_chunks:
        meta = chunk.get("metadata") or {}
        cid = meta.get("chunk_id")
        if not cid:
            continue
        if pname and (meta.get("project_name") or "").strip() != pname:
            continue
        if chunk.get("is_past_project"):
            continue
        seeds.append(cid)
    return seeds[:max_seeds]


def _select_graph_chunk_ids(
    candidate_ids: List[str],
    existing_ids: Set[str],
    vector_chunks: List[Dict[str, Any]],
    budget: int,
    *,
    graph_chunk_types: Optional[Dict[str, str]] = None,
    path_kinds: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Pick up to budget new chunk IDs; prefer semantic paths, then underrepresented doc types."""
    new_ids = [cid for cid in candidate_ids if cid and cid not in existing_ids]
    if not new_ids or budget <= 0:
        return []

    kinds = path_kinds or {}
    drop_structural = getattr(settings, "GRAPH_RRF_DROP_STRUCTURAL_ONLY", False) is True
    if drop_structural:
        new_ids = [
            cid
            for cid in new_ids
            if kinds.get(cid, PATH_KIND_SEMANTIC) != PATH_KIND_STRUCTURAL
        ]
        if not new_ids:
            return []

    # Prefer semantic provenance before structural when filling the budget
    semantic_ids = [
        cid for cid in new_ids if kinds.get(cid, PATH_KIND_SEMANTIC) == PATH_KIND_SEMANTIC
    ]
    structural_ids = [
        cid for cid in new_ids if kinds.get(cid) == PATH_KIND_STRUCTURAL
    ]
    ordered_by_kind = semantic_ids + structural_ids

    if len(ordered_by_kind) <= budget:
        return ordered_by_kind[:budget]

    represented_types: Set[str] = set()
    for chunk in vector_chunks:
        dt = (chunk.get("metadata") or {}).get("document_type")
        if dt:
            represented_types.add(dt)

    types = graph_chunk_types or {}
    novel: List[str] = []
    familiar: List[str] = []
    for cid in ordered_by_kind:
        dt = types.get(cid)
        if dt and dt not in represented_types:
            novel.append(cid)
        else:
            familiar.append(cid)
    ordered = novel + familiar
    return ordered[:budget]


def format_graph_context_lines(paths_summary: List[str]) -> List[str]:
    """Human-readable relationship summaries for the RAG prompt."""
    lines: List[str] = []
    for path in paths_summary[:20]:
        text = (path or "").strip()
        if not text:
            continue
        text = text.replace("chunk:", "")
        lines.append(f"- {text}")
    return lines


def _annotate_chunk(
    chunk: Dict[str, Any],
    *,
    graph_augmented: bool = False,
) -> Dict[str, Any]:
    meta = dict(chunk.get("metadata") or {})
    if graph_augmented:
        meta["_graph_augmented"] = True
    return {
        "text": chunk.get("text", ""),
        "metadata": meta,
        "is_past_project": chunk.get("is_past_project", False),
    }


def merge_vector_and_graph_chunks(
    vector_chunks: List[Dict[str, Any]],
    graph_chunks: List[Dict[str, Any]],
    *,
    strategy: Optional[str] = None,
    path_kinds: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Merge vector and graph-hydrated chunks.

    Strategies:
    - append: vector order, then graph-only extras
    - rrf: reciprocal rank fusion of vector rank + path-weighted graph rank
    - diversity: append extras preferring underrepresented document_type first
    """
    merge_strategy = _normalize_merge_strategy(strategy)
    kinds = path_kinds or {}
    vector_ids = [_chunk_id_from_result(c) for c in vector_chunks]
    vector_id_set = {cid for cid in vector_ids if cid}
    graph_by_id: Dict[str, Dict[str, Any]] = {}
    graph_order: List[str] = []
    for chunk in graph_chunks:
        cid = _chunk_id_from_result(chunk)
        if not cid or cid in graph_by_id:
            continue
        graph_by_id[cid] = chunk
        graph_order.append(cid)

    sources: Dict[str, str] = {}
    for cid in vector_id_set:
        sources[cid] = "both" if cid in graph_by_id else "vector"
    for cid in graph_order:
        if cid in sources:
            continue
        kind = kinds.get(cid)
        if kind == PATH_KIND_STRUCTURAL:
            sources[cid] = "graph_structural"
        elif kind == PATH_KIND_SEMANTIC:
            sources[cid] = "graph_semantic"
        else:
            sources[cid] = "graph"

    if merge_strategy == "rrf":
        scores: Dict[str, float] = {}
        for rank, cid in enumerate(vector_ids):
            if not cid:
                continue
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
        for rank, cid in enumerate(graph_order):
            weight = _rrf_graph_weight(kinds.get(cid))
            scores[cid] = scores.get(cid, 0.0) + weight / (_RRF_K + rank + 1)

        vector_by_id = {
            cid: chunk
            for chunk, cid in zip(vector_chunks, vector_ids)
            if cid
        }
        ranked_ids = sorted(scores.keys(), key=lambda c: (-scores[c], c))
        merged: List[Dict[str, Any]] = []
        for cid in ranked_ids:
            if cid in vector_by_id:
                merged.append(_annotate_chunk(vector_by_id[cid]))
            elif cid in graph_by_id:
                merged.append(_annotate_chunk(graph_by_id[cid], graph_augmented=True))
        return merged, sources

    # append and diversity both keep vector order first
    merged = [_annotate_chunk(c) for c in vector_chunks]
    seen: Set[str] = set(vector_id_set)

    extras = [cid for cid in graph_order if cid not in seen]
    if merge_strategy == "diversity" and extras:
        represented: Set[str] = set()
        for chunk in vector_chunks:
            dt = (chunk.get("metadata") or {}).get("document_type")
            if dt:
                represented.add(dt)
        novel: List[str] = []
        familiar: List[str] = []
        for cid in extras:
            dt = (graph_by_id[cid].get("metadata") or {}).get("document_type")
            if dt and dt not in represented:
                novel.append(cid)
                represented.add(dt)
            else:
                familiar.append(cid)
        extras = novel + familiar

    for cid in extras:
        merged.append(_annotate_chunk(graph_by_id[cid], graph_augmented=True))
        seen.add(cid)

    return merged, sources


def _vector_only_result(
    vector_chunks: List[Dict[str, Any]],
    *,
    degraded: bool = False,
    degrade_reason: Optional[str] = None,
    timing_ms: Optional[Dict[str, float]] = None,
    paths_summary: Optional[List[str]] = None,
    merge_strategy: Optional[str] = None,
    seed_mode: str = "both",
) -> GraphAugmentationResult:
    paths = paths_summary or []
    lines = format_graph_context_lines(paths)
    strategy = _normalize_merge_strategy(merge_strategy)
    sources = {
        cid: "vector"
        for cid in (_chunk_id_from_result(c) for c in vector_chunks)
        if cid
    }
    return GraphAugmentationResult(
        chunks=list(vector_chunks),
        paths_summary=paths[:20],
        graph_context_lines=lines,
        vector_chunk_count=len(vector_chunks),
        graph_added_count=0,
        degraded=degraded,
        degrade_reason=degrade_reason,
        timing_ms=timing_ms or {},
        merge_strategy=strategy,
        chunk_sources=sources,
        seed_mode=seed_mode,
    )


async def _neighborhood_per_seed(
    store: Any,
    seeds: List[str],
    *,
    depth: int,
    limit: int,
    project_name: str,
    relationship_types: Optional[List[str]] = None,
) -> Any:
    """Expand each seed with a per-seed degree cap, then merge neighborhood results."""
    from app.services.graph_store import GraphNeighborhoodResult

    per_seed_limit = max(1, min(limit, settings.GRAPH_MAX_DEGREE_PER_SEED))
    merged_chunk_ids: List[str] = []
    merged_node_ids: List[str] = []
    merged_paths: List[str] = []
    merged_kinds: Dict[str, str] = {}
    seen_chunks: Set[str] = set()
    seen_nodes: Set[str] = set()

    for sid in seeds:
        part = await store.neighborhood(
            [sid],
            depth=depth,
            limit=per_seed_limit,
            project_name=project_name,
            relationship_types=relationship_types,
        )
        for cid in part.chunk_ids:
            if cid not in seen_chunks:
                seen_chunks.add(cid)
                merged_chunk_ids.append(cid)
        for nid in part.node_ids:
            if nid not in seen_nodes:
                seen_nodes.add(nid)
                merged_node_ids.append(nid)
        for path in part.paths_summary:
            if path not in merged_paths:
                merged_paths.append(path)
        merged_kinds = merge_path_kinds(merged_kinds, getattr(part, "chunk_path_kinds", None))

    return GraphNeighborhoodResult(
        chunk_ids=merged_chunk_ids[:limit],
        node_ids=merged_node_ids[:limit],
        paths_summary=merged_paths[:20],
        chunk_path_kinds=merged_kinds,
    )


def _cross_link_relationship_types() -> Optional[List[str]]:
    """Bridge + whitelist when GRAPH_CROSS_LINK_ENABLED; else unrestricted (None)."""
    if settings.GRAPH_CROSS_LINK_ENABLED is not True:
        return None
    # Need EXTRACTED_FROM to hop chunk ↔ entity ↔ chunk across docs.
    # Omit CONTAINS_CHUNK so Document siblings do not fill the neighborhood LIMIT.
    bridge = {"EXTRACTED_FROM"}
    raw = (settings.GRAPH_CROSS_LINK_EDGE_WHITELIST or "").strip()
    if not isinstance(raw, str):
        raw = ""
    whitelist = {p.strip() for p in raw.split(",") if p.strip()}
    return sorted(bridge | whitelist)


async def _entity_seed_chunk_candidates(
    store: Any,
    query: str,
    *,
    project_name: str,
    timing_ms: Dict[str, float],
) -> Tuple[List[str], List[str], int, Dict[str, str]]:
    """
    Find graph entities from the question (labels / ids / keywords), then chunks.

    Runs for any query — not a special-case for one deliverable number.
    """
    q = (query or "").strip()
    if not q:
        return [], [], 0, {}

    terms = lexical_query_terms(q)
    lucene = lucene_query_from_terms(terms)
    # 3+ letter tokens match labels (UAT, lab, core, billing, …) — not a single id pattern.
    label_terms = [t for t in terms if len(t) >= 3 and not t.isdigit()]
    contract_ids = sorted(extract_contract_ids(q))
    id_suffixes = _numeric_id_suffixes(terms)

    t0 = time.perf_counter()
    try:
        text_limit = max(1, settings.GRAPH_TEXT_SEARCH_SEED_LIMIT)
        find_fn = getattr(store, "find_seed_nodes", None)
        if callable(find_fn):
            text_result = await find_fn(
                project_name=project_name,
                lucene_query=lucene if settings.GRAPH_TEXT_SEARCH_SEED_ENABLED else "",
                label_terms=label_terms,
                contract_ids=contract_ids,
                id_suffixes=id_suffixes,
                limit=text_limit,
            )
        else:
            # Older store mocks / protocol: lucene only
            if not settings.GRAPH_TEXT_SEARCH_SEED_ENABLED:
                timing_ms["text_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return [], [], 0, {}
            text_result = await store.text_search_seed(
                lucene or q,
                text_limit,
                project_name=project_name,
            )
        timing_ms["text_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception as exc:
        timing_ms["text_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        logger.warning("Graph entity seed search failed: %s", exc)
        return [], [], 0, {}

    raw_ids = getattr(text_result, "node_ids", None)
    if not isinstance(raw_ids, (list, tuple)):
        return [], [], 0, {}
    node_ids = [nid for nid in raw_ids if isinstance(nid, str) and nid]
    if not node_ids:
        return [], [], 0, {}

    t1 = time.perf_counter()
    try:
        linked = await store.chunks_linked_to_nodes(
            node_ids,
            project_name=project_name,
            limit=settings.GRAPH_NEIGHBORHOOD_DEFAULT_LIMIT,
        )
        timing_ms["text_link_ms"] = round((time.perf_counter() - t1) * 1000, 2)
    except Exception as exc:
        timing_ms["text_link_ms"] = round((time.perf_counter() - t1) * 1000, 2)
        logger.warning("Graph chunks_linked_to_nodes failed: %s", exc)
        return [], [], len(node_ids), {}

    kinds = dict(getattr(linked, "chunk_path_kinds", None) or {})
    for cid in linked.chunk_ids or []:
        if cid not in kinds:
            kinds[cid] = PATH_KIND_SEMANTIC

    return (
        list(linked.chunk_ids or []),
        list(linked.paths_summary or []),
        len(node_ids),
        kinds,
    )


async def augment_chunks_with_graph(
    vector_chunks: List[Dict[str, Any]],
    *,
    project_name: str,
    query: str = "",
    seed_chunk_ids: Optional[List[str]] = None,
    extra_budget: Optional[int] = None,
    depth: Optional[int] = None,
    neighborhood_limit: Optional[int] = None,
    merge_strategy: Optional[str] = None,
    seed_mode: Optional[str] = None,
) -> GraphAugmentationResult:
    """
    Expand vector hits via Neo4j neighborhood (and optional entity-token seeds),
    fetch extra chunks from Qdrant, merge.

    seed_mode: vector = Qdrant hits only; entity = graph nodes from question tokens;
    both = entity-linked chunks first, then vector hits.

    Degrades to vector-only when graph is disabled, Neo4j unreachable, seeds are empty,
    or graph work times out / fails.
    """
    t_total = time.perf_counter()
    vector_count = len(vector_chunks)
    strategy = _normalize_merge_strategy(merge_strategy)
    seed_mode = normalize_graph_seed_mode(seed_mode)
    use_entity_seeds = seed_mode in ("entity", "both")
    use_vector_seeds = seed_mode in ("vector", "both")

    if not project_name.strip():
        return _vector_only_result(
            vector_chunks, merge_strategy=strategy, seed_mode=seed_mode
        )

    if not settings.GRAPH_ENABLED:
        return _vector_only_result(
            vector_chunks,
            degraded=True,
            degrade_reason="graph_disabled",
            merge_strategy=strategy,
            seed_mode=seed_mode,
        )

    if not await is_graph_reachable():
        logger.warning(
            "Graph augmentation skipped: Neo4j unreachable for project %r",
            project_name,
        )
        return _vector_only_result(
            vector_chunks,
            degraded=True,
            degrade_reason="neo4j_unreachable",
            timing_ms={"total_ms": round((time.perf_counter() - t_total) * 1000, 2)},
            merge_strategy=strategy,
            seed_mode=seed_mode,
        )

    vector_seeds = _seed_chunk_ids(vector_chunks, project_name, seed_chunk_ids=seed_chunk_ids)
    budget = extra_budget if extra_budget is not None else settings.GRAPH_RETRIEVAL_EXTRA_BUDGET
    depth = depth if depth is not None else settings.GRAPH_NEIGHBORHOOD_DEFAULT_DEPTH
    if (
        settings.GRAPH_CROSS_LINK_ENABLED is True
        and isinstance(depth, int)
        and isinstance(settings.GRAPH_CROSS_LINK_MAX_DEPTH, int)
        and depth == settings.GRAPH_NEIGHBORHOOD_DEFAULT_DEPTH
    ):
        depth = max(depth, settings.GRAPH_CROSS_LINK_MAX_DEPTH)
    limit = neighborhood_limit if neighborhood_limit is not None else settings.GRAPH_NEIGHBORHOOD_DEFAULT_LIMIT
    timeout = settings.GRAPH_QUERY_TIMEOUT_SECONDS
    pname = project_name.strip()
    relationship_types = _cross_link_relationship_types()

    existing_ids: Set[str] = set()
    for c in vector_chunks:
        cid = _chunk_id_from_result(c)
        if cid:
            existing_ids.add(cid)

    timing_ms: Dict[str, float] = {}
    text_seed_count = 0
    all_candidate_ids: List[str] = []
    all_paths: List[str] = []
    collected_kinds: Dict[str, str] = {}
    seen_candidates: Set[str] = set()
    seen_paths: Set[str] = set()
    seeds: List[str] = []

    def _absorb_chunk_ids(ids: List[str]) -> None:
        for cid in ids:
            if cid and cid not in seen_candidates:
                seen_candidates.add(cid)
                all_candidate_ids.append(cid)

    def _absorb_paths(paths: List[str]) -> None:
        for path in paths:
            if path and path not in seen_paths:
                seen_paths.add(path)
                all_paths.append(path)

    try:
        store = await get_graph_store()

        text_chunks: List[str] = []
        if use_entity_seeds:
            text_chunks, text_paths, text_seed_count, text_kinds = await asyncio.wait_for(
                _entity_seed_chunk_candidates(
                    store,
                    query,
                    project_name=pname,
                    timing_ms=timing_ms,
                ),
                timeout=timeout,
            )
            _absorb_chunk_ids(text_chunks)
            _absorb_paths(text_paths)
            collected_kinds = merge_path_kinds(collected_kinds, text_kinds)

        max_seeds = max(1, settings.GRAPH_MAX_SEEDS)
        seed_seen: Set[str] = set()
        combined_seeds: List[str] = []
        seed_order: List[str] = []
        if use_entity_seeds:
            seed_order.extend(text_chunks)
        if use_vector_seeds:
            seed_order.extend(vector_seeds)
        for cid in seed_order:
            if cid and cid not in seed_seen:
                seed_seen.add(cid)
                combined_seeds.append(cid)
        seeds = combined_seeds[:max_seeds]

        if seeds:
            t_neighborhood = time.perf_counter()
            neighborhood = await asyncio.wait_for(
                _neighborhood_per_seed(
                    store,
                    seeds,
                    depth=depth,
                    limit=limit,
                    project_name=pname,
                    relationship_types=relationship_types,
                ),
                timeout=timeout,
            )
            timing_ms["neighborhood_ms"] = round((time.perf_counter() - t_neighborhood) * 1000, 2)
            _absorb_chunk_ids(neighborhood.chunk_ids)
            _absorb_paths(neighborhood.paths_summary)
            collected_kinds = merge_path_kinds(
                collected_kinds,
                getattr(neighborhood, "chunk_path_kinds", None),
            )
    except asyncio.TimeoutError:
        logger.warning(
            "Graph expansion timed out after %.1fs for project %r (seeds=%d text_seeds=%d)",
            timeout,
            project_name,
            len(seeds),
            text_seed_count,
        )
        timing_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
        return _vector_only_result(
            vector_chunks,
            degraded=True,
            degrade_reason="graph_query_timeout",
            timing_ms=timing_ms,
            merge_strategy=strategy,
            seed_mode=seed_mode,
        )
    except Exception as exc:
        logger.warning(
            "Graph neighborhood expansion failed for project %r: %s",
            project_name,
            exc,
        )
        timing_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
        return _vector_only_result(
            vector_chunks,
            degraded=True,
            degrade_reason="graph_neighborhood_error",
            timing_ms=timing_ms,
            merge_strategy=strategy,
            seed_mode=seed_mode,
        )

    if not seeds and text_seed_count == 0 and not all_candidate_ids:
        return _vector_only_result(
            vector_chunks, merge_strategy=strategy, seed_mode=seed_mode
        )

    path_kinds = merge_path_kinds(
        collected_kinds,
        path_kinds_for_chunks(all_paths, all_candidate_ids),
    )
    # Graph candidates with no path evidence are treated as structural (sibling-like)
    # so soft demote / hard drop apply; vector-only IDs are not in all_candidate_ids extras.
    for cid in all_candidate_ids:
        if cid not in existing_ids and cid not in path_kinds:
            path_kinds[cid] = PATH_KIND_STRUCTURAL
    selected_ids = _select_graph_chunk_ids(
        all_candidate_ids,
        existing_ids,
        vector_chunks,
        max(0, budget),
        path_kinds=path_kinds,
    )
    if not selected_ids:
        lines = format_graph_context_lines(all_paths)
        timing_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
        sources = {
            cid: "vector"
            for cid in (_chunk_id_from_result(c) for c in vector_chunks)
            if cid
        }
        return GraphAugmentationResult(
            chunks=list(vector_chunks),
            paths_summary=all_paths[:20],
            graph_context_lines=lines,
            vector_chunk_count=vector_count,
            graph_added_count=0,
            seed_count=len(seeds),
            text_seed_count=text_seed_count,
            timing_ms=timing_ms,
            merge_strategy=strategy,
            chunk_sources=sources,
            seed_mode=seed_mode,
        )

    try:
        vector_store = await get_vector_store()
        t_hydrate = time.perf_counter()
        graph_chunks = await vector_store.get_chunks_by_ids(selected_ids)
        timing_ms["hydrate_ms"] = round((time.perf_counter() - t_hydrate) * 1000, 2)
    except Exception as exc:
        logger.warning("Failed to fetch graph-expanded chunks from Qdrant: %s", exc)
        lines = format_graph_context_lines(all_paths)
        timing_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
        return GraphAugmentationResult(
            chunks=list(vector_chunks),
            paths_summary=all_paths[:20],
            graph_context_lines=lines,
            vector_chunk_count=vector_count,
            graph_added_count=0,
            seed_count=len(seeds),
            text_seed_count=text_seed_count,
            degraded=True,
            degrade_reason="qdrant_hydrate_error",
            timing_ms=timing_ms,
            merge_strategy=strategy,
            seed_mode=seed_mode,
        )

    # Preserve selection order (semantic-first) as graph_order for RRF ranks
    by_id = {_chunk_id_from_result(c): c for c in graph_chunks if _chunk_id_from_result(c)}
    ordered_graph_chunks = [by_id[cid] for cid in selected_ids if cid in by_id]

    merged, sources = merge_vector_and_graph_chunks(
        vector_chunks,
        ordered_graph_chunks,
        strategy=strategy,
        path_kinds=path_kinds,
    )
    added = [
        cid for cid in selected_ids
        if cid not in existing_ids and cid in by_id
    ]
    lines = format_graph_context_lines(all_paths)
    timing_ms["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)

    logger.info(
        "Graph augmentation project=%r query_len=%d seeds=%d text_seeds=%d vector=%d "
        "added=%d strategy=%s path_kinds=%s degraded=false timing_ms=%s",
        project_name,
        len(query or ""),
        len(seeds),
        text_seed_count,
        vector_count,
        len(added),
        strategy,
        {k: path_kinds.get(k) for k in added},
        timing_ms,
    )
    return GraphAugmentationResult(
        chunks=merged,
        added_chunk_ids=added,
        paths_summary=all_paths[:20],
        graph_context_lines=lines,
        vector_chunk_count=vector_count,
        graph_added_count=len(added),
        seed_count=len(seeds),
        text_seed_count=text_seed_count,
        timing_ms=timing_ms,
        merge_strategy=strategy,
        chunk_sources=sources,
        seed_mode=seed_mode,
    )
