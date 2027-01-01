"""Phase 6.2: analyze status reports, novelty gate, promote approved candidates."""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from app.agents.risk_agent import (
    milestone_completed,
    milestone_name,
    milestone_not_started,
    run_risk_identification,
)
from app.config import settings
from app.models.document import DocumentType
from app.models.graph import (
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeType,
    graph_id_document,
    graph_id_project,
    graph_id_risk_candidate,
)
from app.models.risk_agent import (
    AnalyzeResponse,
    ApproveCandidateRequest,
    PromoteResult,
    RiskCandidateDraft,
    RiskCandidateRecord,
    ScopeImpact,
)
from app.services.agent_memory import get_agent_memory, memory_session_id
from app.services.graph_store import get_graph_store
from app.services.risk_candidate_store import RiskCandidateStore
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)

_RISK_LINE = re.compile(r"risk\s*#?\s*\d+", re.IGNORECASE)
# Status-report sections that already list identified issues/risks/escalations
_IN_DECK_ISSUE_SECTION = re.compile(
    r"(issues?|risks?|escalations?|mitigation\s+strateg)",
    re.IGNORECASE,
)
_GO_LIVE = re.compile(r"\bgo[\s-]?live\b", re.IGNORECASE)
# "Issue #2" or "CR#1" in a milestone's Comments is not milestone 2 or 1
_NOT_A_MILESTONE_REF = re.compile(
    r"\b(?:issue|risk|decision|action|item|escalation|cr|change\s+request)s?\s*#\s*\d+", re.IGNORECASE
)
# Too common in milestone names to identify one
_MILESTONE_FILLER = {"complete", "completed", "and", "for", "of", "the", "to", "with"}
_embedding: Any = None  # EmbeddingService, lazy — avoids model load on import
_store = RiskCandidateStore()


def _get_embedding():
    """Lazy EmbeddingService so novelty helpers/tests can import without loading the model."""
    global _embedding
    if _embedding is None:
        from app.services.embeddings import EmbeddingService

        _embedding = EmbeddingService()
    return _embedding


def is_in_deck_issue_section(section: Optional[str]) -> bool:
    """True when chunk section looks like Issues / Risks / Escalations / mitigations."""
    if not section or not str(section).strip():
        return False
    return bool(_IN_DECK_ISSUE_SECTION.search(str(section)))


def chunk_looks_like_stated_risk(chunk: Dict[str, Any]) -> bool:
    """Heuristic: section heading or text already frames this as an issue/risk."""
    meta = chunk.get("metadata") or {}
    if is_in_deck_issue_section(meta.get("section")):
        return True
    text = (chunk.get("text") or "").strip()
    if _RISK_LINE.search(text):
        return True
    return False


def similarity_from_distance(distance: Optional[float]) -> float:
    dist = float(distance if distance is not None else 1.0)
    return 1.0 - dist


async def analyze_document(*, project_name: str, document_id: str) -> AnalyzeResponse:
    if not settings.RISK_AGENT_ENABLED:
        return AnalyzeResponse(
            project_name=project_name,
            document_id=document_id,
            staged=0,
            suppressed_duplicates=0,
            message="RISK_AGENT_ENABLED is false",
        )

    vector_store = await get_vector_store()
    chunks = await vector_store.get_document_chunks(document_id)
    if not chunks:
        return AnalyzeResponse(
            project_name=project_name,
            document_id=document_id,
            staged=0,
            suppressed_duplicates=0,
            message="No chunks found for document",
        )

    # Restrict to status-report chunks when typed
    typed = [
        c
        for c in chunks
        if (c.get("metadata") or {}).get("document_type") in (None, "status report")
        or (c.get("document_type") in (None, "status report"))
    ]
    use_chunks = typed or chunks

    reporting_period = None
    for c in use_chunks:
        meta = c.get("metadata") or {}
        reporting_period = meta.get("reporting_period") or reporting_period

    tool_context = await _build_tool_context(project_name, use_chunks)
    memory = await get_agent_memory()
    session_id = memory_session_id(project_name)
    await memory.add_run_message(
        session_id,
        "user",
        f"Analyze status report document_id={document_id} period={reporting_period}",
    )

    proposal = await run_risk_identification(
        project_name=project_name,
        reporting_period=reporting_period,
        claim_chunks=use_chunks,
        tool_context=tool_context,
    )

    staged: List[RiskCandidateRecord] = []
    suppressed = 0
    for draft in proposal.candidates:
        if not (draft.description or "").strip():
            continue
        # Skip pure explicit Risk #N duplicates as new register rows
        if draft.discovery_source == "explicit" and _RISK_LINE.search(draft.description):
            # Still allow if clearly framed as new unlabeled issue; default skip
            if draft.confidence < 0.9:
                suppressed += 1
                continue

        dup_id = _blocked_by_evidence(draft, use_chunks)
        is_dup = dup_id is not None
        if not is_dup:
            is_dup, dup_id = await _novelty_check(
                project_name, draft, status_report_chunks=use_chunks
            )
        if is_dup:
            logger.info("Suppressed risk candidate (%s): %s", dup_id, draft.description[:120])
            suppressed += 1
            _store.insert_pending(
                project_name=project_name,
                source_document_id=document_id,
                draft=draft,
                duplicate_of_risk_id=dup_id,
                status="rejected",
            )
            continue

        rec = _store.insert_pending(
            project_name=project_name,
            source_document_id=document_id,
            draft=draft,
        )
        staged.append(rec)

    await memory.add_run_message(
        session_id,
        "assistant",
        f"Staged {len(staged)} candidates; suppressed {suppressed}",
    )

    return AnalyzeResponse(
        project_name=project_name,
        document_id=document_id,
        staged=len(staged),
        suppressed_duplicates=suppressed,
        candidates=staged,
        message=f"Staged {len(staged)} new risk candidate(s)",
    )


async def _build_tool_context(project_name: str, chunks: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    # Surface in-deck Issues/Risks/Escalations so the LLM does not re-propose them
    stated = [c for c in chunks if chunk_looks_like_stated_risk(c)]
    if stated:
        parts.append("## Already stated on this status report (do NOT propose as new)")
        for c in stated[:20]:
            meta = c.get("metadata") or {}
            sec = meta.get("section") or ""
            parts.append(f"- [{sec}] {(c.get('text') or '')[:350]}")

    # Sample register hits for risk-like and milestone-like claims
    texts = []
    for c in chunks:
        t = (c.get("text") or "").strip()
        if not t:
            continue
        if _RISK_LINE.search(t) or "milestone" in t.lower() or c.get("metadata", {}).get("block_type") == "table_row":
            texts.append(t[:400])
        if len(texts) >= 12:
            break

    vector_store = await get_vector_store()
    for t in texts[:8]:
        try:
            emb = _get_embedding().generate_embeddings([t])[0].tolist()
            hits = await vector_store.search(
                query_embedding=emb,
                top_k=3,
                project_name=project_name,
                document_type=DocumentType.RISK_REGISTER,
            )
            for h in hits:
                sim = h.get("score", h.get("distance"))
                parts.append(
                    f"REGISTER_HIT score={sim}: {(h.get('text') or '')[:200]}"
                )
        except Exception as exc:
            logger.debug("register search skipped: %s", exc)

    # Graph scope seeds from concatenated claim tokens
    try:
        from app.services.graph_retrieval import lexical_query_terms, lucene_query_from_terms

        blob = " ".join((c.get("text") or "")[:120] for c in chunks[:20])
        terms = lexical_query_terms(blob)
        lucene = lucene_query_from_terms(terms[:12])
        store = await get_graph_store()
        if hasattr(store, "find_seed_nodes") and (lucene or terms):
            seeds = await store.find_seed_nodes(
                project_name=project_name,
                lucene_query=lucene or "",
                label_terms=terms[:10],
                contract_ids=[],
                id_suffixes=[],
                limit=15,
            )
            for nid in (seeds.node_ids if seeds else [])[:15]:
                parts.append(f"SCOPE_SEED id={nid}")
                addressing = await _list_risks_addressing(str(nid), project_name)
                for a in addressing[:5]:
                    parts.append(f"  ADDRESSED_BY {a}")
    except Exception as exc:
        logger.debug("scope seed context skipped: %s", exc)

    memory = await get_agent_memory()
    recalled = await memory.recall(
        "rejected risk candidates",
        session_id=memory_session_id(project_name),
    )
    if recalled:
        parts.append(f"MEMORY:\n{recalled[:1500]}")

    return "\n".join(parts) if parts else "(no tool context)"


async def _list_risks_addressing(node_id: str, project_name: str) -> List[str]:
    store = await get_graph_store()
    if not hasattr(store, "_driver") or store._driver is None:  # type: ignore[attr-defined]
        return []
    cypher = """
    MATCH (r:Risk)-[e:ADDRESSES]->(t)
    WHERE t.node_id = $nid AND coalesce(r.project_name, e.project_name) = $project
    RETURN r.node_id AS rid, r.label AS label
    LIMIT 20
    """
    out: List[str] = []
    driver = getattr(store, "_driver", None)
    if driver is None:
        return []
    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            result = await session.run(cypher, nid=node_id, project=project_name)
            async for rec in result:
                out.append(f"{rec.get('rid')}:{rec.get('label')}")
    except Exception as exc:
        logger.debug("list_risks_addressing failed: %s", exc)
    return out


def _names_milestone(description: str, name: str) -> bool:
    """True when the description contains most of the milestone name's words."""

    def words(text: str) -> set:
        return set(re.findall(r"[a-z0-9]+", text.lower())) - _MILESTONE_FILLER

    wanted = words(name)
    return bool(wanted) and len(wanted & words(description)) / len(wanted) >= 0.6


def _has_live_dependency(chunk: Dict[str, Any], chunks: List[Dict[str, Any]]) -> bool:
    """
    True when the milestone's Comments point to an open Yellow or Red milestone.

    Direct dependencies only: following the chain would link most planned milestones
    to the same delay and flag it once per milestone.
    """
    comments = _NOT_A_MILESTONE_REF.sub("", str((chunk.get("metadata") or {}).get("Comments") or ""))
    wanted = set(re.findall(r"#\s*(\d+)", comments))
    return any(
        str((c.get("metadata") or {}).get("#") or "").strip() in wanted
        and (c.get("metadata") or {}).get("Color") in ("Yellow", "Red")
        and not milestone_completed(c)
        for c in chunks
        if milestone_name(c)
    )


def _blocked_by_evidence(
    draft: RiskCandidateDraft, chunks: List[Dict[str, Any]]
) -> Optional[str]:
    """
    Reason to suppress a candidate based on the claims it cites, else None.

    Blocks candidates that cite an issue/risk already listed on the deck, or whose
    only evidence is completed or not-started milestones. The go-live row is the thing
    at risk, so it doesn't rescue a candidate that has no other live evidence. A
    not-started milestone that depends directly on a Yellow or Red one is live evidence.

    The model sometimes cites the wrong row, so the milestone check applies only when
    the description names a cited milestone. Otherwise the candidate stays for review.
    """
    by_id = {(c.get("metadata") or {}).get("chunk_id"): c for c in chunks}
    cited = [(cid, by_id[cid]) for cid in draft.source_chunk_ids if cid in by_id]
    for cid, chunk in cited:
        if is_in_deck_issue_section((chunk.get("metadata") or {}).get("section")):
            return f"status-report:{cid}"
    evidence = [(cid, c) for cid, c in cited if not _GO_LIVE.search(milestone_name(c) or "")] or cited
    if not all(
        milestone_completed(c) or (milestone_not_started(c) and not _has_live_dependency(c, chunks))
        for _, c in evidence
    ):
        return None
    for cid, chunk in evidence:
        if _names_milestone(draft.description, milestone_name(chunk) or ""):
            state = "completed" if milestone_completed(chunk) else "not-started"
            return f"{state}-milestone:{cid}"
    return None


async def _novelty_check(
    project_name: str,
    draft: RiskCandidateDraft,
    *,
    status_report_chunks: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, Optional[str]]:
    """Return (is_duplicate, matched_risk_id)."""
    thresh = float(settings.RISK_DUPLICATE_THRESHOLD)
    try:
        emb = _get_embedding().generate_embeddings([draft.description])[0].tolist()
    except Exception as exc:
        logger.warning("novelty embedding failed: %s", exc)
        emb = None

    # Same-document: already written on this status report (esp. Issues/Risks/Escalations)
    if emb is not None and status_report_chunks:
        same_doc = await _same_document_duplicate(emb, draft, status_report_chunks, thresh)
        if same_doc:
            return True, same_doc

    if emb is not None:
        try:
            vector_store = await get_vector_store()
            hits = await vector_store.search(
                query_embedding=emb,
                top_k=5,
                project_name=project_name,
                document_type=DocumentType.RISK_REGISTER,
            )
            for h in hits:
                score = similarity_from_distance(h.get("distance"))
                if score >= thresh:
                    meta = h.get("metadata") or {}
                    rid = (
                        meta.get("risk_node_id")
                        or meta.get("chunk_id")
                        or meta.get("document_id")
                    )
                    return True, str(rid) if rid else "register-match"
        except Exception as exc:
            logger.warning("novelty register check failed: %s", exc)

    # Scope overlap: existing Risk ADDRESSES same node
    for imp in draft.impacts:
        if not imp.node_id:
            continue
        addressing = await _list_risks_addressing(imp.node_id, project_name)
        if addressing:
            return True, addressing[0].split(":", 1)[0]

    memory = await get_agent_memory()
    recalled = await memory.recall(
        draft.description[:200],
        session_id=memory_session_id(project_name),
    )
    if recalled and "REJECTED" in recalled.upper() and draft.description[:40].lower() in recalled.lower():
        return True, "memory-rejection"

    return False, None


async def _same_document_duplicate(
    draft_embedding: List[float],
    draft: RiskCandidateDraft,
    chunks: List[Dict[str, Any]],
    thresh: float,
) -> Optional[str]:
    """
    Suppress candidates that restate an issue/risk already on this deck.

    Prefers Issues/Risks/Escalations sections; also matches any highly similar claim.
    Slightly lower threshold for in-deck issue sections (easier suppress).
    """
    section_thresh = max(0.72, thresh - 0.08)
    general_thresh = thresh

    # Token overlap fast-path against stated-risk chunks (no embedding needed)
    draft_l = (draft.description or "").lower()
    draft_tokens = {t for t in re.findall(r"[a-z0-9]{4,}", draft_l)}
    for c in chunks:
        if not chunk_looks_like_stated_risk(c):
            continue
        text = (c.get("text") or "").strip()
        if not text:
            continue
        text_l = text.lower()
        # Strong lexical containment either way
        if len(draft_l) >= 40 and (draft_l[:80] in text_l or text_l[:80] in draft_l):
            meta = c.get("metadata") or {}
            return f"status-report:{meta.get('chunk_id') or 'section'}"
        other_tokens = {t for t in re.findall(r"[a-z0-9]{4,}", text_l)}
        if draft_tokens and other_tokens:
            overlap = len(draft_tokens & other_tokens) / max(
                1, min(len(draft_tokens), len(other_tokens))
            )
            if overlap >= 0.55 and is_in_deck_issue_section(
                (c.get("metadata") or {}).get("section")
            ):
                meta = c.get("metadata") or {}
                return f"status-report:{meta.get('chunk_id') or 'section'}"

    # Embedding compare vs in-deck claims (stated-risk first, then all)
    try:
        stated = [c for c in chunks if chunk_looks_like_stated_risk(c)]
        pool = (stated if stated else chunks)[:40]
        pairs = [
            (c, (c.get("text") or "").strip())
            for c in pool
            if len((c.get("text") or "").strip()) >= 20
        ]
        if not pairs:
            return None
        texts = [t for _, t in pairs]
        matrix = _get_embedding().generate_embeddings(texts)

        def _cos(a: List[float], b: List[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(y * y for y in b)) or 1.0
            return dot / (na * nb)

        best = 0.0
        best_idx = -1
        for i, row in enumerate(matrix):
            vec = row.tolist() if hasattr(row, "tolist") else list(row)
            s = _cos(draft_embedding, vec)
            if s > best:
                best = s
                best_idx = i
        if best_idx < 0:
            return None
        matched_chunk = pairs[best_idx][0]
        use_thresh = (
            section_thresh
            if chunk_looks_like_stated_risk(matched_chunk)
            else general_thresh
        )
        if best >= use_thresh:
            meta = matched_chunk.get("metadata") or {}
            return f"status-report:{meta.get('chunk_id') or best_idx}"
    except Exception as exc:
        logger.warning("same-document novelty embedding failed: %s", exc)
    return None


async def approve_candidate(
    candidate_id: str, body: Optional[ApproveCandidateRequest] = None
) -> PromoteResult:
    body = body or ApproveCandidateRequest()
    rec = _store.get(candidate_id)
    if not rec:
        raise ValueError("candidate not found")
    if rec.status != "pending":
        raise ValueError(f"candidate status is {rec.status}, expected pending")

    patch: Dict[str, Any] = {}
    if body.description is not None:
        patch["description"] = body.description
    if body.severity is not None:
        patch["severity"] = body.severity
    if body.category is not None:
        patch["category"] = body.category
    if body.owner is not None:
        patch["owner"] = body.owner
    if body.mitigation is not None:
        patch["mitigation"] = body.mitigation
    if body.impacts is not None:
        patch["impacts"] = [i.model_dump() for i in body.impacts]

    updated = _store.update_status(
        candidate_id,
        status="approved",
        reviewer_note=body.reviewer_note,
        patch=patch,
    )
    assert updated is not None
    result = await _promote_to_graph_and_qdrant(updated)

    memory = await get_agent_memory()
    impact_labels = ", ".join(
        (i.label or i.node_id or "") for i in updated.impacts if (i.label or i.node_id)
    )
    await memory.add_fact(
        f"Approved new risk {result.risk_node_id}: {updated.description}. Impacts: {impact_labels}",
        project_name=updated.project_name,
    )
    return result


async def reject_candidate(candidate_id: str, reviewer_note: str) -> RiskCandidateRecord:
    rec = _store.get(candidate_id)
    if not rec:
        raise ValueError("candidate not found")
    if rec.status != "pending":
        raise ValueError(f"candidate status is {rec.status}, expected pending")
    updated = _store.update_status(
        candidate_id, status="rejected", reviewer_note=reviewer_note
    )
    assert updated is not None
    memory = await get_agent_memory()
    await memory.record_rejection(
        updated.description, project_name=updated.project_name, note=reviewer_note
    )
    return updated


async def _promote_to_graph_and_qdrant(rec: RiskCandidateRecord) -> PromoteResult:
    risk_id = graph_id_risk_candidate(rec.candidate_id)
    project_gid = graph_id_project(rec.project_name)
    doc_gid = graph_id_document(rec.source_document_id)

    nodes = [
        GraphNode(
            node_id=risk_id,
            node_type=NodeType.RISK,
            label=(rec.description[:120] or risk_id),
            project_name=rec.project_name,
            properties={
                "candidate_id": rec.candidate_id,
                "severity": rec.severity,
                "category": rec.category,
                "owner": rec.owner,
                "mitigation": rec.mitigation,
                "discovery_source": rec.discovery_source,
                "source_document_id": rec.source_document_id,
                "description": rec.description,
            },
        )
    ]
    edges = [
        GraphEdge(
            edge_type=EdgeType.IS_PART_OF,
            source_id=risk_id,
            target_id=project_gid,
            project_name=rec.project_name,
        ),
        GraphEdge(
            edge_type=EdgeType.HAS_RISK,
            source_id=project_gid,
            target_id=risk_id,
            project_name=rec.project_name,
        ),
        GraphEdge(
            edge_type=EdgeType.RECORDED_IN,
            source_id=risk_id,
            target_id=doc_gid,
            project_name=rec.project_name,
        ),
    ]
    edges_created = 3
    for imp in rec.impacts:
        if not imp.node_id:
            continue
        et = EdgeType.GAPS if imp.edge_hint == "GAPS" else EdgeType.ADDRESSES
        edges.append(
            GraphEdge(
                edge_type=et,
                source_id=risk_id,
                target_id=imp.node_id,
                project_name=rec.project_name,
                properties={"link_method": "agent_approve", "label": imp.label},
            )
        )
        edges_created += 1

    if settings.GRAPH_ENABLED:
        try:
            store = await get_graph_store()
            # Ensure project node exists
            await store.upsert_nodes(
                [
                    GraphNode(
                        node_id=project_gid,
                        node_type=NodeType.PROJECT,
                        label=rec.project_name,
                        project_name=rec.project_name,
                    ),
                    *nodes,
                ]
            )
            await store.upsert_edges(edges)
        except Exception as exc:
            logger.warning("Graph promote failed (continuing with Qdrant): %s", exc)

    # Qdrant as risk-register shaped chunk
    point_id = None
    try:
        from app.services.chunker import Chunker

        chunker = Chunker()
        rows = [
            {
                "text": rec.description,
                "metadata": {
                    "severity": rec.severity,
                    "category": rec.category,
                    "owner": rec.owner,
                    "status": "open",
                    "risk_node_id": risk_id,
                    "candidate_id": rec.candidate_id,
                    "mitigation": rec.mitigation,
                },
            }
        ]
        chunks = chunker.chunk_excel_rows(
            rows,
            {
                "document_id": f"candidate:{rec.candidate_id}",
                "project_name": rec.project_name,
                "document_type": "risk register",
                "file_name": f"agent-candidate-{rec.candidate_id}.xlsx",
                "risk_node_id": risk_id,
            },
        )
        emb = _get_embedding().generate_embeddings([chunks[0]["text"]])
        vs = await get_vector_store()
        ids = await vs.add_documents(chunks, emb.tolist())
        point_id = ids[0] if ids else None
    except Exception as exc:
        logger.warning("Qdrant promote failed: %s", exc)

    return PromoteResult(
        candidate_id=rec.candidate_id,
        risk_node_id=risk_id,
        qdrant_point_id=str(point_id) if point_id else None,
        edges_created=edges_created,
    )


def list_candidates(
    *, project_name: Optional[str] = None, status: Optional[str] = None
) -> List[RiskCandidateRecord]:
    return _store.list(project_name=project_name, status=status)


def get_candidate(candidate_id: str) -> Optional[RiskCandidateRecord]:
    return _store.get(candidate_id)
