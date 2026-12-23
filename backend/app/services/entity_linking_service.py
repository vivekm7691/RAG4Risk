"""Phase 5.2: project-level entity linking (SOW ↔ solution / SystemComponent)."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from app.config import settings
from app.models.document import DocumentType, ProjectMetadata
from app.models.graph import (
    CROSS_ARTIFACT_ONTOLOGY_VERSION,
    DELIVERABLE_ID_RE,
    MILESTONE_ID_RE,
    EdgeType,
    GraphEdge,
    GraphNode,
    NodeType,
    extract_contract_ids,
    graph_id_system_component,
    normalize_contract_id_value,
    normalize_slug,
    validate_edge_endpoints,
)
from app.services.graph_store import get_graph_store
from app.services.project_metadata import ProjectMetadataService

logger = logging.getLogger(__name__)

SOW_DOC = DocumentType.STATEMENT_OF_WORK.value
SOLUTION_DOC = DocumentType.SOLUTION_DESCRIPTION.value
RISK_REGISTER_DOC = DocumentType.RISK_REGISTER.value

# Resolution-pass edges (rewritten on each link run; extractor edges keep no link_method)
RESOLUTION_EDGE_TYPES: Tuple[EdgeType, ...] = (
    EdgeType.IMPLEMENTS,
    EdgeType.ADDRESSES,
    EdgeType.TRACES_TO,
    EdgeType.SAME_AS,
)

SOW_CANDIDATE_TYPES = (
    NodeType.DELIVERABLE.value,
    NodeType.MILESTONE.value,
    NodeType.REQUIREMENT.value,
    NodeType.ROLE.value,
)
SOLUTION_CANDIDATE_TYPES = (
    NodeType.ACTIVITY.value,
    NodeType.REQUIREMENT.value,
    NodeType.RISK.value,
    NodeType.CONTROL.value,
    NodeType.DELIVERABLE.value,
)
RISK_REGISTER_CANDIDATE_TYPES = (NodeType.RISK.value,)
# Scope nodes a register risk may ADDRESSES
RISK_SCOPE_TYPES = frozenset(
    {
        NodeType.DELIVERABLE.value,
        NodeType.MILESTONE.value,
        NodeType.REQUIREMENT.value,
        NodeType.ACTIVITY.value,
    }
)
CANONICAL_TYPES = (
    NodeType.SYSTEM_COMPONENT.value,
    NodeType.PRODUCT.value,
)

ID_MATCH_CONFIDENCE = 0.95
NAME_MATCH_CONFIDENCE = 0.90
SLUG_MATCH_CONFIDENCE = 0.88
CONTAINMENT_MATCH_CONFIDENCE = 0.85
METADATA_SAME_AS_CONFIDENCE = 0.90
_MIN_CONTAINMENT_LABEL_LEN = 8
_MIN_NAME_MATCH_LEN = 10
_SOLUTION_IMPLEMENTER_TYPES = frozenset(
    {
        NodeType.ACTIVITY.value,
        NodeType.REQUIREMENT.value,
    }
)
_GENERIC_DELIVERABLE_NAMES = frozenset(
    {
        "services and deliverables",
        "all documentation outlined in csg deliverables",
        "deliverables",
        "csg deliverables",
    }
)


@dataclass(frozen=True)
class LinkCandidate:
    node_id: str
    node_type: str
    label: str
    document_id: Optional[str] = None
    document_type: Optional[str] = None
    contract_id: Optional[str] = None


@dataclass(frozen=True)
class ProposedLink:
    edge_type: EdgeType
    source_id: str
    target_id: str
    source_type: NodeType
    target_type: NodeType
    confidence: float
    link_method: str
    evidence_text: Optional[str] = None


def candidate_contract_ids(candidate: LinkCandidate) -> Set[str]:
    """IDs from properties.contract_id plus any D-/M- tokens in the label."""
    found: Set[str] = set()
    normalized = normalize_contract_id_value(candidate.contract_id)
    if normalized:
        found.add(normalized)
    found |= extract_contract_ids(candidate.label)
    return found


def _node_type_enum(value: str) -> Optional[NodeType]:
    try:
        return NodeType(value)
    except ValueError:
        return None


def _is_sow(c: LinkCandidate) -> bool:
    return (c.document_type or "") == SOW_DOC


def _is_solution(c: LinkCandidate) -> bool:
    return (c.document_type or "") == SOLUTION_DOC


def _is_risk_register(c: LinkCandidate) -> bool:
    return (c.document_type or "") == RISK_REGISTER_DOC


def _clean_scope_label(label: str) -> str:
    """Strip leading contract ids so containment compares the name portion."""
    clean = DELIVERABLE_ID_RE.sub("", label or "")
    clean = MILESTONE_ID_RE.sub("", clean)
    return clean.strip(" :-")


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "for",
        "to",
        "in",
        "on",
        "with",
        "by",
    }
)


def pick_canonical_by_contract_id(
    candidates: List[LinkCandidate],
) -> Optional[LinkCandidate]:
    """
    Among nodes sharing a contract id, pick a canonical title when unambiguous.

    Prefers the shortest cleaned label when it is strictly shorter than the runner-up
    (name vs long description). Returns None when two competing titles remain.
    """
    unique = list({c.node_id: c for c in candidates}.values())
    if not unique:
        return None
    if len(unique) == 1:
        return unique[0]

    def _score(c: LinkCandidate) -> Tuple[int, int, str]:
        name = _clean_scope_label(c.label)
        # Prefer Deliverable slightly when mixed types
        type_rank = 0 if c.node_type == NodeType.DELIVERABLE.value else 1
        return (type_rank, len(name), name.lower())

    ranked = sorted(unique, key=_score)
    best, second = ranked[0], ranked[1]
    best_name = _clean_scope_label(best.label)
    second_name = _clean_scope_label(second.label)
    if normalize_slug(best_name) == normalize_slug(second_name):
        return best
    # Strictly shorter title → treat as canonical name vs description
    if len(best_name) + 8 <= len(second_name):
        return best
    logger.info(
        "ambiguous_canonical labels=%r / %r — skipping",
        best.label,
        second.label,
    )
    return None


def solution_cites_scope(
    solution: LinkCandidate,
    sow: LinkCandidate,
    contract_id: str,
) -> bool:
    """
    True when the solution node genuinely cites this deliverable/milestone.

    Blocks ambient D-N prefixes (e.g. 'D-1 Mediation EDRs') from linking to
    unrelated SOW titles that share the same id.
    """
    sol_label = solution.label or ""
    sol_l = sol_label.lower()
    if contract_id not in extract_contract_ids(sol_label):
        # Property-only id without label token — allow if sow name appears in label
        sow_name = _clean_scope_label(sow.label).lower()
        return bool(sow_name and len(sow_name) >= 8 and sow_name in sol_l)

    if "deliverable" in sol_l or "milestone" in sol_l:
        return True

    sow_name = _clean_scope_label(sow.label).lower()
    if len(sow_name) >= 8 and sow_name in sol_l:
        return True

    sow_tokens = {t for t in re.findall(r"[a-z0-9]+", sow_name) if t not in _STOPWORDS}
    sol_tokens = set(re.findall(r"[a-z0-9]+", sol_l))
    if sow_tokens and len(sow_tokens & sol_tokens) / len(sow_tokens) >= 0.5:
        return True
    return False


def _edge_for_risk_to_scope(
    risk_type: NodeType,
    target_type: NodeType,
) -> Optional[EdgeType]:
    """Register/solution Risk → SOW/solution scope node."""
    for et in (EdgeType.ADDRESSES, EdgeType.REFERENCES, EdgeType.GAPS):
        if validate_edge_endpoints(et, risk_type, target_type):
            return et
    return None


def build_system_component_nodes(
    meta: ProjectMetadata,
) -> List[GraphNode]:
    """Canonical SystemComponent hubs from project metadata products."""
    project_name = meta.project_name.strip()
    nodes: List[GraphNode] = []
    for product in meta.csg_products or []:
        name = (product or "").strip()
        if not name:
            continue
        nodes.append(
            GraphNode(
                node_id=graph_id_system_component(project_name, name),
                node_type=NodeType.SYSTEM_COMPONENT,
                label=name,
                project_name=project_name,
                properties={"source": "project_metadata"},
                confidence=1.0,
            )
        )
    return nodes


def propose_id_matches(
    sow_nodes: List[LinkCandidate],
    solution_nodes: List[LinkCandidate],
) -> List[ProposedLink]:
    """Match when the same D-/M- ID appears on both SOW and solution candidates."""
    sow_by_id: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for n in sow_nodes:
        for cid in candidate_contract_ids(n):
            sow_by_id[cid].append(n)

    sol_by_id: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for n in solution_nodes:
        for cid in candidate_contract_ids(n):
            sol_by_id[cid].append(n)

    proposals: List[ProposedLink] = []
    for cid, sols in sol_by_id.items():
        sows = sow_by_id.get(cid) or []
        if not sows:
            continue
        sow = pick_canonical_by_contract_id(sows)
        if sow is None:
            logger.info(
                "ambiguous_candidates id=%s sow_count=%d — skipping id_match",
                cid,
                len({s.node_id for s in sows}),
            )
            continue
        sow_type = _node_type_enum(sow.node_type)
        if sow_type is None:
            continue
        for sol in sols:
            if not solution_cites_scope(sol, sow, cid):
                continue
            sol_type = _node_type_enum(sol.node_type)
            if sol_type is None:
                continue
            edge = _edge_for_pair(sol_type, sow_type)
            if edge is None:
                continue
            proposals.append(
                ProposedLink(
                    edge_type=edge,
                    source_id=sol.node_id,
                    target_id=sow.node_id,
                    source_type=sol_type,
                    target_type=sow_type,
                    confidence=ID_MATCH_CONFIDENCE,
                    link_method="id_match",
                    evidence_text=f"Shared contract id {cid}",
                )
            )
    return proposals


def canonical_sow_deliverables(
    sow_nodes: List[LinkCandidate],
) -> List[LinkCandidate]:
    """One canonical Deliverable per contract_id (or per name slug if no id)."""
    dels = [n for n in sow_nodes if n.node_type == NodeType.DELIVERABLE.value]
    by_cid: Dict[str, List[LinkCandidate]] = defaultdict(list)
    no_cid: List[LinkCandidate] = []
    for d in dels:
        cids = sorted(c for c in candidate_contract_ids(d) if c.startswith("D-"))
        if cids:
            by_cid[cids[0]].append(d)
        else:
            no_cid.append(d)

    out: List[LinkCandidate] = []
    for _cid, group in by_cid.items():
        canon = pick_canonical_by_contract_id(group)
        if canon:
            out.append(canon)

    by_slug: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for d in no_cid:
        slug = normalize_slug(_clean_scope_label(d.label))
        if slug != "unknown":
            by_slug[slug].append(d)
    for _slug, group in by_slug.items():
        canon = pick_canonical_by_contract_id(group)
        if canon:
            out.append(canon)
    return out


def propose_name_match_implements(
    sow_nodes: List[LinkCandidate],
    solution_nodes: List[LinkCandidate],
) -> List[ProposedLink]:
    """
    Solution Activity/Requirement → SOW Deliverable when the deliverable **name**
    appears in the solution label (no D-N required on the solution side).
    """
    proposals: List[ProposedLink] = []
    deliverables = canonical_sow_deliverables(sow_nodes)
    named: List[Tuple[str, LinkCandidate]] = []
    for d in deliverables:
        name = _clean_scope_label(d.label)
        name_l = name.lower()
        if len(name_l) < _MIN_NAME_MATCH_LEN:
            continue
        if name_l in _GENERIC_DELIVERABLE_NAMES:
            continue
        named.append((name_l, d))
    # Longer names first → more specific matches win ties
    named.sort(key=lambda x: -len(x[0]))

    for sol in solution_nodes:
        if sol.node_type not in _SOLUTION_IMPLEMENTER_TYPES:
            continue
        sol_type = _node_type_enum(sol.node_type)
        if sol_type is None:
            continue
        sol_l = (sol.label or "").lower()
        if len(sol_l) < _MIN_NAME_MATCH_LEN:
            continue
        if "all deliverables" in sol_l and "english" in sol_l:
            continue

        hits: List[Tuple[str, LinkCandidate]] = []
        for name_l, d in named:
            if name_l in sol_l:
                hits.append((name_l, d))
        if not hits:
            sol_clean = _clean_scope_label(sol.label).lower()
            if len(sol_clean) >= _MIN_NAME_MATCH_LEN:
                for name_l, d in named:
                    if sol_clean == name_l or (
                        len(sol_clean) >= 12 and sol_clean in name_l
                    ):
                        hits.append((name_l, d))
        if not hits:
            continue

        # Unique deliverable; if several names match, keep only the longest name
        best_len = max(len(h[0]) for h in hits)
        top = [(n, d) for n, d in hits if len(n) == best_len]
        uniq_ids = {d.node_id for _, d in top}
        if len(uniq_ids) != 1:
            continue
        _name_l, d = top[0]
        if not validate_edge_endpoints(
            EdgeType.IMPLEMENTS, sol_type, NodeType.DELIVERABLE
        ):
            continue
        proposals.append(
            ProposedLink(
                edge_type=EdgeType.IMPLEMENTS,
                source_id=sol.node_id,
                target_id=d.node_id,
                source_type=sol_type,
                target_type=NodeType.DELIVERABLE,
                confidence=NAME_MATCH_CONFIDENCE,
                link_method="name_match",
                evidence_text=f"Solution text cites deliverable name '{_clean_scope_label(d.label)}'",
            )
        )
    return proposals


def propose_slug_matches(
    sow_nodes: List[LinkCandidate],
    solution_nodes: List[LinkCandidate],
    components: List[LinkCandidate],
) -> List[ProposedLink]:
    """Slug-equal labels across solution↔SOW and SOW/solution↔SystemComponent."""
    proposals: List[ProposedLink] = []

    sow_by_slug: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for n in sow_nodes:
        sow_by_slug[normalize_slug(n.label)].append(n)

    sol_by_slug: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for n in solution_nodes:
        sol_by_slug[normalize_slug(n.label)].append(n)

    for slug, sols in sol_by_slug.items():
        if slug == "unknown":
            continue
        sows = sow_by_slug.get(slug) or []
        if len(sows) > 1:
            logger.info(
                "ambiguous_candidates slug=%s sow_count=%d — skipping slug match",
                slug,
                len(sows),
            )
            continue
        if len(sows) == 1:
            sow = sows[0]
            sow_type = _node_type_enum(sow.node_type)
            for sol in sols:
                sol_type = _node_type_enum(sol.node_type)
                if sow_type is None or sol_type is None:
                    continue
                edge = _edge_for_pair(sol_type, sow_type)
                if edge is None:
                    continue
                proposals.append(
                    ProposedLink(
                        edge_type=edge,
                        source_id=sol.node_id,
                        target_id=sow.node_id,
                        source_type=sol_type,
                        target_type=sow_type,
                        confidence=SLUG_MATCH_CONFIDENCE,
                        link_method="slug",
                        evidence_text=f"Slug match {slug}",
                    )
                )

    comp_by_slug = {normalize_slug(c.label): c for c in components}
    for side in (*sow_nodes, *solution_nodes):
        slug = normalize_slug(side.label)
        comp = comp_by_slug.get(slug)
        if not comp or slug == "unknown":
            continue
        src_type = _node_type_enum(side.node_type)
        if src_type is None:
            continue
        if not validate_edge_endpoints(
            EdgeType.SAME_AS, src_type, NodeType.SYSTEM_COMPONENT
        ):
            continue
        proposals.append(
            ProposedLink(
                edge_type=EdgeType.SAME_AS,
                source_id=side.node_id,
                target_id=comp.node_id,
                source_type=src_type,
                target_type=NodeType.SYSTEM_COMPONENT,
                confidence=SLUG_MATCH_CONFIDENCE,
                link_method="slug",
                evidence_text=f"Slug match to SystemComponent {slug}",
            )
        )

    return proposals


def propose_metadata_component_links(
    sow_nodes: List[LinkCandidate],
    components: List[LinkCandidate],
) -> List[ProposedLink]:
    """SAME_AS when SOW deliverable label contains a SystemComponent product name."""
    proposals: List[ProposedLink] = []
    for comp in components:
        comp_slug = normalize_slug(comp.label)
        if comp_slug == "unknown":
            continue
        token = comp.label.strip().lower()
        matches = [
            n
            for n in sow_nodes
            if n.node_type == NodeType.DELIVERABLE.value
            and (
                normalize_slug(n.label) == comp_slug
                or token in (n.label or "").lower()
            )
        ]
        if len(matches) != 1:
            if len(matches) > 1:
                logger.info(
                    "ambiguous_candidates component=%s deliverable_count=%d",
                    comp.label,
                    len(matches),
                )
            continue
        deliv = matches[0]
        proposals.append(
            ProposedLink(
                edge_type=EdgeType.SAME_AS,
                source_id=deliv.node_id,
                target_id=comp.node_id,
                source_type=NodeType.DELIVERABLE,
                target_type=NodeType.SYSTEM_COMPONENT,
                confidence=METADATA_SAME_AS_CONFIDENCE,
                link_method="slug",
                evidence_text=f"Metadata product '{comp.label}' in deliverable label",
            )
        )
    return proposals


def propose_risk_register_scope_links(
    risk_nodes: List[LinkCandidate],
    scope_nodes: List[LinkCandidate],
) -> List[ProposedLink]:
    """
    Risk-register Risk → SOW/solution scope (Deliverable, Milestone, Requirement, Activity).

    Matching: shared contract id (D-N / M-N), exact slug, or unique name containment
    of the scope label inside the risk description/label.
    """
    proposals: List[ProposedLink] = []
    scope = [n for n in scope_nodes if n.node_type in RISK_SCOPE_TYPES]
    if not risk_nodes or not scope:
        return proposals

    scope_by_id: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for n in scope:
        for cid in candidate_contract_ids(n):
            scope_by_id[cid].append(n)

    for risk in risk_nodes:
        risk_type = _node_type_enum(risk.node_type)
        if risk_type is None:
            continue
        risk_ids = candidate_contract_ids(risk) | extract_contract_ids(risk.label)

        # 1) Contract-id match
        for cid in risk_ids:
            targets = scope_by_id.get(cid) or []
            tgt = pick_canonical_by_contract_id(targets)
            if tgt is None:
                logger.info(
                    "ambiguous_candidates risk_id=%s scope_count=%d — skip",
                    cid,
                    len({t.node_id for t in targets}),
                )
                continue
            tgt_type = _node_type_enum(tgt.node_type)
            if tgt_type is None:
                continue
            edge = _edge_for_risk_to_scope(risk_type, tgt_type)
            if edge is None:
                continue
            proposals.append(
                ProposedLink(
                    edge_type=edge,
                    source_id=risk.node_id,
                    target_id=tgt.node_id,
                    source_type=risk_type,
                    target_type=tgt_type,
                    confidence=ID_MATCH_CONFIDENCE,
                    link_method="id_match",
                    evidence_text=f"Risk cites contract id {cid}",
                )
            )

        # 2) Slug equality / unique containment
        risk_slug = normalize_slug(risk.label)
        risk_l = (risk.label or "").lower()
        slug_hits: List[LinkCandidate] = []
        contain_hits: List[LinkCandidate] = []
        for tgt in scope:
            tgt_clean = _clean_scope_label(tgt.label)
            tgt_slug = normalize_slug(tgt_clean)
            tgt_l = tgt_clean.lower()
            if tgt_slug != "unknown" and risk_slug == tgt_slug:
                slug_hits.append(tgt)
            elif (
                len(tgt_l) >= _MIN_CONTAINMENT_LABEL_LEN
                and tgt_l in risk_l
            ):
                contain_hits.append(tgt)

        for hits, method, conf in (
            (slug_hits, "slug", SLUG_MATCH_CONFIDENCE),
            (contain_hits, "slug", CONTAINMENT_MATCH_CONFIDENCE),
        ):
            unique = list({t.node_id: t for t in hits}.values())
            if len(unique) != 1:
                continue
            tgt = unique[0]
            # Skip if we already proposed id_match to this target
            if any(
                p.source_id == risk.node_id and p.target_id == tgt.node_id
                for p in proposals
            ):
                continue
            tgt_type = _node_type_enum(tgt.node_type)
            if tgt_type is None:
                continue
            edge = _edge_for_risk_to_scope(risk_type, tgt_type)
            if edge is None:
                continue
            proposals.append(
                ProposedLink(
                    edge_type=edge,
                    source_id=risk.node_id,
                    target_id=tgt.node_id,
                    source_type=risk_type,
                    target_type=tgt_type,
                    confidence=conf,
                    link_method=method,
                    evidence_text=f"Risk text aligns with {tgt.label}",
                )
            )

    return proposals


def propose_solution_risk_same_as_register(
    solution_risks: List[LinkCandidate],
    register_risks: List[LinkCandidate],
) -> List[ProposedLink]:
    """SAME_AS when solution-extracted Risk slug matches a risk-register row."""
    proposals: List[ProposedLink] = []
    reg_by_slug: Dict[str, List[LinkCandidate]] = defaultdict(list)
    for r in register_risks:
        slug = normalize_slug(r.label)
        if slug != "unknown":
            reg_by_slug[slug].append(r)

    for sol in solution_risks:
        slug = normalize_slug(sol.label)
        if slug == "unknown":
            continue
        regs = reg_by_slug.get(slug) or []
        unique = list({r.node_id: r for r in regs}.values())
        if len(unique) != 1:
            continue
        reg = unique[0]
        if not validate_edge_endpoints(
            EdgeType.SAME_AS, NodeType.RISK, NodeType.RISK
        ):
            continue
        proposals.append(
            ProposedLink(
                edge_type=EdgeType.SAME_AS,
                source_id=sol.node_id,
                target_id=reg.node_id,
                source_type=NodeType.RISK,
                target_type=NodeType.RISK,
                confidence=SLUG_MATCH_CONFIDENCE,
                link_method="slug",
                evidence_text=f"Slug match risk {slug}",
            )
        )
    return proposals


def _edge_for_pair(sol_type: NodeType, sow_type: NodeType) -> Optional[EdgeType]:
    """Choose resolution edge type for solution → SOW pair."""
    candidates = (
        EdgeType.IMPLEMENTS,
        EdgeType.ADDRESSES,
        EdgeType.TRACES_TO,
        EdgeType.GAPS,
        EdgeType.SAME_AS,
    )
    for et in candidates:
        if validate_edge_endpoints(et, sol_type, sow_type):
            return et
    return None


def filter_and_cap_proposals(
    proposals: List[ProposedLink],
    *,
    min_confidence: float,
    max_per_source: int,
) -> List[ProposedLink]:
    """Keep high-confidence links; prefer id_match over name_match over slug; cap per source."""
    method_rank = {
        "id_match": 0,
        "name_match": 1,
        "slug": 2,
        "embedding": 3,
        "llm": 4,
        "manual": 5,
    }
    # Deduplicate by (source, target, edge_type), keep best confidence / method
    best: Dict[Tuple[str, str, str], ProposedLink] = {}
    for p in proposals:
        if p.confidence < min_confidence:
            continue
        if not validate_edge_endpoints(p.edge_type, p.source_type, p.target_type):
            continue
        key = (p.source_id, p.target_id, p.edge_type.value)
        prev = best.get(key)
        if prev is None:
            best[key] = p
            continue
        if p.confidence > prev.confidence:
            best[key] = p
        elif p.confidence == prev.confidence and method_rank.get(
            p.link_method, 9
        ) < method_rank.get(prev.link_method, 9):
            best[key] = p

    by_source: Dict[str, List[ProposedLink]] = defaultdict(list)
    for p in best.values():
        by_source[p.source_id].append(p)

    capped: List[ProposedLink] = []
    for src, items in by_source.items():
        items.sort(key=lambda x: (-x.confidence, method_rank.get(x.link_method, 9)))
        capped.extend(items[: max(1, max_per_source)])
    return capped


def proposals_to_edges(
    proposals: List[ProposedLink],
    *,
    project_name: str,
) -> List[GraphEdge]:
    edges: List[GraphEdge] = []
    for p in proposals:
        edges.append(
            GraphEdge(
                edge_type=p.edge_type,
                source_id=p.source_id,
                target_id=p.target_id,
                project_name=project_name,
                evidence_text=p.evidence_text,
                confidence=p.confidence,
                properties={
                    "link_method": p.link_method,
                    "ontology_version": CROSS_ARTIFACT_ONTOLOGY_VERSION,
                },
            )
        )
    return edges


def link_candidates_from_rows(rows: List[Dict[str, Any]]) -> List[LinkCandidate]:
    return [
        LinkCandidate(
            node_id=r["node_id"],
            node_type=r.get("node_type") or "",
            label=r.get("label") or "",
            document_id=r.get("document_id"),
            document_type=r.get("document_type"),
            contract_id=normalize_contract_id_value(r.get("contract_id")),
        )
        for r in rows
        if r.get("node_id")
    ]


async def resolve_project_cross_links(project_name: str) -> Dict[str, int]:
    """
    Upsert SystemComponent hubs and write high-confidence cross-doc edges:
    SOW↔solution, risk-register↔SOW, risk-register↔solution.

    Returns counts: components, edges_written, edges_cleared.
    """
    if not settings.GRAPH_ENABLED:
        return {"components": 0, "edges_written": 0, "edges_cleared": 0}

    project_name = project_name.strip()
    store = await get_graph_store()
    meta_service = ProjectMetadataService()
    meta = meta_service.get_project_metadata(project_name)

    component_nodes: List[GraphNode] = []
    if meta:
        component_nodes = build_system_component_nodes(meta)
        if component_nodes:
            await store.upsert_nodes(component_nodes)

    all_types = list(
        dict.fromkeys(
            (
                *SOW_CANDIDATE_TYPES,
                *SOLUTION_CANDIDATE_TYPES,
                *RISK_REGISTER_CANDIDATE_TYPES,
                *CANONICAL_TYPES,
            )
        )
    )
    rows = await store.list_nodes_by_types(project_name, all_types)
    candidates = link_candidates_from_rows(rows)

    sow_nodes = [c for c in candidates if _is_sow(c)]
    solution_nodes = [c for c in candidates if _is_solution(c)]
    register_risks = [
        c
        for c in candidates
        if _is_risk_register(c) and c.node_type == NodeType.RISK.value
    ]
    solution_risks = [
        c
        for c in solution_nodes
        if c.node_type == NodeType.RISK.value
    ]
    components = [
        c for c in candidates if c.node_type == NodeType.SYSTEM_COMPONENT.value
    ]
    # Include freshly built components not yet visible if list missed them
    if component_nodes:
        existing = {c.node_id for c in components}
        for gn in component_nodes:
            if gn.node_id not in existing:
                components.append(
                    LinkCandidate(
                        node_id=gn.node_id,
                        node_type=gn.node_type.value,
                        label=gn.label,
                    )
                )

    proposals: List[ProposedLink] = []
    proposals.extend(propose_id_matches(sow_nodes, solution_nodes))
    proposals.extend(propose_name_match_implements(sow_nodes, solution_nodes))
    proposals.extend(propose_slug_matches(sow_nodes, solution_nodes, components))
    if components:
        proposals.extend(propose_metadata_component_links(sow_nodes, components))

    # Risk register ↔ SOW and ↔ solution scope
    if register_risks:
        proposals.extend(
            propose_risk_register_scope_links(register_risks, sow_nodes)
        )
        proposals.extend(
            propose_risk_register_scope_links(register_risks, solution_nodes)
        )
        if solution_risks:
            proposals.extend(
                propose_solution_risk_same_as_register(
                    solution_risks, register_risks
                )
            )

    min_conf = float(settings.GRAPH_CROSS_LINK_MIN_CONFIDENCE)
    max_per = int(settings.GRAPH_CROSS_LINK_MAX_EDGES_PER_SOURCE)
    kept = filter_and_cap_proposals(
        proposals, min_confidence=min_conf, max_per_source=max_per
    )

    cleared = await store.delete_resolution_edges(
        project_name,
        [e.value for e in RESOLUTION_EDGE_TYPES],
    )
    edges = proposals_to_edges(kept, project_name=project_name)
    if edges:
        await store.upsert_edges(edges)

    logger.info(
        "Cross-link resolve project=%s components=%d register_risks=%d "
        "edges_written=%d edges_cleared=%d",
        project_name,
        len(component_nodes),
        len(register_risks),
        len(edges),
        cleared,
    )
    return {
        "components": len(component_nodes),
        "edges_written": len(edges),
        "edges_cleared": cleared,
        "register_risks": len(register_risks),
    }
