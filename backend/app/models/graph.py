"""Knowledge graph ontology for RAG4Risk (Phase 0 + enterprise SOW extensions).

Canonical node/edge types, stable ID rules, and validation for ingest and relation extraction.
Aligns with Qdrant payload keys (document_id, chunk_id, project_name) and Excel row metadata.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from pydantic import BaseModel, Field, field_validator

# Minimum confidence to persist LLM-extracted semantic nodes/edges
DEFAULT_MIN_CONFIDENCE = 0.75

_SLUG_RE = re.compile(r"[^a-z0-9]+")

# document_type payload value for statement of work (matches DocumentType enum)
SOW_DOCUMENT_TYPE = "statement of work"


class NodeType(str, Enum):
    """Graph node labels (Neo4j :Label or RDF class)."""

    PROJECT = "Project"
    CUSTOMER = "Customer"
    DOCUMENT = "Document"
    CHUNK = "Chunk"
    RISK = "Risk"
    ISSUE = "Issue"
    REQUIREMENT = "Requirement"
    CONTROL = "Control"
    ASSUMPTION = "Assumption"
    PRODUCT = "Product"
    # Enterprise / delivery ontology (extracted from SOW and related docs)
    STATEMENT_OF_WORK = "StatementOfWork"  # 1:1 with SOW Document on ingest
    DELIVERABLE = "Deliverable"
    MILESTONE = "Milestone"
    ACTIVITY = "Activity"
    SERVICE = "Service"
    CHANGE_REQUEST = "ChangeRequest"
    CHANGE_CONTROL = "ChangeControl"
    ROLE = "Role"
    ORGANIZATION = "Organization"
    # Phase 5.2: project-scoped hub bridging SOW ↔ solution wording
    SYSTEM_COMPONENT = "SystemComponent"
    # Deferred
    PERSON_OR_ROLE = "PersonOrRole"


class EdgeType(str, Enum):
    """Directed relationship types."""

    # Structural (ingest)
    HAS_DOCUMENT = "HAS_DOCUMENT"
    CONTAINS_CHUNK = "CONTAINS_CHUNK"
    FROM_ROW = "FROM_ROW"
    REPRESENTS_SOW = "REPRESENTS_SOW"  # Document (SOW file) -> StatementOfWork node
    # Extraction / semantic (Word + LLM)
    EXTRACTED_FROM = "EXTRACTED_FROM"
    DESCRIBES = "DESCRIBES"
    MITIGATES = "MITIGATES"
    REFERENCES = "REFERENCES"
    RELATES_TO = "RELATES_TO"
    USES_PRODUCT = "USES_PRODUCT"
    IMPLIES_ASSUMPTION = "IMPLIES_ASSUMPTION"
    # Enterprise table (SOW / delivery)
    IS_PART_OF = "IS_PART_OF"
    IS_RESPONSIBLE_FOR = "IS_RESPONSIBLE_FOR"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    HAS_DELIVERABLE = "HAS_DELIVERABLE"
    REQUIRES_ACCEPTANCE_OF = "REQUIRES_ACCEPTANCE_OF"
    DEFINES = "DEFINES"
    PRODUCES = "PRODUCES"
    HAS_MILESTONE = "HAS_MILESTONE"
    HAS_RISK = "HAS_RISK"
    INCLUDES = "INCLUDES"
    HAS_DEPENDENCY_ON = "HAS_DEPENDENCY_ON"
    REFERENCES_REQUIREMENT = "REFERENCES_REQUIREMENT"
    RECORDED_IN = "RECORDED_IN"
    COVERS = "COVERS"
    MANAGED_VIA = "MANAGED_VIA"
    OUTLINES_OBJECTIVE_FOR = "OUTLINES_OBJECTIVE_FOR"
    # Phase 5.2: cross-artifact (SOW ↔ solution)
    DESCRIBES_CURRENT_STATE_OF = "DESCRIBES_CURRENT_STATE_OF"
    IMPLEMENTS = "IMPLEMENTS"
    ADDRESSES = "ADDRESSES"
    TRACES_TO = "TRACES_TO"
    GAPS = "GAPS"
    SAME_AS = "SAME_AS"
    # Deferred
    SIMILAR_TO = "SIMILAR_TO"
    DUPLICATES = "DUPLICATES"


# Node types that may stand in for "StatementOfWork" / "SOW" in the enterprise table
SOW_SOURCE_TYPES: FrozenSet[NodeType] = frozenset(
    {NodeType.STATEMENT_OF_WORK, NodeType.DOCUMENT}
)

# Multiple (source, target) pairs allowed per edge type
ALLOWED_EDGE_PAIRS: Dict[EdgeType, List[Tuple[NodeType, NodeType]]] = {
    EdgeType.HAS_DOCUMENT: [(NodeType.PROJECT, NodeType.DOCUMENT)],
    EdgeType.CONTAINS_CHUNK: [(NodeType.DOCUMENT, NodeType.CHUNK)],
    EdgeType.REPRESENTS_SOW: [(NodeType.DOCUMENT, NodeType.STATEMENT_OF_WORK)],
    EdgeType.FROM_ROW: [
        (NodeType.RISK, NodeType.DOCUMENT),
        (NodeType.ISSUE, NodeType.DOCUMENT),
    ],
    EdgeType.RECORDED_IN: [(NodeType.RISK, NodeType.DOCUMENT)],
    EdgeType.EXTRACTED_FROM: [],  # validated via EXTRACTOR_SEMANTIC_NODE_TYPES -> Chunk
    EdgeType.DESCRIBES: [(NodeType.CHUNK, NodeType.REQUIREMENT)],
    EdgeType.MITIGATES: [(NodeType.CONTROL, NodeType.RISK)],
    EdgeType.REFERENCES: [(NodeType.RISK, NodeType.REQUIREMENT)],
    EdgeType.RELATES_TO: [(NodeType.RISK, NodeType.ISSUE)],
    EdgeType.USES_PRODUCT: [(NodeType.PROJECT, NodeType.PRODUCT)],
    EdgeType.IMPLIES_ASSUMPTION: [(NodeType.CHUNK, NodeType.ASSUMPTION)],
    # Enterprise extensions (from delivery / SOW relationship table)
    EdgeType.IS_PART_OF: [
        (NodeType.DELIVERABLE, NodeType.PROJECT),
        (NodeType.MILESTONE, NodeType.PROJECT),
        (NodeType.RISK, NodeType.PROJECT),
        (NodeType.CHANGE_REQUEST, NodeType.PROJECT),
        (NodeType.REQUIREMENT, NodeType.PROJECT),
        (NodeType.ASSUMPTION, NodeType.PROJECT),
        (NodeType.STATEMENT_OF_WORK, NodeType.PROJECT),
    ],
    EdgeType.IS_RESPONSIBLE_FOR: [
        (NodeType.ROLE, NodeType.DELIVERABLE),
        (NodeType.ORGANIZATION, NodeType.DELIVERABLE),
    ],
    EdgeType.ASSOCIATED_WITH: [(NodeType.MILESTONE, NodeType.DELIVERABLE)],
    EdgeType.HAS_DELIVERABLE: [
        (NodeType.STATEMENT_OF_WORK, NodeType.DELIVERABLE),
        (NodeType.SERVICE, NodeType.DELIVERABLE),
    ],
    EdgeType.REQUIRES_ACCEPTANCE_OF: [
        (NodeType.STATEMENT_OF_WORK, NodeType.DELIVERABLE),
    ],
    EdgeType.DEFINES: [
        (NodeType.STATEMENT_OF_WORK, NodeType.DELIVERABLE),
        (NodeType.STATEMENT_OF_WORK, NodeType.MILESTONE),
        (NodeType.STATEMENT_OF_WORK, NodeType.REQUIREMENT),
        (NodeType.STATEMENT_OF_WORK, NodeType.ASSUMPTION),
    ],
    EdgeType.PRODUCES: [(NodeType.ACTIVITY, NodeType.DELIVERABLE)],
    EdgeType.HAS_MILESTONE: [(NodeType.STATEMENT_OF_WORK, NodeType.MILESTONE)],
    EdgeType.HAS_RISK: [(NodeType.PROJECT, NodeType.RISK)],
    EdgeType.INCLUDES: [
        (NodeType.PROJECT, NodeType.MILESTONE),
        (NodeType.PROJECT, NodeType.CHANGE_REQUEST),
    ],
    EdgeType.HAS_DEPENDENCY_ON: [(NodeType.PROJECT, NodeType.PROJECT)],
    EdgeType.REFERENCES_REQUIREMENT: [
        (NodeType.PROJECT, NodeType.REQUIREMENT),
        (NodeType.STATEMENT_OF_WORK, NodeType.REQUIREMENT),
    ],
    EdgeType.COVERS: [(NodeType.STATEMENT_OF_WORK, NodeType.PROJECT)],
    EdgeType.MANAGED_VIA: [(NodeType.STATEMENT_OF_WORK, NodeType.CHANGE_CONTROL)],
    EdgeType.OUTLINES_OBJECTIVE_FOR: [(NodeType.STATEMENT_OF_WORK, NodeType.PROJECT)],
    # Phase 5.2 cross-artifact
    EdgeType.DESCRIBES_CURRENT_STATE_OF: [
        (NodeType.ACTIVITY, NodeType.SYSTEM_COMPONENT),
        (NodeType.REQUIREMENT, NodeType.SYSTEM_COMPONENT),
    ],
    EdgeType.IMPLEMENTS: [
        (NodeType.ACTIVITY, NodeType.DELIVERABLE),
        (NodeType.REQUIREMENT, NodeType.DELIVERABLE),
    ],
    EdgeType.ADDRESSES: [
        (NodeType.RISK, NodeType.DELIVERABLE),
        (NodeType.RISK, NodeType.MILESTONE),
        (NodeType.RISK, NodeType.REQUIREMENT),
        (NodeType.RISK, NodeType.ACTIVITY),
        (NodeType.CONTROL, NodeType.DELIVERABLE),
        (NodeType.CONTROL, NodeType.MILESTONE),
    ],
    EdgeType.TRACES_TO: [(NodeType.REQUIREMENT, NodeType.REQUIREMENT)],
    EdgeType.GAPS: [
        (NodeType.RISK, NodeType.DELIVERABLE),
        (NodeType.RISK, NodeType.REQUIREMENT),
    ],
    EdgeType.SAME_AS: [
        (NodeType.DELIVERABLE, NodeType.SYSTEM_COMPONENT),
        (NodeType.ACTIVITY, NodeType.SYSTEM_COMPONENT),
        (NodeType.REQUIREMENT, NodeType.SYSTEM_COMPONENT),
        (NodeType.PRODUCT, NodeType.SYSTEM_COMPONENT),
        (NodeType.DELIVERABLE, NodeType.DELIVERABLE),
        (NodeType.ACTIVITY, NodeType.ACTIVITY),
        (NodeType.REQUIREMENT, NodeType.REQUIREMENT),
        (NodeType.RISK, NodeType.RISK),
        (NodeType.SYSTEM_COMPONENT, NodeType.SYSTEM_COMPONENT),
    ],
}

# Back-compat: first pair per edge (deprecated for multi-pair types)
ALLOWED_EDGES: Dict[EdgeType, Tuple[NodeType, NodeType]] = {
    et: pairs[0] for et, pairs in ALLOWED_EDGE_PAIRS.items() if pairs
}

# Semantic node types the relation extractor may emit (Word documents)
EXTRACTOR_SEMANTIC_NODE_TYPES: FrozenSet[NodeType] = frozenset(
    {
        NodeType.REQUIREMENT,
        NodeType.CONTROL,
        NodeType.ASSUMPTION,
        NodeType.RISK,
        NodeType.PRODUCT,
        NodeType.DELIVERABLE,
        NodeType.MILESTONE,
        NodeType.ACTIVITY,
        NodeType.SERVICE,
        NodeType.CHANGE_REQUEST,
        NodeType.CHANGE_CONTROL,
        NodeType.ROLE,
        NodeType.ORGANIZATION,
        NodeType.SYSTEM_COMPONENT,
    }
)

# Per document_type (payload value), which semantic node types the LLM may propose
SEMANTIC_NODES_BY_DOCUMENT_TYPE: Dict[str, FrozenSet[NodeType]] = {
    "statement of work": frozenset(
        {
            NodeType.REQUIREMENT,
            NodeType.DELIVERABLE,
            NodeType.MILESTONE,
            NodeType.ACTIVITY,
            NodeType.SERVICE,
            NodeType.CHANGE_REQUEST,
            NodeType.CHANGE_CONTROL,
            NodeType.ROLE,
            NodeType.ORGANIZATION,
            NodeType.ASSUMPTION,
        }
    ),
    "solution description document": frozenset(
        {
            NodeType.REQUIREMENT,
            NodeType.RISK,
            NodeType.CONTROL,
            NodeType.ASSUMPTION,
            NodeType.DELIVERABLE,
            NodeType.ACTIVITY,
            NodeType.SYSTEM_COMPONENT,
        }
    ),
    "proposal document": frozenset(
        {NodeType.REQUIREMENT, NodeType.PRODUCT, NodeType.DELIVERABLE, NodeType.MILESTONE}
    ),
    "risk register": frozenset({NodeType.RISK}),
    "issue log": frozenset({NodeType.ISSUE}),
}

# Enterprise edges the extractor may emit when document_type is SOW
SOW_EXTRACTABLE_EDGES: FrozenSet[EdgeType] = frozenset(
    {
        EdgeType.DEFINES,
        EdgeType.HAS_DELIVERABLE,
        EdgeType.HAS_MILESTONE,
        EdgeType.REQUIRES_ACCEPTANCE_OF,
        EdgeType.REFERENCES_REQUIREMENT,
        EdgeType.IS_PART_OF,
        EdgeType.INCLUDES,
        EdgeType.IS_RESPONSIBLE_FOR,
        EdgeType.ASSOCIATED_WITH,
        EdgeType.PRODUCES,
        EdgeType.COVERS,
        EdgeType.OUTLINES_OBJECTIVE_FOR,
        EdgeType.MANAGED_VIA,
        EdgeType.EXTRACTED_FROM,
    }
)

# Phase 5.2: edges the solution-doc extractor may emit (within-doc only; no SOW IDs)
SOLUTION_EXTRACTABLE_EDGES: FrozenSet[EdgeType] = frozenset(
    {
        EdgeType.EXTRACTED_FROM,
        EdgeType.DESCRIBES,
        EdgeType.DESCRIBES_CURRENT_STATE_OF,
        EdgeType.GAPS,
        EdgeType.MITIGATES,
        EdgeType.REFERENCES,
        EdgeType.RELATES_TO,
        EdgeType.IMPLIES_ASSUMPTION,
        EdgeType.PRODUCES,
    }
)

# Cross-document edge types written by entity_linking_service (not per-chunk extract)
CROSS_LINK_EDGE_TYPES: FrozenSet[EdgeType] = frozenset(
    {
        EdgeType.IMPLEMENTS,
        EdgeType.ADDRESSES,
        EdgeType.TRACES_TO,
        EdgeType.SAME_AS,
        EdgeType.DESCRIBES_CURRENT_STATE_OF,
        EdgeType.GAPS,
    }
)

CROSS_ARTIFACT_ONTOLOGY_VERSION = "0.3.0-cross-artifact"

# Deliverable / milestone ID tokens shared across SOW and solution text
DELIVERABLE_ID_RE = re.compile(r"\b([Dd]-\d+)\b")
MILESTONE_ID_RE = re.compile(r"\b([Mm]-\d+)\b")
# Phrase forms: "Deliverable 12", "SOW deliverable #12", "Milestone no. 3"
DELIVERABLE_NUM_PHRASE_RE = re.compile(
    r"\b(?:SOW\s+)?[Dd]eliverable(?:s)?\s*(?:#|no\.?|number|num\.?)?\s*(\d+)\b"
)
MILESTONE_NUM_PHRASE_RE = re.compile(
    r"\b(?:SOW\s+)?[Mm]ilestone(?:s)?\s*(?:#|no\.?|number|num\.?)?\s*(\d+)\b"
)

# Generic / RACI labels that must not become semantic nodes
NOISE_LABELS_BY_TYPE: Dict[NodeType, FrozenSet[str]] = {
    NodeType.ROLE: frozenset(
        {
            "responsible",
            "accountable",
            "consulted",
            "informed",
            "raci",
            "role",
            "roles",
        }
    ),
    NodeType.DELIVERABLE: frozenset(
        {
            "deliverable",
            "deliverables",
            "sow deliverable",
            "sow deliverables",
        }
    ),
    NodeType.MILESTONE: frozenset(
        {
            "milestone",
            "milestones",
        }
    ),
}


def extract_contract_ids(text: str) -> Set[str]:
    """Return normalized contract IDs (D-12, M-3) from labels or prose."""
    found: Set[str] = set()
    # Ignore "Table 2-1" / "table 2.1" style refs — not deliverable contract ids
    scrubbed = re.sub(r"(?i)\btable\s*\d+([.-]\d+)*\b", " ", text or "")
    for m in DELIVERABLE_ID_RE.finditer(scrubbed):
        found.add(m.group(1).upper())
    for m in MILESTONE_ID_RE.finditer(scrubbed):
        found.add(m.group(1).upper())
    for m in DELIVERABLE_NUM_PHRASE_RE.finditer(scrubbed):
        found.add(f"D-{m.group(1)}")
    for m in MILESTONE_NUM_PHRASE_RE.finditer(scrubbed):
        found.add(f"M-{m.group(1)}")
    return found


# Numbered SOW tables: "# | Deliverable Name | ..." then "12 | CSG Core Product deployment"
_DELIVERABLE_TABLE_HINT_RE = re.compile(
    r"(?i)\b(csg\s+deliverables?|deliverable\s+name|deliverables?\s+table|#\s*deliverable)\b"
)
_MILESTONE_TABLE_HINT_RE = re.compile(
    r"(?i)\b(milestones?\s+table|milestone\s+name|#\s*milestone)\b"
)
_NUMBERED_TABLE_LINE_RE = re.compile(r"(?m)^\s*(\d{1,3})\s+(.+)$")
_TABLE_REF_LABEL_RE = re.compile(r"(?i)^\s*table\s*\d")


def _first_table_cell(rest: str) -> str:
    """Take Deliverable Name cell only (stop before description / Yes|No columns)."""
    raw = (rest or "").strip()
    if not raw:
        return ""
    # Tab or pipe separated
    if "\t" in raw:
        return raw.split("\t", 1)[0].strip(" .")
    if "|" in raw:
        return raw.split("|", 1)[0].strip(" .")
    # Two+ spaces often separate name from description
    parts = re.split(r"\s{2,}", raw, maxsplit=1)
    if len(parts) > 1:
        return parts[0].strip(" .")
    words = raw.split()
    if len(words) <= 10:
        return raw.strip(" .")
    for i in range(3, min(12, len(words))):
        chunk = " ".join(words[:i])
        nxt = words[i]
        if nxt[:1].islower() or nxt.lower() in {
            "yes",
            "no",
            "installation",
            "configuration",
            "defines",
            "records",
        }:
            return chunk.strip(" .")
    return " ".join(words[:8]).strip(" .")


def extract_numbered_table_rows(
    text: str,
    *,
    prefix: str = "D",
) -> List[Tuple[str, str]]:
    """
    Parse numbered deliverable/milestone table lines into (D-N, name) pairs.

    Only the **name** column is kept (not Description / Content), so matching
    does not bind description fragments to the wrong row.
    """
    raw = text or ""
    if prefix == "M":
        if not _MILESTONE_TABLE_HINT_RE.search(raw):
            return []
    elif not _DELIVERABLE_TABLE_HINT_RE.search(raw):
        return []

    rows: List[Tuple[str, str]] = []
    seen_nums: Set[str] = set()
    for m in _NUMBERED_TABLE_LINE_RE.finditer(raw):
        num, rest = m.group(1), m.group(2).strip()
        if not rest or rest.lower().startswith("deliverable name"):
            continue
        if rest.lower().startswith("milestone name"):
            continue
        if num == "0" or rest.lower().startswith("#"):
            continue
        name = _first_table_cell(rest)
        if len(name) < 3:
            continue
        if name.lower() in {"deliverable name", "description", "description / content", "milestone name"}:
            continue
        if _TABLE_REF_LABEL_RE.match(name):
            continue
        cid = f"{prefix}-{num}"
        if cid in seen_nums:
            continue
        seen_nums.add(cid)
        rows.append((cid, name))
    return rows


def match_table_contract_id(
    label: str,
    table_rows: List[Tuple[str, str]],
) -> Optional[str]:
    """
    Match an extracted label to a numbered table **name** (not description).

    Requires slug equality or mutual containment between label and name cell.
    """
    if not table_rows or not (label or "").strip():
        return None
    clean = DELIVERABLE_ID_RE.sub("", label or "")
    clean = MILESTONE_ID_RE.sub("", clean).strip(" :-")
    if len(clean) < 3 or _TABLE_REF_LABEL_RE.match(clean):
        return None
    label_l = clean.lower()
    label_slug = normalize_slug(clean)
    hits: List[str] = []
    for cid, name in table_rows:
        name_l = (name or "").lower().strip()
        name_slug = normalize_slug(name)
        if not name_l or name_slug == "unknown":
            continue
        if label_slug == name_slug:
            hits.append(cid)
            continue
        # Mutual containment only on the name cell (min length guards)
        if len(label_l) >= 8 and len(name_l) >= 8:
            if label_l in name_l or name_l in label_l:
                hits.append(cid)
    uniq = list(dict.fromkeys(hits))
    if len(uniq) == 1:
        return uniq[0]
    return None


def is_table_reference_label(label: str) -> bool:
    """True for labels like 'Table 2-1: …' that must not get D-N ids."""
    clean = DELIVERABLE_ID_RE.sub("", label or "")
    clean = MILESTONE_ID_RE.sub("", clean).strip(" :-")
    return bool(_TABLE_REF_LABEL_RE.match(clean))


def normalize_contract_id_value(
    raw: Any,
    *,
    default_prefix: Optional[str] = None,
) -> Optional[str]:
    """Normalize a stored/LLM contract_id property to D-N or M-N."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    ids = extract_contract_ids(text)
    if ids:
        # Prefer explicit token if the value is already D-/M-
        upper = text.upper()
        if upper in ids:
            return upper
        # Single phrase → single id
        if len(ids) == 1:
            return next(iter(ids))
        # Prefer D- then M- when ambiguous
        for prefix in ("D-", "M-"):
            for cid in sorted(ids):
                if cid.startswith(prefix):
                    return cid
        return sorted(ids)[0]
    # Bare number from LLM / table when type prefix is known
    if default_prefix in ("D", "M") and re.fullmatch(r"\d{1,3}", text):
        return f"{default_prefix}-{text}"
    return None


def prefer_contract_id_for_type(ids: Set[str], node_type: NodeType) -> Optional[str]:
    """Pick the best contract id for a node type from a candidate set."""
    if not ids:
        return None
    if node_type == NodeType.MILESTONE:
        preferred = sorted(c for c in ids if c.startswith("M-"))
        if preferred:
            return preferred[0]
    if node_type in (NodeType.DELIVERABLE, NodeType.ACTIVITY, NodeType.REQUIREMENT):
        preferred = sorted(c for c in ids if c.startswith("D-"))
        if preferred:
            return preferred[0]
    # Fallbacks
    for prefix in ("D-", "M-"):
        preferred = sorted(c for c in ids if c.startswith(prefix))
        if preferred:
            return preferred[0]
    return sorted(ids)[0]


def is_noise_label(node_type: NodeType, label: str) -> bool:
    """True when the label is a generic/RACI placeholder, not a real entity."""
    key = (label or "").strip().lower()
    if not key:
        return True
    if node_type == NodeType.DELIVERABLE and is_table_reference_label(label):
        return True
    noise = NOISE_LABELS_BY_TYPE.get(node_type)
    return bool(noise and key in noise)


def label_with_contract_id(label: str, contract_id: str) -> str:
    """Ensure the human label starts with the contract id for search/linking."""
    label = (label or "").strip()
    cid = (contract_id or "").strip().upper()
    if not cid:
        return label
    if cid.lower() in label.lower() or extract_contract_ids(label):
        return label
    if not label:
        return cid
    return f"{cid} {label}"


def normalize_slug(label: str, max_len: int = 48) -> str:
    """Lowercase slug for derived semantic node IDs."""
    s = _SLUG_RE.sub("_", (label or "").strip().lower()).strip("_")
    return (s[:max_len] if s else "unknown")


def graph_id_project(project_name: str) -> str:
    return f"project:{project_name.strip()}"


def graph_id_document(document_id: str) -> str:
    return f"document:{document_id}"


def graph_id_chunk(chunk_id: str) -> str:
    return f"chunk:{chunk_id}"


def graph_id_statement_of_work(document_id: str) -> str:
    """1:1 StatementOfWork node for a SOW file."""
    return f"sow:{document_id}"


def graph_id_customer(name: str) -> str:
    return f"customer:{normalize_slug(name, 80)}"


def graph_id_product(name: str) -> str:
    return f"product:{normalize_slug(name, 80)}"


def graph_id_system_component(project_name: str, slug: str) -> str:
    """Project-scoped SystemComponent hub: comp:{project_slug}:{component_slug}."""
    proj = normalize_slug(project_name, 64)
    return f"comp:{proj}:{normalize_slug(slug, 64)}"


def graph_id_risk_row(document_id: str, row_number: int) -> str:
    return f"risk:{document_id}:row:{row_number}"


def graph_id_risk_candidate(candidate_id: str) -> str:
    """Agent-approved risk (Phase 6.2); outside document subgraph lifecycle."""
    return f"risk:candidate:{candidate_id}"


def graph_id_issue_row(document_id: str, row_number: int) -> str:
    return f"issue:{document_id}:row:{row_number}"


def graph_id_semantic(
    prefix: str,
    document_id: str,
    chunk_id: str,
    slug: str,
) -> str:
    """Semantic entities: req/del/mls/...:{document_id}:{chunk_id}:{slug}."""
    return f"{prefix}:{document_id}:{chunk_id}:{normalize_slug(slug)}"


SEMANTIC_ID_PREFIX: Dict[NodeType, str] = {
    NodeType.REQUIREMENT: "req",
    NodeType.CONTROL: "ctrl",
    NodeType.ASSUMPTION: "asm",
    NodeType.RISK: "risk_sem",
    NodeType.PRODUCT: "prod",
    NodeType.DELIVERABLE: "del",
    NodeType.MILESTONE: "mls",
    NodeType.ACTIVITY: "act",
    NodeType.SERVICE: "svc",
    NodeType.CHANGE_REQUEST: "chg",
    NodeType.CHANGE_CONTROL: "cc",
    NodeType.ROLE: "role",
    NodeType.ORGANIZATION: "org",
    NodeType.SYSTEM_COMPONENT: "comp",
}


def validate_edge_endpoints(
    edge_type: EdgeType,
    source_type: NodeType,
    target_type: NodeType,
    *,
    source_document_type: Optional[str] = None,
) -> bool:
    """
    Return True if source_type -> target_type is allowed for edge_type.

    When source is Document and the edge expects StatementOfWork, pass
    source_document_type='statement of work' (or use STATEMENT_OF_WORK node).
    """
    pairs = ALLOWED_EDGE_PAIRS.get(edge_type)
    if pairs is None:
        return False

    if edge_type == EdgeType.EXTRACTED_FROM:
        return (
            source_type in EXTRACTOR_SEMANTIC_NODE_TYPES
            or source_type == NodeType.SYSTEM_COMPONENT
        ) and target_type == NodeType.CHUNK

    src = source_type
    if src == NodeType.DOCUMENT and any(p[0] == NodeType.STATEMENT_OF_WORK for p in pairs):
        if source_document_type == SOW_DOCUMENT_TYPE:
            src = NodeType.STATEMENT_OF_WORK
        else:
            return False

    return (src, target_type) in pairs


class GraphNode(BaseModel):
    """Node upsert payload for GraphStore."""

    node_id: str = Field(..., min_length=1)
    node_type: NodeType
    label: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    properties: Dict[str, Any] = Field(default_factory=dict)
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)

    @field_validator("project_name")
    @classmethod
    def strip_project(cls, v: str) -> str:
        return v.strip()


class GraphEdge(BaseModel):
    """Edge upsert payload for GraphStore."""

    edge_type: EdgeType
    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    evidence_text: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    properties: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("project_name")
    @classmethod
    def strip_project(cls, v: str) -> str:
        return v.strip()


class ExtractedNode(BaseModel):
    """Single node from relation extractor JSON (before graph_id normalization)."""

    node_id: str = Field(..., min_length=1, description="Extractor-local id; mapped on ingest")
    node_type: NodeType
    label: str = Field(..., min_length=1)
    properties: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class ExtractedEdge(BaseModel):
    """Single edge from relation extractor JSON."""

    edge_type: EdgeType
    source_id: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    evidence_text: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class RelationExtractionResult(BaseModel):
    """Validated LLM output for one chunk (Phase 2.3)."""

    chunk_id: str
    document_id: str
    project_name: str
    nodes: List[ExtractedNode] = Field(default_factory=list)
    edges: List[ExtractedEdge] = Field(default_factory=list)

    @field_validator("project_name")
    @classmethod
    def strip_project(cls, v: str) -> str:
        return v.strip()


def filter_extraction_by_confidence(
    result: RelationExtractionResult,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> RelationExtractionResult:
    """Drop nodes/edges below threshold (assumptions should use same gate in MVP)."""
    nodes = [n for n in result.nodes if n.confidence >= min_confidence]
    kept_ids = {n.node_id for n in nodes}
    edges = [
        e
        for e in result.edges
        if e.confidence >= min_confidence
        and e.source_id in kept_ids
        and e.target_id in kept_ids
    ]
    return result.model_copy(update={"nodes": nodes, "edges": edges})


class GraphOntologyVersion(BaseModel):
    """Version stamp written with graph data for migrations."""

    version: str = "0.3.0-cross-artifact"
    notes: str = "Phase 5.2 SystemComponent hubs and SOW↔solution cross-doc edges"
