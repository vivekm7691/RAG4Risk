"""Tests for relation_extractor_service helpers."""

import httpx

from app.models.graph import (
    EdgeType,
    ExtractedEdge,
    ExtractedNode,
    NodeType,
    RelationExtractionResult,
    extract_contract_ids,
    is_noise_label,
    label_with_contract_id,
)
from app.services.relation_extractor_service import (
    CHUNK_SOURCE_ID,
    _format_extraction_error,
    enrich_contract_ids_on_nodes,
    filter_noise_extracted_nodes,
)


def test_format_extraction_error_read_timeout_empty_message():
    exc = httpx.ReadTimeout("")
    assert (
        _format_extraction_error(exc, timeout_seconds=1800, model="qwen2.5:14b")
        == "ReadTimeout after 1800s (model=qwen2.5:14b)"
    )


def test_format_extraction_error_with_message():
    exc = RuntimeError("Relation extractor: empty Ollama response")
    assert (
        _format_extraction_error(exc, timeout_seconds=120, model="llama3.2:3b")
        == "RuntimeError: Relation extractor: empty Ollama response"
    )


def test_format_extraction_error_empty_non_timeout():
    exc = RuntimeError("")
    assert (
        _format_extraction_error(exc, timeout_seconds=120, model="llama3.2:3b")
        == "RuntimeError (RuntimeError(''))"
    )


def test_is_noise_label_raci_and_generic_deliverable():
    assert is_noise_label(NodeType.ROLE, "Responsible")
    assert is_noise_label(NodeType.DELIVERABLE, "Deliverable")
    assert not is_noise_label(NodeType.DELIVERABLE, "CSG Exchange")


def test_enrich_contract_ids_from_evidence_and_prefixes_label():
    result = RelationExtractionResult(
        chunk_id="ch1",
        document_id="doc1",
        project_name="TMO LCR",
        nodes=[
            ExtractedNode(
                node_id="n1",
                node_type=NodeType.DELIVERABLE,
                label="Instructor-led remote training",
                confidence=0.9,
            )
        ],
        edges=[
            ExtractedEdge(
                edge_type=EdgeType.EXTRACTED_FROM,
                source_id="n1",
                target_id=CHUNK_SOURCE_ID,
                evidence_text="Deliverable 12: Instructor-led remote training",
                confidence=0.9,
            )
        ],
    )
    out = enrich_contract_ids_on_nodes(result)
    assert out.nodes[0].properties.get("contract_id") == "D-12"
    assert out.nodes[0].label.startswith("D-12")


def test_enrich_uses_existing_contract_id_property():
    result = RelationExtractionResult(
        chunk_id="ch1",
        document_id="doc1",
        project_name="P",
        nodes=[
            ExtractedNode(
                node_id="n1",
                node_type=NodeType.DELIVERABLE,
                label="Training pack",
                properties={"contract_id": "d-12"},
                confidence=0.9,
            )
        ],
    )
    out = enrich_contract_ids_on_nodes(result)
    assert out.nodes[0].properties["contract_id"] == "D-12"
    assert "D-12" in out.nodes[0].label


def test_enrich_from_numbered_deliverable_table_hash_column():
    chunk = """
CSG Deliverables.
#	Deliverable Name	Description / Content	T-Mobile Sign-Off Required
11	CSG PREP Configuration	Configuration for mediation.
12	CSG Core Product deployment	Installation of CSG core product in Lab, Staging, and Production.
14	Training Courses	Instructor-led remote training (End User, Admin, Mediation, Exchange).
"""
    result = RelationExtractionResult(
        chunk_id="ch1",
        document_id="doc1",
        project_name="TMO LCR",
        nodes=[
            ExtractedNode(
                node_id="n1",
                node_type=NodeType.DELIVERABLE,
                label="CSG Core Product deployment",
                confidence=0.9,
            ),
            ExtractedNode(
                node_id="n2",
                node_type=NodeType.DELIVERABLE,
                label="Training Courses",
                confidence=0.9,
            ),
            ExtractedNode(
                node_id="n3",
                node_type=NodeType.DELIVERABLE,
                # Description text must NOT bind to D-12/D-14 via containment
                label="Installation of CSG core product in Lab, Staging, and Production",
                confidence=0.9,
            ),
        ],
    )
    out = enrich_contract_ids_on_nodes(result, chunk)
    by_id = {n.node_id: n for n in out.nodes}
    assert by_id["n1"].properties["contract_id"] == "D-12"
    assert by_id["n1"].label.startswith("D-12")
    assert by_id["n2"].properties["contract_id"] == "D-14"
    assert by_id["n3"].properties.get("contract_id") is None


def test_enrich_activity_ignores_ambient_table_and_bare_property():
    chunk = """
CSG Deliverables.
# Deliverable Name
1 Project Schedule
12 CSG Core Product deployment
"""
    result = RelationExtractionResult(
        chunk_id="ch1",
        document_id="doc1",
        project_name="TMO LCR",
        nodes=[
            ExtractedNode(
                node_id="n1",
                node_type=NodeType.ACTIVITY,
                label="Mediation EDRs interface",
                properties={"contract_id": "1"},
                confidence=0.9,
            )
        ],
    )
    out = enrich_contract_ids_on_nodes(result, chunk)
    assert out.nodes[0].properties.get("contract_id") is None
    assert not out.nodes[0].label.startswith("D-")


def test_filter_noise_drops_raci_role_and_edges():
    result = RelationExtractionResult(
        chunk_id="ch1",
        document_id="doc1",
        project_name="P",
        nodes=[
            ExtractedNode(
                node_id="n1",
                node_type=NodeType.ROLE,
                label="Responsible",
                confidence=0.9,
            ),
            ExtractedNode(
                node_id="n2",
                node_type=NodeType.DELIVERABLE,
                label="CSG Exchange",
                confidence=0.9,
            ),
        ],
        edges=[
            ExtractedEdge(
                edge_type=EdgeType.EXTRACTED_FROM,
                source_id="n1",
                target_id=CHUNK_SOURCE_ID,
                confidence=0.9,
            ),
            ExtractedEdge(
                edge_type=EdgeType.EXTRACTED_FROM,
                source_id="n2",
                target_id=CHUNK_SOURCE_ID,
                confidence=0.9,
            ),
        ],
    )
    out = filter_noise_extracted_nodes(result)
    assert [n.node_id for n in out.nodes] == ["n2"]
    assert len(out.edges) == 1
    assert out.edges[0].source_id == "n2"


def test_label_with_contract_id_idempotent():
    assert label_with_contract_id("D-12 Training", "D-12") == "D-12 Training"
    assert extract_contract_ids("Deliverable 12") == {"D-12"}
