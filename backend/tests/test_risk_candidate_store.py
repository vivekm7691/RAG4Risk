"""Unit tests for Phase 6.2 risk candidate SQLite store."""

from pathlib import Path

import pytest

from app.models.risk_agent import RiskCandidateDraft, ScopeImpact
from app.services.risk_candidate_store import RiskCandidateStore


def test_insert_list_approve_flow(tmp_path: Path):
    db = tmp_path / "risks.db"
    store = RiskCandidateStore(db_path=str(db))
    draft = RiskCandidateDraft(
        description="HA Test slip threatens go-live",
        severity="high",
        rationale="Red milestone",
        confidence=0.8,
        discovery_source="impact_scan",
        source_chunk_ids=["c1"],
        impacts=[ScopeImpact(label="HA Test Complete", node_type="Milestone")],
    )
    rec = store.insert_pending(
        project_name="Demo",
        source_document_id="doc-1",
        draft=draft,
    )
    assert rec.status == "pending"
    assert rec.needs_scope is True  # no node_id

    listed = store.list(project_name="Demo", status="pending")
    assert len(listed) == 1
    assert listed[0].candidate_id == rec.candidate_id

    updated = store.update_status(
        rec.candidate_id,
        status="approved",
        reviewer_note="ok",
        patch={
            "impacts": [
                {"node_id": "mls:x", "node_type": "Milestone", "label": "HA Test", "edge_hint": "ADDRESSES"}
            ]
        },
    )
    assert updated is not None
    assert updated.status == "approved"
    assert updated.impacts[0].node_id == "mls:x"
    assert updated.needs_scope is False


def test_parse_candidate_set_json():
    from app.agents.risk_agent import parse_candidate_set

    raw = """
    ```json
    {"candidates":[{"description":"New risk","confidence":0.7,"rationale":"yellow milestone","discovery_source":"impact_scan"}]}
    ```
    """
    parsed = parse_candidate_set(raw)
    assert len(parsed.candidates) == 1
    assert parsed.candidates[0].description == "New risk"


def test_system_prompt_includes_milestone_rules():
    from app.agents.risk_agent import load_system_prompt

    text = load_system_prompt()
    assert "Baseline" in text
    assert "Yellow" in text
    assert "depends on" in text.lower() or "Comments" in text
    assert "In-deck Issues" in text or "already identified on this status report" in text


def test_in_deck_issue_section_helpers():
    from app.services.risk_candidate_service import (
        chunk_looks_like_stated_risk,
        is_in_deck_issue_section,
    )

    assert is_in_deck_issue_section("Issues, risks and mitigation strategies, escalations")
    assert is_in_deck_issue_section("Key Risks")
    assert is_in_deck_issue_section("Escalations")
    assert not is_in_deck_issue_section("Accomplishments")
    assert not is_in_deck_issue_section(None)

    assert chunk_looks_like_stated_risk(
        {
            "text": "Avro CR delayed pending legal review",
            "metadata": {"section": "Issues / Risks"},
        }
    )
    assert chunk_looks_like_stated_risk(
        {"text": "Risk #12: vendor slip", "metadata": {"section": "Notes"}}
    )
    assert not chunk_looks_like_stated_risk(
        {"text": "Completed HA testing", "metadata": {"section": "Accomplishments"}}
    )


@pytest.mark.parametrize(
    "cited, expected",
    [
        (["done"], "completed-milestone:done"),
        (["done", "golive"], "completed-milestone:done"),
        (["done", "open"], None),  # past slip with an effect on an open milestone
        (["open"], None),
        (["golive"], None),
        (["open", "issue"], "status-report:issue"),
        (["unknown"], None),
        ([], None),
    ],
)
def test_candidate_blocked_by_its_evidence(cited, expected):
    from app.services.risk_candidate_service import _blocked_by_evidence

    def row(cid, name, **extra):
        meta = {"chunk_id": cid, "section": "Milestones", "block_type": "table_row", "Milestones": name}
        return {"text": name, "metadata": {**meta, **extra}}

    chunks = [
        row("done", "Sample spec delivered", Actual="06/06"),
        row("open", "Sample environment ready", Color="Yellow"),
        row("golive", "Go-Live"),
        {"text": "Issue: sample slip", "metadata": {"chunk_id": "issue", "section": "Issues, Risks"}},
    ]
    draft = RiskCandidateDraft(description="Synthetic risk", source_chunk_ids=cited)
    assert _blocked_by_evidence(draft, chunks) == expected


@pytest.mark.asyncio
async def test_same_document_duplicate_lexical():
    from app.models.risk_agent import RiskCandidateDraft
    from app.services.risk_candidate_service import _same_document_duplicate

    draft = RiskCandidateDraft(
        description="Avro CR delayed pending legal review of contract terms",
        severity="medium",
        rationale="already on deck",
        confidence=0.9,
        discovery_source="impact_scan",
    )
    chunks = [
        {
            "text": "Avro CR delayed pending legal review of contract terms and vendor response",
            "metadata": {
                "section": "Issues, risks and mitigation strategies, escalations",
                "chunk_id": "c-avro",
            },
        },
        {
            "text": "HA Test Complete is on track for next sprint",
            "metadata": {"section": "Milestones", "chunk_id": "c-ms"},
        },
    ]
    # Lexical path should hit without needing a real embedding model
    hit = await _same_document_duplicate(
        draft_embedding=[0.1, 0.2, 0.3],
        draft=draft,
        chunks=chunks,
        thresh=0.85,
    )
    assert hit == "status-report:c-avro"


@pytest.mark.asyncio
async def test_same_document_not_duplicate_unrelated():
    from app.models.risk_agent import RiskCandidateDraft
    from app.services import risk_candidate_service as rcs

    draft = RiskCandidateDraft(
        description="Unexpected database capacity constraint on billing cluster",
        severity="high",
        rationale="new signal from timeline",
        confidence=0.75,
        discovery_source="impact_scan",
    )
    chunks = [
        {
            "text": "Avro CR delayed pending legal review",
            "metadata": {
                "section": "Issues, risks and mitigation strategies",
                "chunk_id": "c-avro",
            },
        }
    ]

    class _FakeEmb:
        def generate_embeddings(self, texts):
            # Orthogonal unit vectors so cosine stays low vs draft
            out = []
            for i, _ in enumerate(texts):
                v = [0.0] * 8
                v[i % 8] = 1.0
                out.append(v)
            return out

    original = rcs._embedding
    rcs._embedding = _FakeEmb()
    try:
        hit = await rcs._same_document_duplicate(
            draft_embedding=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            draft=draft,
            chunks=chunks,
            thresh=0.85,
        )
        assert hit is None
    finally:
        rcs._embedding = original
