"""Unit tests for the Phase 6.2 risk agent model call and failure reporting."""

import json

import httpx
import pytest
from fastapi import HTTPException

from app.agents import risk_agent
from app.agents.risk_agent import RiskAgentError, parse_candidate_set, run_risk_identification

_REAL_CLIENT = httpx.AsyncClient


def _mock_ollama(monkeypatch, handler):
    calls = []

    def _record(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    monkeypatch.setattr(
        risk_agent.httpx,
        "AsyncClient",
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(_record), **kw),
    )
    return calls


def _reply(content: str, done_reason: str = "stop"):
    return lambda _req: httpx.Response(
        200,
        json={
            "message": {"content": content},
            "done_reason": done_reason,
            "prompt_eval_count": 100,
            "eval_count": 10,
        },
    )


async def _run():
    return await run_risk_identification(
        project_name="Demo", reporting_period=None, claim_chunks=[], tool_context=""
    )


async def test_request_sets_context_window_and_reply_limit(monkeypatch):
    monkeypatch.setattr(risk_agent.settings, "OLLAMA_NUM_CTX", 16384)
    monkeypatch.setattr(risk_agent.settings, "RISK_AGENT_MAX_TOKENS", 4096)
    calls = _mock_ollama(monkeypatch, _reply('{"candidates": []}'))

    result = await _run()

    assert result.candidates == []
    assert len(calls) == 1
    assert calls[0].url.path == "/api/chat"
    options = json.loads(calls[0].content)["options"]
    assert options["num_ctx"] == 16384
    assert options["num_predict"] == 4096


async def test_timeout_raises_without_retry(monkeypatch):
    def _timeout(request):
        raise httpx.ReadTimeout("", request=request)

    calls = _mock_ollama(monkeypatch, _timeout)
    with pytest.raises(RiskAgentError, match="timed out"):
        await _run()
    assert len(calls) == 1


async def test_http_error_raises(monkeypatch):
    _mock_ollama(monkeypatch, lambda _req: httpx.Response(404, text="model not found"))
    with pytest.raises(RiskAgentError, match="404"):
        await _run()


async def test_reply_limit_reached_raises(monkeypatch):
    _mock_ollama(monkeypatch, _reply('{"candidates": [', done_reason="length"))
    with pytest.raises(RiskAgentError, match="RISK_AGENT_MAX_TOKENS"):
        await _run()


async def test_empty_reply_raises(monkeypatch):
    _mock_ollama(monkeypatch, _reply(""))
    with pytest.raises(RiskAgentError, match="empty"):
        await _run()


@pytest.mark.parametrize("raw", ["no json here", "{not: valid}", '{"risks": []}'])
def test_unusable_reply_raises(raw):
    with pytest.raises(RiskAgentError):
        parse_candidate_set(raw)


def test_reasoning_is_stripped_before_parsing():
    raw = '<think>maybe {"candidates": "x"}</think>{"candidates": []}'
    assert parse_candidate_set(raw).candidates == []


async def test_prompt_uses_short_ids_and_reply_gets_real_ones(monkeypatch):
    doc = "11111111-1111-4111-8111-111111111111"
    chunk_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    chunk_b = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    node = f"mls:{doc}:{chunk_a}:sample_test_complete"
    reply = {
        "candidates": [
            {
                "description": "Synthetic risk",
                "source_chunk_ids": ["src-B", "src-B", "src-ZZ"],
                "impacts": [
                    {"node_id": "node-A", "label": "Sample test complete"},
                    {"node_id": "node-ZZ", "label": "Made up"},
                    {"node_id": None, "label": "No node"},
                ],
            }
        ]
    }
    calls = _mock_ollama(monkeypatch, _reply(json.dumps(reply)))

    result = await run_risk_identification(
        project_name="Demo",
        reporting_period=None,
        claim_chunks=[
            {"text": "First synthetic claim", "metadata": {"chunk_id": chunk_a, "slide_number": 1}},
            {"text": "Second synthetic claim", "metadata": {"chunk_id": chunk_b, "slide_number": 2}},
        ],
        tool_context=f"REGISTER_HIT score=0.5: sample\nSCOPE_SEED id={node}\n  ADDRESSED_BY r1: sample",
    )

    prompt = json.loads(calls[0].content)["messages"][1]["content"]
    assert not any(real in prompt for real in (doc, chunk_a, chunk_b))
    assert "First synthetic claim" in prompt and "Second synthetic claim" in prompt
    assert "SCOPE_SEED id=node-A name=mls:sample_test_complete\n  ADDRESSED_BY r1: sample" in prompt

    draft = result.candidates[0]
    assert draft.source_chunk_ids == [chunk_b]
    assert [i.node_id for i in draft.impacts] == [node, None, None]


def test_claim_labels_have_no_digits_and_mark_completed_milestones():
    rows = [
        {
            "text": f"#: {n}, Milestones: Sample {n}",
            "metadata": {"chunk_id": f"id-{n}", "block_type": "table_row", "#": str(n), "Milestones": f"Sample {n}"},
        }
        for n in range(1, 29)
    ]
    rows[0]["metadata"]["Actual"] = "06/06"
    rows[1]["metadata"]["Actual"] = "-"
    rows[2]["metadata"]["Color"] = "Blue"
    rows[3]["metadata"]["Color"] = "Grey"
    rows[4]["metadata"].update(Color="Grey", Actual="07/01")  # done, colour not updated

    text, ids = risk_agent._format_claims(rows)

    assert list(ids)[:2] == ["src-A", "src-B"] and list(ids)[25:28] == ["src-Z", "src-AA", "src-AB"]
    assert not any(ch.isdigit() for label in ids for ch in label)
    assert text.count("state=COMPLETED") == 3
    assert text.count("state=NOT_STARTED") == 1
    assert "chunk_id=src-A slide=None block_type=table_row state=COMPLETED" in text


async def test_analyze_route_reports_agent_failure(monkeypatch):
    from app.api.routes import risks
    from app.models.risk_agent import AnalyzeRequest

    async def _fail(**_kwargs):
        raise RiskAgentError("Risk analysis timed out")

    monkeypatch.setattr(risks.settings, "RISK_AGENT_ENABLED", True)
    monkeypatch.setattr(risks.rcs, "analyze_document", _fail)
    with pytest.raises(HTTPException) as err:
        await risks.analyze_status_report(AnalyzeRequest(project_name="Demo", document_id="doc-1"))
    assert err.value.status_code == 502
    assert "timed out" in err.value.detail
