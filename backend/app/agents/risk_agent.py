"""Phase 6.2 risk identification agent (Ollama OpenAI-compatible)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from app.config import settings
from app.models.risk_agent import RiskCandidateDraft, RiskCandidateSet, ScopeImpact

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "risk_agent_system.md"
_JSON_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def load_system_prompt() -> str:
    if _PROMPT_PATH.is_file():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return "Identify new project risks from status-report claims. Return JSON only."


def _risk_agent_model() -> str:
    return (
        (settings.RISK_AGENT_MODEL or "").strip()
        or (settings.INTENT_LLM_MODEL or "").strip()
        or settings.OLLAMA_MODEL
    )


def _ollama_base() -> str:
    base = (settings.INTENT_LLM_BASE_URL or settings.OLLAMA_BASE_URL or "").rstrip("/")
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


async def run_risk_identification(
    *,
    project_name: str,
    reporting_period: Optional[str],
    claim_chunks: List[Dict[str, Any]],
    tool_context: str,
) -> RiskCandidateSet:
    """
    Single analyze pass: system prompt + claims + pre-fetched tool context → structured candidates.
    """
    system = load_system_prompt()
    claims_block = _format_claims(claim_chunks)
    user = (
        f"Project: {project_name}\n"
        f"Reporting period: {reporting_period or 'unknown'}\n\n"
        f"## Pre-fetched register / graph context\n{tool_context or '(none)'}\n\n"
        f"## Status-report claims\n{claims_block}\n\n"
        "Return JSON of the form:\n"
        '{"candidates":[{"description":"...","severity":"medium","category":null,'
        '"owner":null,"mitigation":null,"rationale":"...","confidence":0.0,'
        '"discovery_source":"impact_scan","source_slide":1,"source_chunk_ids":["..."],'
        '"impacts":[{"node_id":null,"node_type":"Milestone","label":"...","edge_hint":"ADDRESSES"}]}]}\n'
        "Only include true new risks. Empty candidates array is allowed."
    )

    client = AsyncOpenAI(base_url=_ollama_base(), api_key="ollama")
    model = _risk_agent_model()
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
            timeout=settings.RISK_AGENT_TIMEOUT_SECONDS,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.warning("Risk agent LLM call failed: %s", exc)
        return RiskCandidateSet(candidates=[])

    return parse_candidate_set(raw)


def _format_claims(chunks: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for i, ch in enumerate(chunks):
        meta = ch.get("metadata") or {}
        cid = meta.get("chunk_id") or ch.get("chunk_id") or f"idx-{i}"
        slide = meta.get("slide_number")
        btype = meta.get("block_type")
        text = (ch.get("text") or "").strip()
        lines.append(f"- chunk_id={cid} slide={slide} block_type={btype}\n  {text}")
    return "\n".join(lines) if lines else "(no claims)"


def parse_candidate_set(raw: str) -> RiskCandidateSet:
    text = (raw or "").strip()
    m = _JSON_FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # try to find outermost object
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                logger.warning("Risk agent returned non-JSON")
                return RiskCandidateSet(candidates=[])
        else:
            return RiskCandidateSet(candidates=[])

    if isinstance(data, list):
        data = {"candidates": data}
    try:
        return RiskCandidateSet.model_validate(data)
    except Exception:
        # best-effort coerce
        cands: List[RiskCandidateDraft] = []
        for item in data.get("candidates") or []:
            if not isinstance(item, dict) or not item.get("description"):
                continue
            impacts = []
            for imp in item.get("impacts") or []:
                if isinstance(imp, dict):
                    try:
                        impacts.append(ScopeImpact.model_validate(imp))
                    except Exception:
                        continue
            cands.append(
                RiskCandidateDraft(
                    description=str(item["description"]),
                    severity=item.get("severity"),
                    category=item.get("category"),
                    owner=item.get("owner"),
                    mitigation=item.get("mitigation"),
                    rationale=str(item.get("rationale") or ""),
                    confidence=float(item.get("confidence") or 0.5),
                    discovery_source=item.get("discovery_source") or "impact_scan",
                    source_slide=item.get("source_slide"),
                    source_chunk_ids=list(item.get("source_chunk_ids") or []),
                    impacts=impacts,
                )
            )
        return RiskCandidateSet(candidates=cands)
