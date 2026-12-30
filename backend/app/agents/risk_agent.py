"""Phase 6.2 risk identification agent (Ollama native /api/chat)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.config import settings
from app.models.risk_agent import RiskCandidateDraft, RiskCandidateSet, ScopeImpact
from app.services.query_intent_service import (
    resolve_intent_ollama_base_url,
    strip_reasoning_traces,
)

logger = logging.getLogger(__name__)


class RiskAgentError(RuntimeError):
    """The model call failed or its reply was unusable (distinct from 'no new risks')."""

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


async def _chat(system: str, user: str) -> str:
    """
    One Ollama /api/chat call, no retries.

    Uses the native endpoint because the OpenAI-compatible one ignores num_ctx and
    falls back to the server default, which truncates the system prompt.
    """
    model = _risk_agent_model()
    timeout = settings.RISK_AGENT_TIMEOUT_SECONDS
    num_ctx = int(settings.OLLAMA_NUM_CTX or 0)
    max_tokens = int(settings.RISK_AGENT_MAX_TOKENS)
    options: Dict[str, Any] = {"temperature": 0.1, "num_predict": max_tokens}
    if num_ctx > 0:
        options["num_ctx"] = num_ctx

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": options,
    }
    url = f"{resolve_intent_ollama_base_url()}/api/chat"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as exc:
        raise RiskAgentError(
            f"Risk analysis timed out after {timeout:g}s (model={model}). No result was produced."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise RiskAgentError(
            f"Ollama returned HTTP {exc.response.status_code} for model={model}: "
            f"{exc.response.text[:200]}"
        ) from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise RiskAgentError(f"Risk analysis call failed (model={model}): {exc}") from exc

    prompt_tokens = data.get("prompt_eval_count")
    done_reason = data.get("done_reason")
    logger.info(
        "Risk agent model=%s prompt_tokens=%s reply_tokens=%s num_ctx=%s done_reason=%s",
        model,
        prompt_tokens,
        data.get("eval_count"),
        num_ctx or "server default",
        done_reason,
    )
    if num_ctx and prompt_tokens and prompt_tokens + max_tokens > num_ctx:
        logger.warning(
            "Risk agent prompt (%s) plus reply limit (%s) exceeds num_ctx=%s; raise OLLAMA_NUM_CTX",
            prompt_tokens,
            max_tokens,
            num_ctx,
        )

    if done_reason == "length":
        raise RiskAgentError(
            f"The model reached its {max_tokens}-token reply limit before finishing "
            f"(model={model}). Raise RISK_AGENT_MAX_TOKENS or use a faster model."
        )
    content = ((data.get("message") or {}).get("content") or "").strip()
    if not content:
        raise RiskAgentError(f"The model returned an empty reply (model={model}).")
    return content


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

    return parse_candidate_set(await _chat(system, user))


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
    """Parse the model reply; an unusable reply raises instead of reading as 'no risks'."""
    text = strip_reasoning_traces(raw or "")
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
            except json.JSONDecodeError as exc:
                raise RiskAgentError("The model's reply was not valid JSON.") from exc
        else:
            raise RiskAgentError("The model's reply contained no JSON.")

    if isinstance(data, list):
        data = {"candidates": data}
    if not isinstance(data, dict) or not isinstance(data.get("candidates"), list):
        raise RiskAgentError("The model's reply had no 'candidates' list.")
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
