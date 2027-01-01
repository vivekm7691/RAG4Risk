"""Phase 6.2 risk candidate review API."""

from __future__ import annotations

import io
import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from app.agents.risk_agent import RiskAgentError
from app.config import settings
from app.models.risk_agent import (
    AnalyzeRequest,
    AnalyzeResponse,
    ApproveCandidateRequest,
    PromoteResult,
    RejectCandidateRequest,
    RiskCandidateRecord,
)
from app.services import risk_candidate_service as rcs

logger = logging.getLogger(__name__)

router = APIRouter()


def _require_agent_enabled() -> None:
    if not settings.RISK_AGENT_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Risk agent is disabled (RISK_AGENT_ENABLED=false)",
        )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_status_report(body: AnalyzeRequest) -> AnalyzeResponse:
    _require_agent_enabled()
    try:
        return await rcs.analyze_document(
            project_name=body.project_name.strip(),
            document_id=body.document_id.strip(),
        )
    except RiskAgentError as exc:
        logger.warning("analyze failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("analyze failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/candidates", response_model=List[RiskCandidateRecord])
async def list_candidates(
    project_name: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
) -> List[RiskCandidateRecord]:
    return rcs.list_candidates(project_name=project_name, status=status_filter)


@router.get("/candidates/{candidate_id}", response_model=RiskCandidateRecord)
async def get_candidate(candidate_id: str) -> RiskCandidateRecord:
    rec = rcs.get_candidate(candidate_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return rec


@router.post("/candidates/{candidate_id}/approve", response_model=PromoteResult)
async def approve_candidate(
    candidate_id: str, body: Optional[ApproveCandidateRequest] = None
) -> PromoteResult:
    _require_agent_enabled()
    try:
        return await rcs.approve_candidate(candidate_id, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("approve failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/candidates/{candidate_id}/reject", response_model=RiskCandidateRecord)
async def reject_candidate(
    candidate_id: str, body: RejectCandidateRequest
) -> RiskCandidateRecord:
    _require_agent_enabled()
    try:
        return await rcs.reject_candidate(candidate_id, body.reviewer_note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/export")
async def export_approved_xlsx(project_name: str = Query(...)) -> StreamingResponse:
    """Export approved agent risks as a simple Risk Log–shaped workbook."""
    rows = rcs.list_candidates(project_name=project_name, status="approved")
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise HTTPException(status_code=500, detail="openpyxl not installed") from exc

    wb = Workbook()
    ws = wb.active
    ws.title = "Risk Log (Detailed Info)"
    headers = [
        "ID",
        "Description",
        "Severity",
        "Category",
        "Owner",
        "Mitigation",
        "Source",
        "Impacts",
    ]
    ws.append(headers)
    for i, r in enumerate(rows, start=1):
        impacts = "; ".join(
            (x.label or x.node_id or "") for x in r.impacts if (x.label or x.node_id)
        )
        ws.append(
            [
                r.candidate_id[:8],
                r.description,
                r.severity or "",
                r.category or "",
                r.owner or "",
                r.mitigation or "",
                r.discovery_source,
                impacts,
            ]
        )

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    filename = f"risk_candidates_{project_name}.xlsx"
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
