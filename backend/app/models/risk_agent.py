"""Pydantic models for Phase 6.2 risk agent candidates and API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ScopeImpact(BaseModel):
    node_id: Optional[str] = None
    node_type: Optional[str] = None
    label: Optional[str] = None
    edge_hint: Literal["ADDRESSES", "GAPS"] = "ADDRESSES"


class RiskCandidateDraft(BaseModel):
    """LLM / agent proposal before staging."""

    description: str
    severity: Optional[str] = None
    category: Optional[str] = None
    owner: Optional[str] = None
    mitigation: Optional[str] = None
    rationale: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    discovery_source: Literal["impact_scan", "explicit"] = "impact_scan"
    source_slide: Optional[int] = None
    source_chunk_ids: List[str] = Field(default_factory=list)
    impacts: List[ScopeImpact] = Field(default_factory=list)


class RiskCandidateSet(BaseModel):
    candidates: List[RiskCandidateDraft] = Field(default_factory=list)


class RiskCandidateRecord(BaseModel):
    candidate_id: str
    project_name: str
    source_document_id: str
    source_slide: Optional[int] = None
    source_chunk_ids: List[str] = Field(default_factory=list)
    description: str
    severity: Optional[str] = None
    category: Optional[str] = None
    owner: Optional[str] = None
    mitigation: Optional[str] = None
    rationale: Optional[str] = None
    confidence: float = 0.0
    discovery_source: str = "impact_scan"
    impacts: List[ScopeImpact] = Field(default_factory=list)
    needs_scope: bool = False
    status: str = "pending"
    duplicate_of_risk_id: Optional[str] = None
    reviewer_note: Optional[str] = None
    created_at: Optional[str] = None
    decided_at: Optional[str] = None


class AnalyzeRequest(BaseModel):
    project_name: str
    document_id: str


class AnalyzeResponse(BaseModel):
    project_name: str
    document_id: str
    staged: int
    suppressed_duplicates: int
    candidates: List[RiskCandidateRecord] = Field(default_factory=list)
    message: str = ""


class ApproveCandidateRequest(BaseModel):
    description: Optional[str] = None
    severity: Optional[str] = None
    category: Optional[str] = None
    owner: Optional[str] = None
    mitigation: Optional[str] = None
    impacts: Optional[List[ScopeImpact]] = None
    reviewer_note: Optional[str] = None


class RejectCandidateRequest(BaseModel):
    reviewer_note: str = Field(..., min_length=1)


class PromoteResult(BaseModel):
    candidate_id: str
    risk_node_id: str
    qdrant_point_id: Optional[str] = None
    edges_created: int = 0
