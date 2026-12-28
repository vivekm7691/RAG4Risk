"""SQLite staging store for Phase 6.2 risk candidates."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import settings
from app.models.risk_agent import RiskCandidateDraft, RiskCandidateRecord, ScopeImpact


class RiskCandidateStore:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.RISK_CANDIDATE_DB_PATH
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        dir_path = os.path.dirname(self.db_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS risk_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    project_name TEXT NOT NULL,
                    source_document_id TEXT NOT NULL,
                    source_slide INTEGER,
                    source_chunk_ids TEXT,
                    description TEXT NOT NULL,
                    severity TEXT,
                    category TEXT,
                    owner TEXT,
                    mitigation TEXT,
                    rationale TEXT,
                    confidence REAL,
                    discovery_source TEXT,
                    impacts TEXT,
                    needs_scope INTEGER DEFAULT 0,
                    status TEXT NOT NULL,
                    duplicate_of_risk_id TEXT,
                    reviewer_note TEXT,
                    created_at TEXT,
                    decided_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_risk_candidates_project_status
                ON risk_candidates(project_name, status)
                """
            )
            conn.commit()
        finally:
            conn.close()

    def insert_pending(
        self,
        *,
        project_name: str,
        source_document_id: str,
        draft: RiskCandidateDraft,
        duplicate_of_risk_id: Optional[str] = None,
        status: str = "pending",
    ) -> RiskCandidateRecord:
        candidate_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        needs_scope = 1 if (not draft.impacts or all(not i.node_id for i in draft.impacts)) else 0
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO risk_candidates (
                    candidate_id, project_name, source_document_id, source_slide,
                    source_chunk_ids, description, severity, category, owner, mitigation,
                    rationale, confidence, discovery_source, impacts, needs_scope, status,
                    duplicate_of_risk_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    candidate_id,
                    project_name,
                    source_document_id,
                    draft.source_slide,
                    json.dumps(draft.source_chunk_ids or []),
                    draft.description,
                    draft.severity,
                    draft.category,
                    draft.owner,
                    draft.mitigation,
                    draft.rationale,
                    draft.confidence,
                    draft.discovery_source,
                    json.dumps([i.model_dump() for i in draft.impacts]),
                    needs_scope,
                    status,
                    duplicate_of_risk_id,
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return self.get(candidate_id)  # type: ignore[return-value]

    def get(self, candidate_id: str) -> Optional[RiskCandidateRecord]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM risk_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        finally:
            conn.close()
        return self._row_to_record(row) if row else None

    def list(
        self,
        *,
        project_name: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[RiskCandidateRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if project_name:
            clauses.append("project_name = ?")
            params.append(project_name)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM risk_candidates {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
        finally:
            conn.close()
        return [self._row_to_record(r) for r in rows]

    def update_status(
        self,
        candidate_id: str,
        *,
        status: str,
        reviewer_note: Optional[str] = None,
        patch: Optional[Dict[str, Any]] = None,
    ) -> Optional[RiskCandidateRecord]:
        patch = patch or {}
        fields = ["status = ?", "decided_at = ?"]
        params: List[Any] = [status, datetime.utcnow().isoformat()]
        if reviewer_note is not None:
            fields.append("reviewer_note = ?")
            params.append(reviewer_note)
        for key in (
            "description",
            "severity",
            "category",
            "owner",
            "mitigation",
        ):
            if key in patch and patch[key] is not None:
                fields.append(f"{key} = ?")
                params.append(patch[key])
        if "impacts" in patch and patch["impacts"] is not None:
            fields.append("impacts = ?")
            params.append(json.dumps(patch["impacts"]))
            needs = 0 if patch["impacts"] else 1
            fields.append("needs_scope = ?")
            params.append(needs)
        params.append(candidate_id)
        conn = self._connect()
        try:
            conn.execute(
                f"UPDATE risk_candidates SET {', '.join(fields)} WHERE candidate_id = ?",
                params,
            )
            conn.commit()
        finally:
            conn.close()
        return self.get(candidate_id)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RiskCandidateRecord:
        impacts_raw = json.loads(row["impacts"] or "[]")
        chunks = json.loads(row["source_chunk_ids"] or "[]")
        return RiskCandidateRecord(
            candidate_id=row["candidate_id"],
            project_name=row["project_name"],
            source_document_id=row["source_document_id"],
            source_slide=row["source_slide"],
            source_chunk_ids=chunks,
            description=row["description"],
            severity=row["severity"],
            category=row["category"],
            owner=row["owner"],
            mitigation=row["mitigation"],
            rationale=row["rationale"],
            confidence=float(row["confidence"] or 0),
            discovery_source=row["discovery_source"] or "impact_scan",
            impacts=[ScopeImpact.model_validate(i) for i in impacts_raw],
            needs_scope=bool(row["needs_scope"]),
            status=row["status"],
            duplicate_of_risk_id=row["duplicate_of_risk_id"],
            reviewer_note=row["reviewer_note"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )
