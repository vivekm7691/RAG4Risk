"""Unit tests for status-report PowerPoint parsing helpers."""

from app.models.document import DocumentType
from app.models.graph import SEMANTIC_NODES_BY_DOCUMENT_TYPE
from app.services.powerpoint_parser import extract_reporting_period


def test_extract_reporting_period_from_table_key():
    rows = [
        {
            "text": "Reporting Period: 12/09/2026, Overall RAG: GREEN",
            "metadata": {
                "block_type": "table_row",
                "Reporting Period": "12/09/2026",
                "Overall RAG": "GREEN",
            },
        },
        {
            "text": "EC: some summary bullet",
            "metadata": {"block_type": "bullet", "section": "Summary"},
        },
    ]
    assert extract_reporting_period(rows) == "12/09/2026"


def test_extract_reporting_period_from_prose_when_no_key():
    rows = [
        {
            "text": "Reporting Period: 09-Dec-2026",
            "metadata": {"block_type": "bullet"},
        }
    ]
    assert extract_reporting_period(rows) == "09-Dec-2026"


def test_extract_reporting_period_missing():
    rows = [
        {
            "text": "EC: no period here",
            "metadata": {"block_type": "bullet", "section": "Summary"},
        }
    ]
    assert extract_reporting_period(rows) is None


def test_status_report_document_type_exists():
    assert DocumentType.STATUS_REPORT.value == "status report"


def test_status_report_has_no_llm_extract_allowlist():
    """Phase 6.1: status reports stay structural-only in graph sync."""
    assert DocumentType.STATUS_REPORT.value not in SEMANTIC_NODES_BY_DOCUMENT_TYPE
