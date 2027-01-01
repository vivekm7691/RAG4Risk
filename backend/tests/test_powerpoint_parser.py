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


def test_milestone_colors_are_read_and_legend_is_skipped(tmp_path):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_THEME_COLOR
    from pptx.util import Inches

    from app.services.powerpoint_parser import PowerPointParser

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fills = [None, "0070C0", "FFC000", "FF0000", "00B050", "A7A9AC", None, "FFFFFF", None, None]
    table = slide.shapes.add_table(
        len(fills), 4, Inches(1), Inches(1), Inches(6), Inches(3)
    ).table
    for col, name in enumerate(["#", "Milestones", "Target", ""]):
        table.cell(0, col).text = name
    for row, color in enumerate(fills[1:], start=1):
        for col, value in enumerate([str(row), f"Sample milestone {row}", "08/14"]):
            table.cell(row, col).text = value
        if color:
            fill = table.cell(row, 3).fill
            fill.solid()
            fill.fore_color.rgb = RGBColor.from_string(color)
    for row, brightness in ((8, -0.35), (9, 0)):  # theme white: darkened to grey, then plain
        fill = table.cell(row, 3).fill
        fill.solid()
        fill.fore_color.theme_color = MSO_THEME_COLOR.BACKGROUND_1
        fill.fore_color.brightness = brightness
    legend = slide.shapes.add_textbox(Inches(1), Inches(6), Inches(6), Inches(1))
    legend.text_frame.text = "Red: Go-Live Threatened.\nYellow: Delayed\nBlue: Complete"
    path = tmp_path / "deck.pptx"
    prs.save(path)

    rows = PowerPointParser().parse(str(path), DocumentType.STATUS_REPORT)["rows"]

    assert len(rows) == 9  # table rows only, no legend
    assert [r["metadata"].get("Color") for r in rows] == [
        "Blue", "Yellow", "Red", "Green", "Grey", None, None, "Grey", None,
    ]
    assert rows[1]["text"] == "#: 2, Milestones: Sample milestone 2, Target: 08/14, Color: Yellow"


def test_status_report_document_type_exists():
    assert DocumentType.STATUS_REPORT.value == "status report"


def test_status_report_has_no_llm_extract_allowlist():
    """Phase 6.1: status reports stay structural-only in graph sync."""
    assert DocumentType.STATUS_REPORT.value not in SEMANTIC_NODES_BY_DOCUMENT_TYPE
