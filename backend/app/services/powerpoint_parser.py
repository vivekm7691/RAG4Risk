"""PowerPoint parsing service for weekly status reports (.pptx)

Emits one row per table row / bullet rather than one row per slide, so that
candidate risks are embedded at the same granularity as risk register rows.
"""

from typing import List, Dict, Any, Optional
import colorsys
import re

from pptx import Presentation
from pptx.enum.dml import MSO_COLOR_TYPE, MSO_FILL, MSO_THEME_COLOR
from pptx.enum.shapes import MSO_SHAPE_TYPE

from app.models.document import DocumentType as DocType

EMU_PER_INCH = 914400

# Shapes whose top coordinates fall in the same band are ordered left-to-right.
# Hand-built dashboards misalign side-by-side columns by a few hundredths of an inch.
TOP_BAND_INCHES = 0.25

_LEGEND_LINE = re.compile(r"^\s*(red|yellow|amber|green|blue|gr[ae]y|white)\s*:", re.IGNORECASE)
_VALUE_LIKE = re.compile(
    r"^\s*(\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?|\d{1,2}-[A-Za-z]{3}|TBD|-|N/?A)\s*$",
    re.IGNORECASE,
)
_RISK_REF = re.compile(r"risk\s*#?\s*(\d+)", re.IGNORECASE)
_REPORTING_PERIOD_TEXT = re.compile(
    r"reporting\s*period\s*[:\-]\s*([^\n,;]+)",
    re.IGNORECASE,
)
_REPORTING_PERIOD_KEYS = frozenset(
    {
        "reporting period",
        "reporting_period",
        "report period",
        "period",
        "week ending",
        "week of",
        "as of",
    }
)

_MAX_HEADING_CHARS = 80


def extract_reporting_period(rows: List[Dict[str, Any]]) -> Optional[str]:
    """
    Find the dashboard reporting period from parsed status-report rows.

    Prefers structured table keys (e.g. ``Reporting Period``), then prose.
    """
    for row in rows:
        metadata = row.get("metadata") or {}
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            if key.strip().lower() not in _REPORTING_PERIOD_KEYS:
                continue
            period = value.strip()
            if period:
                return period

    for row in rows:
        text = row.get("text") or ""
        match = _REPORTING_PERIOD_TEXT.search(text)
        if match:
            period = match.group(1).strip()
            if period:
                return period
    return None


class PowerPointParser:
    """Parser for PowerPoint files (.pptx) - weekly status reports"""

    def __init__(self):
        """Initialize the PowerPoint parser"""
        pass

    def parse(self, file_path: str, document_type: DocType) -> Dict[str, Any]:
        """
        Parse a PowerPoint file and extract rows with metadata

        Args:
            file_path: Path to the .pptx file
            document_type: Type of document ('status report')

        Returns:
            Dictionary containing:
                - rows: List of row objects with text and metadata
                - metadata: File-level metadata (slide count, row count,
                  reporting_period when found)

        Raises:
            ValueError: If file is not a valid .pptx file or document_type is invalid
        """
        if document_type != DocType.STATUS_REPORT:
            raise ValueError(
                f"PowerPoint parser only supports 'status report' document type, "
                f"got: {document_type.value}"
            )

        try:
            presentation = Presentation(file_path)

            all_rows: List[Dict[str, Any]] = []
            for slide_number, slide in enumerate(presentation.slides, start=1):
                all_rows.extend(self._parse_slide(slide, slide_number))
                all_rows.extend(self._parse_notes(slide, slide_number))

            reporting_period = extract_reporting_period(all_rows)
            if reporting_period:
                for row in all_rows:
                    row.setdefault("metadata", {})["reporting_period"] = reporting_period

            file_metadata: Dict[str, Any] = {
                "document_type": document_type.value,
                "total_slides": len(presentation.slides),
                "total_rows": len(all_rows),
            }
            if reporting_period:
                file_metadata["reporting_period"] = reporting_period

            return {
                "rows": all_rows,
                "metadata": file_metadata,
            }

        except Exception as e:
            raise ValueError(f"Failed to parse PowerPoint file: {str(e)}")

    # ------------------------------------------------------------------
    # Slide traversal
    # ------------------------------------------------------------------

    def _parse_slide(self, slide, slide_number: int) -> List[Dict[str, Any]]:
        """Walk one slide in reading order, tracking the section heading in effect"""
        rows: List[Dict[str, Any]] = []
        heading: Optional["_Heading"] = None

        for shape in self._reading_order(slide):
            if self._is_decoration(shape):
                continue

            if shape.has_table:
                section = heading.label_for(_inches(shape.left)) if heading else None
                rows.extend(self._parse_table(shape, slide_number, section))
                continue

            if not shape.has_text_frame:
                continue

            text = shape.text_frame.text.strip()
            if not text or self._is_legend(text):
                continue

            candidate_heading = self._as_heading(shape, text)
            if candidate_heading is not None:
                heading = candidate_heading
                continue

            section = heading.label_for(_inches(shape.left)) if heading else None
            rows.extend(self._parse_text_frame(shape, slide_number, section))

        return rows

    def _reading_order(self, slide) -> List[Any]:
        """
        Sort shapes into visual reading order.

        slide.shapes yields XML z-order, which reflects how the deck was built
        rather than how it reads. Groups are flattened because python-pptx does
        not descend into them.
        """
        def sort_key(shape):
            return (
                round(_inches(shape.top) / TOP_BAND_INCHES),
                _inches(shape.left),
            )

        return sorted(self._flatten(slide.shapes), key=sort_key)

    def _flatten(self, shapes):
        """Yield leaf shapes, descending into group shapes"""
        for shape in shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from self._flatten(shape.shapes)
            else:
                yield shape

    # ------------------------------------------------------------------
    # Classification helpers
    # ------------------------------------------------------------------

    def _is_decoration(self, shape) -> bool:
        """Slide numbers and background shapes carry no content"""
        if not shape.is_placeholder:
            return False
        try:
            placeholder_type = shape.placeholder_format.type
        except (ValueError, AttributeError):
            return False
        return placeholder_type is not None and "SLIDE_NUMBER" in str(placeholder_type)

    def _is_legend(self, text: str) -> bool:
        """RAG colour keys repeat on every deck and add no project signal"""
        lines = [line for line in text.splitlines() if line.strip()]
        return bool(lines) and all(_LEGEND_LINE.match(line) for line in lines)

    def _as_heading(self, shape, text: str) -> Optional["_Heading"]:
        """
        Treat short single-line text as a section heading.

        Dashboard authors often put several column headings in one shape
        separated by tabs, so a heading can carry more than one label.
        """
        if "\n" in text or len(text) > _MAX_HEADING_CHARS:
            return None
        parts = [part.strip() for part in text.split("\t") if part.strip()]
        if not parts:
            return None
        return _Heading(parts, _inches(shape.left), _inches(shape.width))

    # ------------------------------------------------------------------
    # Content extraction
    # ------------------------------------------------------------------

    def _parse_text_frame(
        self,
        shape,
        slide_number: int,
        section: Optional[str],
    ) -> List[Dict[str, Any]]:
        """One row per paragraph - each bullet is a discrete status claim"""
        rows: List[Dict[str, Any]] = []

        for paragraph in shape.text_frame.paragraphs:
            line = paragraph.text.strip()
            if not line:
                continue

            metadata = {
                "slide_number": slide_number,
                "section": section,
                "shape_name": shape.name,
                "block_type": "bullet",
                "indent_level": paragraph.level,
            }
            risk_refs = sorted(set(_RISK_REF.findall(line)))
            if risk_refs:
                metadata["risk_refs"] = risk_refs

            rows.append({"text": line, "metadata": metadata})

        return rows

    def _parse_table(
        self,
        shape,
        slide_number: int,
        section: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Emit one row per table row, or a single row for key/value tables"""
        full_grid = self._read_grid(shape.table)
        # Read before the text-less colour column is dropped
        colors = self._row_colors(shape.table, full_grid)
        grid = self._drop_empty_columns(full_grid)
        if not grid:
            return []

        base_metadata = {
            "slide_number": slide_number,
            "section": section,
            "shape_name": shape.name,
        }

        if self._is_key_value_table(grid):
            facts = {row[0].strip(): row[1].strip() for row in grid if row[0].strip()}
            return [{
                "text": ", ".join(f"{k}: {v}" for k, v in facts.items() if v),
                "metadata": {**base_metadata, "block_type": "status_table", **facts},
            }]

        header = [cell.strip() for cell in grid[0]]
        if section is None and header:
            # No heading governs this table; its widest column name is the
            # best label available and beats leaving the section unset.
            base_metadata["section"] = max(header, key=len) or None
            base_metadata["section_source"] = "table_header"

        rows: List[Dict[str, Any]] = []
        for row_number, raw_cells in enumerate(grid[1:], start=1):
            record = {
                name: value.strip()
                for name, value in zip(header, raw_cells)
                if name and value.strip()
            }
            if not record:
                continue
            if colors[row_number]:
                record.setdefault("Color", colors[row_number])

            metadata = {
                **base_metadata,
                "block_type": "table_row",
                "table_row_number": row_number,
                "revised": any(" -> " in cell for cell in raw_cells),
                **record,
            }
            risk_refs = sorted({
                ref for cell in raw_cells for ref in _RISK_REF.findall(cell)
            })
            if risk_refs:
                metadata["risk_refs"] = risk_refs

            rows.append({
                "text": ", ".join(f"{k}: {v}" for k, v in record.items()),
                "metadata": metadata,
            })

        return rows

    def _read_grid(self, table) -> List[List[str]]:
        """
        Read a table into a dense grid.

        Non-origin halves of a merged cell repeat the grid position with empty
        text, so they are blanked rather than duplicated.
        """
        column_count = len(table.columns)
        grid: List[List[str]] = []

        for row_index in range(len(table.rows)):
            row: List[str] = []
            for column_index in range(column_count):
                cell = table.cell(row_index, column_index)
                row.append("" if cell.is_spanned else _normalize_cell(cell.text))
            grid.append(row)

        return grid

    def _icon_columns(self, grid: List[List[str]]) -> List[int]:
        """Icon/trend/colour columns: a stub header with no text beneath it"""
        if not grid:
            return []
        return [
            index
            for index in range(len(grid[0]))
            if len(grid[0][index].strip()) <= 2
            and not any(row[index].strip() for row in grid[1:])
        ]

    def _drop_empty_columns(self, grid: List[List[str]]) -> List[List[str]]:
        """Discard columns that carry no text"""
        drop = set(self._icon_columns(grid))
        return [
            [cell for index, cell in enumerate(row) if index not in drop]
            for row in grid
        ]

    def _row_colors(self, table, grid: List[List[str]]) -> List[Optional[str]]:
        """Status colour per table row, taken from the fill of its text-less cell"""
        columns = self._icon_columns(grid)
        return [
            next(
                (
                    color
                    for column_index in columns
                    if (color := _fill_color_name(table.cell(row_index, column_index)))
                ),
                None,
            )
            for row_index in range(len(grid))
        ]

    def _is_key_value_table(self, grid: List[List[str]]) -> bool:
        """
        Distinguish a two-column fact table from a two-column header+data table.

        table.first_row is set by the author and is unreliable in practice, so
        this inspects the left column instead: labels all the way down means
        key/value, a date or number means the first row was a header.
        """
        if not grid or len(grid[0]) != 2:
            return False
        return all(
            not _VALUE_LIKE.match(row[0])
            for row in grid
            if row[0].strip()
        )

    def _parse_notes(self, slide, slide_number: int) -> List[Dict[str, Any]]:
        """Speaker notes often carry caveats that never make it onto the slide"""
        if not slide.has_notes_slide:
            return []

        notes = slide.notes_slide.notes_text_frame.text.strip()
        if not notes:
            return []

        return [{
            "text": notes,
            "metadata": {
                "slide_number": slide_number,
                "section": "Speaker Notes",
                "block_type": "notes",
            },
        }]


class _Heading:
    """A section heading, possibly holding several tab-separated labels"""

    __slots__ = ("parts", "left", "width")

    def __init__(self, parts: List[str], left: float, width: float):
        self.parts = parts
        self.left = left
        self.width = width

    def label_for(self, left: float) -> Optional[str]:
        """Resolve the label governing a shape at the given horizontal offset"""
        if left < self.left - 0.1 or left > self.left + self.width:
            return None
        if len(self.parts) == 1:
            return self.parts[0]

        band_width = self.width / len(self.parts)
        index = int((left - self.left) / band_width) if band_width else 0
        return self.parts[max(0, min(len(self.parts) - 1, index))]


def _inches(emu: Optional[int]) -> float:
    """Shape offsets are EMU and are None on shapes inheriting from a layout"""
    return (emu or 0) / EMU_PER_INCH


def _fill_color_name(cell) -> Optional[str]:
    """Red/Yellow/Green/Blue/Grey for a cell fill; None for white, black or other theme fills"""
    fill = cell.fill
    if fill.type != MSO_FILL.SOLID:
        return None
    color = fill.fore_color
    if color.type == MSO_COLOR_TYPE.SCHEME:
        # PowerPoint's grey swatches are usually the white background, darkened
        if color.theme_color != MSO_THEME_COLOR.BACKGROUND_1:
            return None
        hue, saturation, value = 0.0, 0.0, 1 + min(color.brightness, 0)
    elif color.type == MSO_COLOR_TYPE.RGB:
        hue, saturation, value = colorsys.rgb_to_hsv(*(channel / 255 for channel in color.rgb))
    else:
        return None
    if value < 0.2:
        return None
    if saturation < 0.25:
        return "Grey" if 0.3 <= value <= 0.9 else None
    degrees = hue * 360
    if degrees < 20 or degrees >= 340:
        return "Red"
    if degrees < 70:
        return "Yellow"  # includes amber and orange
    if degrees < 170:
        return "Green"
    if degrees < 260:
        return "Blue"
    return None


def _normalize_cell(text: str) -> str:
    """
    Collapse in-cell line breaks into a revision arrow.

    Dashboard authors record slippage by stacking dates in one cell, so
    '28-Aug\\n16-Oct' means the target moved rather than two separate dates.
    """
    parts = [part.strip() for part in text.splitlines() if part.strip()]
    return " -> ".join(parts)
