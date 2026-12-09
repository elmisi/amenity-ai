from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rich.cells import cell_len, chop_cells
from rich.text import Text
from textual import events
from textual.message import Message
from textual.widgets import DataTable

from .scanner import ScanItem
from .ui_status import status_cell


@dataclass(frozen=True)
class FileTableRow:
    key: str
    status: Text
    kind: str
    file: str
    category: str
    year: str


def _take_cells(parts: Iterable[str], width: int) -> list[str]:
    result: list[str] = []
    for part in parts:
        width -= cell_len(part)
        if width < 0:
            break
        result.append(part)
    return result


def truncate_middle(text: str, width: int) -> str:
    """Keep both ends of a filename within the terminal's column width."""
    if cell_len(text) <= width:
        return text
    if width <= 3:
        return "." * width

    left = (width - 3) // 2
    right = width - 3 - left
    parts = chop_cells(text, 1)
    prefix = _take_cells(parts, left)
    suffix = _take_cells(reversed(parts), right)
    return "".join(prefix) + "..." + "".join(reversed(suffix))


def file_cell(path: str, width: int | None) -> Text:
    name = path.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    if width is not None:
        name = truncate_middle(name, width)
    return Text(name, no_wrap=True, end="")


class FileTable(DataTable):
    class WidthChanged(Message):
        pass

    _last_width = 0

    def on_resize(self, event: events.Resize) -> None:
        if event.size.width != self._last_width:
            self._last_width = event.size.width
            self.post_message(self.WidthChanged())

    def add_file_columns(
        self,
        *,
        compact: bool = False,
        rows: Sequence[FileTableRow] = (),
        categories: Iterable[str] = (),
    ) -> int | None:
        """Set up the columns and return the filename width in compact mode."""
        self.cell_padding = 1
        kind_width = file_width = category_width = year_width = None
        if compact:
            # Reserve the vertical scrollbar even while the list is short so the
            # columns still fit when enough rows arrive to need scrolling.
            width = self.size.width - self.styles.scrollbar_size_vertical
            self.cell_padding = int(width >= 33)
            content_width = width - 10 * self.cell_padding
            kind_width = min(max(4, max((cell_len(row.kind) for row in rows), default=0)), 8)
            year_width = 4
            category_target = max(
                8,
                max((cell_len(row.category) for row in rows), default=0),
                max(map(cell_len, categories), default=0),
            )
            filename_and_category = content_width - 2 - kind_width - year_width
            minimum_file_width = min(7, max(1, filename_and_category - 8))
            category_budget = max(1, filename_and_category - minimum_file_width)
            category_width = min(category_target, category_budget)
            file_width = max(1, filename_and_category - category_width)

        self.add_column(" ", key="status", width=2)
        self.add_column("Type", key="kind", width=kind_width)
        self.add_column("File", key="file", width=file_width)
        self.add_column("Category", key="category", width=category_width)
        self.add_column("Year", key="year", width=year_width)
        return file_width


def build_file_table_rows(items: list[ScanItem], *, source_root: Path) -> tuple[list[FileTableRow], dict[str, int]]:
    src = source_root.expanduser().resolve()
    rows: list[FileTableRow] = []
    index_by_key: dict[str, int] = {}

    for idx, item in enumerate(items):
        rel = str(item.path)
        try:
            rel = str(item.path.relative_to(src))
        except Exception:
            pass
        key = str(item.path)
        index_by_key[key] = idx
        rows.append(
            FileTableRow(
                key=key,
                status=status_cell(item.status),
                kind=item.kind,
                file=rel,
                category=item.category or "",
                year=item.reference_year or "",
            )
        )

    return rows, index_by_key

