from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Container, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Static


HELP_TEXT = """\
Workflow
Scan extracts text, runs OCR where applicable, and uses the configured model to
produce facts. Classify uses those facts and the taxonomy to propose a category,
reference year, and filename. Review the proposal in the details panel before
moving the file.

The archive uses <category>/<year>, with unknown for a missing category and
the configured undated folder for a missing year. Classified files use the
proposed name when available. Skipped and error rows use their original names.
Name collisions add a numeric suffix.

File list and analysis
Ctrl+R  Reload the source directory and reuse matching cached results
Enter   Open the selected file with the system default application
f       Toggle compact filenames to keep Category and Year visible
s       Force a new scan of the selected file, clearing its previous results
S       Scan all pending files
c       Classify the selected file if its status is scanned
C       Classify all scanned files in batches
x       Request cancellation of the current reload, scan, classification, or move

Archive
m       Move the selected eligible file immediately
M       Move all eligible files after confirmation
Eligible statuses are classified, skipped, and error, including skipped
unsupported files. Successfully moved files leave the list when the task finishes.

Reclassify and retry
u       Return the selected classified file to scanned, keeping its facts
U       Do the same for all classified files after confirmation
r       Clear the selected file's cached results and return it to pending
R       Clear the source cache and return all rows to pending after confirmation
k       Requeue skipped or error rows whose file type has an extractor

App controls
F1      Open help
F2      Configure providers, models, taxonomy, OCR, and the archive
d       Open Doctor to check providers and model capabilities
q or Ctrl+C   Quit from the main screen

F2 lets you choose separate models for facts, classification, and vision.
Supported providers include Ollama, vLLM, and other OpenAI-compatible servers.
"""


class HelpScreen(ModalScreen[None]):
    CSS = """
    HelpScreen { layout: vertical; }
    #dialog { height: 1fr; border: round $accent; background: $panel; padding: 1 2; margin: 1 2; }
    #body { height: 1fr; }
    #hint { height: auto; color: $text-muted; }
    """

    BINDINGS = [
        ("escape", "close", "Close"),
        ("enter", "close", "Close"),
        ("q", "close", "Close"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Container(id="dialog"):
            with VerticalScroll(id="body"):
                yield Static(HELP_TEXT, markup=False)
            yield Static("Enter / Esc / q to close", id="hint")
        yield Footer()

    def action_close(self) -> None:
        self.dismiss(None)
