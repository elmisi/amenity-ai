import asyncio
import json

from archiver import archive_apply
from archiver.app import ArchiverApp
from archiver.confirm_screen import ConfirmScreen
from archiver.settings import Settings
from archiver.ui_files_table import FileTable


def _archive_app(tmp_path, monkeypatch, *filenames):
    source = tmp_path / "source"
    source.mkdir()
    for filename in filenames:
        (source / filename).write_text(filename, encoding="utf-8")
    monkeypatch.setattr("archiver.app.save_config", lambda _: None)
    return ArchiverApp(Settings(
        source_root=source,
        archive_root=tmp_path / "archive",
        provider_concurrency={"ollama": 0, "ds4": 0, "vllm": 0},
        skip_initial_setup=True,
    ))


async def _wait_until(pilot, condition):
    for _ in range(120):
        if condition():
            return
        await pilot.pause(0.02)
    assert condition()


def test_moving_selected_file_removes_its_row_and_keeps_the_next_selection(tmp_path, monkeypatch):
    app = _archive_app(tmp_path, monkeypatch, "a.txt", "b.zip", "c.txt")

    async def run():
        async with app.run_test() as pilot:
            table = app.query_one(FileTable)
            await _wait_until(pilot, lambda: table.row_count == 3)
            table.move_cursor(row=1)
            await pilot.press("f", "m")

            source = app.settings.source_root
            destination = app.settings.archive_root / "unknown" / "undated" / "b.zip"
            await _wait_until(pilot, lambda: destination.is_file() and not app._archive_task.running)
            assert destination.read_text(encoding="utf-8") == "b.zip"
            assert not (source / "b.zip").exists()
            assert table.row_count == 2
            assert [item.path.name for item in app._scan_items] == ["a.txt", "c.txt"]
            assert table.cursor_row == 1
            assert app._scan_index_by_path == {str(source / "a.txt"): 0, str(source / "c.txt"): 1}
            cache = json.loads((source / ".amenity-stuff" / "cache.json").read_text())
            assert cache["b.zip"]["status"] == "moved"
            assert cache["b.zip"]["moved_to"] == str(destination)

    asyncio.run(run())


def test_batch_keeps_failed_rows_and_preserves_a_selection_that_survives(tmp_path, monkeypatch):
    app = _archive_app(tmp_path, monkeypatch, "a.zip", "b.zip", "c.zip", "d.txt")
    move_file = archive_apply.move_file_best_effort

    def move_except_for_b(source, destination):
        if source.name == "b.zip":
            raise PermissionError
        move_file(source, destination)

    monkeypatch.setattr(archive_apply, "move_file_best_effort", move_except_for_b)

    async def run():
        async with app.run_test() as pilot:
            table = app.query_one(FileTable)
            await _wait_until(pilot, lambda: table.row_count == 4)
            table.move_cursor(row=3)
            await pilot.press("M")
            assert isinstance(app.screen, ConfirmScreen)
            await pilot.press("y")

            source = app.settings.source_root
            await _wait_until(pilot, lambda: not (source / "c.zip").exists() and not app._archive_task.running)
            assert (source / "b.zip").is_file()
            assert table.row_count == 2
            assert [(item.path.name, item.status) for item in app._scan_items] == [
                ("b.zip", "error"), ("d.txt", "pending"),
            ]
            assert table.cursor_row == 1
            assert app._scan_index_by_path == {str(source / "b.zip"): 0, str(source / "d.txt"): 1}

    asyncio.run(run())
