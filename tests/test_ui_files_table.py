from rich.cells import cell_len

from archiver.ui_files_table import file_cell, truncate_middle


def test_33_cells_keep_15_characters_on_each_side():
    name = "abcdefghijklmno" + "x" * 70 + "pqrstuvwxyz.pdf"

    assert len(name) == 100
    assert truncate_middle(name, 33) == "abcdefghijklmno...pqrstuvwxyz.pdf"


def test_truncation_respects_wide_characters_and_keeps_combining_marks():
    name = "界東a\u0301" + "中" * 30 + "京.txt"
    compact = truncate_middle(name, 14)

    assert compact == "界東a\u0301...京.txt"
    assert cell_len(compact) == 14
    assert truncate_middle(name, 2) == ".."


def test_names_that_fit_are_shown_as_literal_text():
    name = "folder/[draft] report.pdf"

    assert file_cell(name, 33).plain == name
    assert file_cell(name, None).plain == name
