"""``linebreak_read.py``: the states that decide which reader breaks are filled unreviewed."""

from project.ocr_reader.labeling.linebreak_read import (
    marks_line_missing,
    orphan_lines,
    state,
    struct,
)

LABEL = "福沢って…元適塾の!"
INK = dict(raw=LABEL, out="福沢って…\n元適塾の!", lines=["福沢って", "元適塾の"], n_segs=2)


def test_struct_is_blind_to_dot_spelling_and_spaces():
    assert struct("こ‥‥\n氷 が......") == struct("こ…\n氷が…")


def test_orphan_lines_gives_an_unread_run_its_own_line():
    assert orphan_lines(INK["lines"], LABEL) == "福沢って\n…\n元適塾の\n!"
    # a run inside one column's read stays in its line
    assert orphan_lines(["そです", "か"], "そうですか") == "そうです\nか"


def test_marks_line_missing():
    four = "福沢って\n…\n元適塾の\n!"
    assert marks_line_missing(INK["out"], [four])
    assert not marks_line_missing(four, [INK["out"], four])
    # a missing line of text is not a mark column
    assert not marks_line_missing("9月に文化祭が\nあるからね", ["9月に\n文化祭が\nあるからね"])


def test_state():
    two = INK["out"]
    assert state([two, "福沢って…元適塾の!"], INK, 0.0) == "split"
    assert state([two, two], INK, 0.0) == "marks"
    ink = dict(raw="そうですか", out="そうです\nか", lines=["そうです", "か"], n_segs=2)
    assert state(["そうです\nか"] * 2, ink, 0.0) == "pass"
    assert state(["そうですか"] * 2, ink, 0.0) == "segs"
    assert state(["そうです\nか"] * 2, ink, 0.4) == "far"
