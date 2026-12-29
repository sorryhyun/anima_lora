"""``make preprocess`` run again: position, OCR and combine do only what is new.

The caption steps run over a home of their own, with stub models under the real
stages of ``anime_tools`` (its own ``tests/test_skip_done.py`` covers which images
``--skip_done`` leaves out).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

CSV = """name,category,post_count,description
2girls,0,10,[인물 > 인원수] two
smile,0,10,[표정 > 웃음] smile
long hair,0,10,[외모 > 머리] long
"""
TWO = "2girls, smile, long hair, very long hair, red hair, blue hair"
CLAUSES = "On the left, red hair. On the right, blue hair."


class Home:
    def __init__(self, root: Path):
        self.root = root
        self.resized = root / "post_image_dataset/resized"
        self.masters = root / "image_dataset"
        self.text: dict[str, str] = {}  # image name → the line OCR reads in it
        self.done: dict[str, list[str]] = {}
        self.asked: list[tuple[str, ...]] = []  # model rows looked up
        self.missing = False
        self.crops = 0

    def add(self, name: str, caption: str | None = TWO, *, revised=None, colour=9):
        from PIL import Image

        image = self.resized / name
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 50), (colour, 0, 0)).save(image)
        if caption is not None:
            master = (self.masters / name).with_suffix(".txt")
            master.parent.mkdir(parents=True, exist_ok=True)
            master.write_text(caption, encoding="utf-8")
        if revised is not None:
            self.edit(name, revised)

    def caption(self, name: str) -> str:
        return (self.resized / name).with_suffix(".txt").read_text(encoding="utf-8")

    def edit(self, name: str, caption: str) -> None:
        path = (self.resized / name).with_suffix(".txt")
        path.write_text(caption, encoding="utf-8")

    def sidecar(self, name: str) -> Path:
        from anime_tools.captions.ocr_sidecar import ocr_sidecar_path

        return ocr_sidecar_path(self.root / "post_image_dataset/ocr" / name)

    def files(self) -> dict[str, int]:
        """Everything under post_image_dataset/ with its mtime: the captions and
        variants a TE cache is compared with among it."""
        base = self.root / "post_image_dataset"
        return {
            str(p.relative_to(base)): p.stat().st_mtime_ns
            for p in base.rglob("*")
            if p.is_file()
        }

    # -- stub models

    def detect(self, _image, _threshold):
        from anime_tools.stages.position_captions import Detection

        boxes = [(0, 0, 40, 50), (60, 0, 100, 50)]
        return [Detection(box=b, score=0.9, source="subject") for b in boxes]

    def predict(self, _crop):
        self.crops += 1
        hair = ("red hair", "blue hair")[(self.crops - 1) % 2]
        return {"kept": {hair: 0.9}, "groups": {"hair_color": hair}}

    def read(self, path: Path):
        from anime_tools.captions.ocr_sidecar import OcrLine

        self.done.setdefault("ocr", []).append(
            path.relative_to(self.resized).as_posix()
        )
        text = self.text.get(path.name)
        if text is None:
            return []
        return [OcrLine(seq=1, box=(0, 0, 200, 60), score=0.9, text=text, det=0.9)]

    def read_iter(self, paths):
        return (self.read(p) for p in paths)

    # -- a run

    def execute(self, stage_id: str, req) -> None:
        from scripts.tasks import preprocess

        rows, _ = preprocess._stage(stage_id).runner()(req)
        if stage_id == "position" and not req.flatten:
            self.done["position"] = [r.image for r in rows]

    def run(self, *args, te: bool = False) -> dict[str, list[str]]:
        """One run of the caption steps → the images each GPU step worked on."""
        from scripts.tasks import preprocess

        self.done, self.asked = {}, []
        if te:
            preprocess.cmd_preprocess_te(["--inline", "--no_te", *args])
        else:
            only = [] if "--only" in args else ["--skip", "resize,vae,te,index"]
            preprocess.cmd_preprocess(["--inline", *only, *args])
        return self.done


@pytest.fixture
def home(monkeypatch, tmp_path):
    from anime_tools.captions.clause_vocabulary import ClauseVocabulary
    from anime_tools.stages import _models, detector, ocr

    from scripts.tasks import _common, preprocess

    h = Home(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/danbooru_tags_classified.csv").write_text(CSV, "utf-8")
    for name in list(os.environ):
        if name.startswith(("CAPTION_", "PREPROCESS_", "ANIME_TOOLS_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ANIMA_HOME", str(tmp_path))
    monkeypatch.setattr(preprocess, "ROOT", tmp_path)
    monkeypatch.setattr(preprocess, "_path", lambda _key, default: default)
    monkeypatch.setattr(preprocess, "_variant_settings", lambda: ("4", "0.1", "0.0"))
    monkeypatch.setattr(_common, "_path_overrides", dict)
    monkeypatch.setattr(preprocess, "_execute", h.execute)

    vocabulary = ClauseVocabulary(
        exclusive_groups=frozenset({"hair_color"}),
        tag_to_group={"red hair": "hair_color", "blue hair": "hair_color"},
    )
    monkeypatch.setattr(ocr, "_load", lambda _req, _dir, _images: h)
    monkeypatch.setattr(
        detector,
        "build_detect_fn",
        lambda _d, device=None: (h.detect, None, None, None),
    )
    monkeypatch.setattr(_models, "load_tagger", lambda _req: (h, vocabulary, None))

    def missing(rows):
        from library import downloads as DL

        h.asked.append(tuple(rows))
        return DL.by_id()[rows[0]] if rows and h.missing else None

    monkeypatch.setattr(preprocess, "_missing_model", missing)
    return h


@pytest.mark.core
def test_a_second_run_touches_nothing_and_asks_for_no_model(home, capsys):
    # The correction pass rewrites captions after position looked at them.
    me = ("--caption_trigger_word", "@me")
    home.add("a/1.png")
    home.add("a/2.png")
    home.add("solo.png", "1girl, smile")
    home.add("quoted.png", '1girl, smile. Japanese text reads as "typed by hand".')
    home.text = {"1.png": "こんにちは", "solo.png": "やあ", "quoted.png": "ふう"}
    first = home.run(*me)
    assert first["position"] == ["a/1.png", "a/2.png"]
    assert first["ocr"] == ["a/1.png", "a/2.png", "quoted.png", "solo.png"]
    caption = home.caption("a/1.png")
    assert "On the left, red hair" in caption and "こんにちは" in caption
    assert "@me" in caption and ", long hair" not in caption
    variants = (home.resized / "a/1.variants.txt").read_text("utf-8")
    assert variants.count("こんにちは") >= 4
    assert not home.sidecar("a/2.png").is_file()  # read, no text
    assert "typed by hand" in home.caption("quoted.png")

    before = home.files()
    capsys.readouterr()
    home.missing = True  # a model that is gone does not matter either
    assert home.run(*me) == {}
    assert not any(home.asked)
    assert home.files() == before
    out = capsys.readouterr().out
    assert out.count("position: nothing to do") == 1
    assert out.count("ocr: nothing to do") == 1
    assert "skipped, for want" not in out


@pytest.mark.core
def test_only_new_or_changed_images_are_done(home):
    names = ["1.png", "2.png", "x[1]*|y.png" if os.name != "nt" else "x[1].png"]
    for name in names:
        home.add(name)
    home.text = {"1.png": "こんにちは"}
    home.run()
    before = {k: v for k, v in home.files().items() if "_done.jsonl" not in k}

    home.add("4.png")
    assert home.run() == {"position": ["4.png"], "ocr": ["4.png"]}
    after = home.files()
    assert {k: after[k] for k in before} == before

    # New pixels: both again, and what was read before goes.
    home.add("1.png", colour=10)
    home.text = {"1.png": "さようなら"}
    assert home.run() == {"position": ["1.png"], "ocr": ["1.png"]}
    caption = home.caption("1.png")
    assert caption.count("On the left") == 1
    assert "さようなら" in caption and "こんにちは" not in caption
    home.add("1.png", colour=11)
    home.text = {}
    home.run()
    assert "reads as" not in home.caption("1.png")


@pytest.mark.core
def test_a_hand_edited_caption_is_not_lost(home):
    for name in ("1.png", "2.png", "3.png"):
        home.add(name)
    home.text = {"1.png": "こんにちは", "3.png": "こんにちは"}
    home.run()

    fixed = home.caption("1.png").replace("こんにちは", "こんばんは")
    home.edit("1.png", fixed)
    mine = f"2girls, hat. {CLAUSES}"
    home.edit("2.png", mine)
    cut = home.caption("3.png").split(" Japanese text")[0]
    home.edit("3.png", cut)
    for _ in range(2):
        assert home.run() == {}
        assert home.caption("1.png") == fixed
        assert home.caption("2.png") == mine
        assert home.caption("3.png") == cut  # deleted text stays away

    # A full rebuild reads the text again, and keeps the edit in the history.
    home.run(te=True)
    assert "こんにちは" in home.caption("1.png")
    assert "こんばんは" in (home.resized / "1.history.txt").read_text("utf-8")
    assert home.caption("2.png") == mine

    # Rewritten without clauses: bound again, its OCR text attached again.
    home.edit("2.png", TWO)
    assert home.run() == {"position": ["2.png"]}


def test_a_caption_taken_from_the_master_again_is_finished_again(home):
    home.add("1.png")
    home.text = {"1.png": "こんにちは"}
    home.run()
    first = home.caption("1.png")
    (home.resized / "1.txt").unlink()
    assert home.run() == {"position": ["1.png"]}
    assert home.caption("1.png") == first
    # And after `--reconcile --delete` or the GUI's cache clear took the folder.
    for path in home.resized.iterdir():
        path.unlink()
    assert home.run() == {}
    home.add("1.png")
    assert home.run() == {"position": ["1.png"]}
    assert home.caption("1.png") == first


@pytest.mark.core
def test_a_full_run_redoes_every_image_and_updates_the_record(home):
    home.add("1.png")
    home.add("2.png", "2girls, smile")  # nothing to bind
    home.text = {"1.png": "こんにちは"}
    both = ["1.png", "2.png"]
    assert home.run(te=True) == {"position": both, "ocr": both}
    assert home.run() == {}
    caption = home.caption("1.png")
    # A caption that has its clauses is not a candidate; the rest is done again.
    assert home.run(te=True) == {"position": ["2.png"], "ocr": both}
    assert home.run("--only", "ocr") == {"ocr": both}
    assert home.run("--only", "ocr", "--path_pattern", "2*") == {"ocr": ["2.png"]}
    assert home.run("--only", "position") == {"position": ["2.png"]}
    assert home.run() == {} and home.caption("1.png") == caption

    home.run("--only", "position", "--flatten")
    assert "On the left" not in home.caption("1.png")
    assert home.run() == {}
    assert home.run("--only", "position") == {"position": both}
    assert "On the left" in home.caption("1.png")


def test_a_tree_from_before_the_record(home):
    """Clauses and sidecars found there are taken as they are."""
    from anime_tools.captions.ocr_sidecar import write_ocr

    own = f"2girls, smile, hat. {CLAUSES}"
    text = 'Japanese text reads as "こんにちは".'
    home.add("clauses.png", revised=own)
    home.add("plain.png", revised=TWO)
    home.add("read.png", "1girl", revised="1girl, smile")
    home.add("attached.png", "1girl", revised=f"1girl, smile. {text}")
    home.add("edited.png", "1girl", revised='1girl. Japanese text reads as "typed".')
    home.text = dict.fromkeys(("read.png", "attached.png", "edited.png"), "こんにちは")
    for name in home.text:
        home.sidecar(name).parent.mkdir(parents=True, exist_ok=True)
        write_ocr(home.sidecar(name), home.read(Path(home.resized / name)))

    got = home.run()
    assert got["position"] == ["plain.png"]
    # No sidecar: unread or without text, so once.
    assert got["ocr"] == ["clauses.png", "plain.png"]
    assert home.caption("clauses.png") == own
    assert "typed" in home.caption("edited.png")
    assert text in home.caption("read.png")
    before = home.files()
    assert home.run() == {}
    assert home.files() == before

    # The clause an earlier version attached follows a new read.
    home.add("attached.png", "1girl", colour=10)
    home.text["attached.png"] = "さようなら"
    assert home.run() == {"ocr": ["attached.png"]}
    assert "さようなら" in home.caption("attached.png")


def test_dry_run_plans_the_rest_and_writes_nothing(home):
    home.add("1.png")
    home.text = {"1.png": "こんにちは", "2.png": "やあ"}
    before = home.files()
    assert home.run("--dry_run") == {"position": ["1.png"], "ocr": ["1.png"]}
    assert home.files() == before
    home.run()
    home.add("2.png")
    before = home.files()
    assert home.run("--dry_run") == {"position": ["2.png"], "ocr": ["2.png"]}
    assert home.run("--dry_run", te=True)["ocr"] == ["1.png", "2.png"]
    assert home.files() == before


def test_a_step_without_its_model_is_done_when_there_is_one(home):
    home.add("1.png")
    home.missing = True
    assert home.run("--skip", "resize,vae,te,index,captions") == {}
    home.missing = False
    assert home.run() == {"position": ["1.png"], "ocr": ["1.png"]}


def test_another_floor_reaches_the_lines_already_attached(home):
    home.add("1.png")
    home.text = {"1.png": "こんにちは"}
    home.run()
    home.run("--ocr_min_det", "0.95")
    assert "reads as" not in home.caption("1.png")
