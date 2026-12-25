"""Caption-step section: the on/off switches of the chain's three GPU caption
steps (autotag, position clauses, OCR)."""

from __future__ import annotations

from gui.i18n import t
from gui.tabs.preprocess._section import KnobSection, checkbox

CAPTION_STEP_KEYS = ("caption_autotag", "caption_position_clauses", "caption_ocr")


class CaptionStepsSection(KnobSection):
    def __init__(self, help_cb, *, defaults: dict):
        self._defaults = defaults
        super().__init__(t("preprocess_caption_steps"), help_cb)

    def _build(self) -> None:
        for key in CAPTION_STEP_KEYS:
            box = checkbox("")
            box.setChecked(bool(self._defaults[key]))
            self.add_knob(key, box, t(f"preprocess_{key}"))
