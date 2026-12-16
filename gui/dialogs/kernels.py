"""Custom kernels dialog: shows whether our FlashAttention and comfy-kitchen builds are
in the venv, and installs or reverts them by re-syncing with another torch stack
(``ANIMA_TORCH=… python tasks.py sync``, ``scripts/update.py``).
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from gui.core import custom_kernels as CK
from gui.dialogs.system import _StreamingDialog
from gui.i18n import t
from gui.theme import tok
from gui.widgets import apply_variant


def _badge(kernel: CK.Kernel, available: bool) -> tuple[str, str]:
    """(text, color token) for one kernel row."""
    if kernel.current:
        return t("kernels_in_use"), "ok"
    if kernel.custom:
        return t("kernels_outdated", v=kernel.expected or "?"), "warn"
    if not available:
        return t("kernels_unavailable"), "text_dim"
    if kernel.installed is None:
        return t("kernels_not_installed"), "text_dim"
    return t("kernels_stock"), "text_dim"


class CustomKernelsDialog(_StreamingDialog):
    def __init__(self, parent=None):
        self._status: CK.KernelStatus | None = None
        super().__init__(t("kernels_title"), parent)
        self.resize(760, 520)
        self._refresh()

    def _build_actions(self, layout: QVBoxLayout) -> None:
        intro = QLabel(t("kernels_intro"))
        intro.setWordWrap(True)
        layout.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        self._rows: dict[str, tuple[QLabel, QLabel]] = {}
        for r, (key, title) in enumerate(
            (("fa2", t("kernels_fa2")), ("kitchen", t("kernels_kitchen")))
        ):
            grid.addWidget(QLabel(f"<b>{title}</b>"), r, 0)
            version = QLabel()
            version.setStyleSheet(f"color:{tok('text_dim')};font-family:monospace;")
            badge = QLabel()
            grid.addWidget(version, r, 1)
            grid.addWidget(badge, r, 2)
            self._rows[key] = (version, badge)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        self.env_lbl = QLabel()
        self.env_lbl.setWordWrap(True)
        self.env_lbl.setStyleSheet(f"color:{tok('text_dim')};")
        layout.addWidget(self.env_lbl)

        self.note_lbl = QLabel()
        self.note_lbl.setWordWrap(True)
        self.note_lbl.setStyleSheet(
            f"padding:8px; border-radius:3px; background:{tok('warn_bg')}; color:{tok('warn')};"
        )
        layout.addWidget(self.note_lbl)

        row = QHBoxLayout()
        self.install_btn = QPushButton(t("kernels_install"))
        apply_variant(self.install_btn, "success")
        self.install_btn.clicked.connect(self._install)
        row.addWidget(self.install_btn)
        self.revert_btn = QPushButton(t("kernels_revert"))
        self.revert_btn.clicked.connect(self._revert)
        row.addWidget(self.revert_btn)
        self.refresh_btn = QPushButton(t("kernels_refresh"))
        self.refresh_btn.clicked.connect(self._refresh)
        row.addWidget(self.refresh_btn)
        row.addStretch()
        layout.addLayout(row)

    def _refresh(self) -> None:
        s = self._status = CK.probe()
        kitchen_available = CK.has_kitchen(s.recommended_stack)
        for key, kernel, available in (
            ("fa2", s.fa2, s.recommended_stack is not None),
            ("kitchen", s.kitchen, kitchen_available),
        ):
            version, badge = self._rows[key]
            version.setText(kernel.installed or "—")
            text, color = _badge(kernel, available)
            badge.setText(text)
            badge.setStyleSheet(f"color:{tok(color)};font-weight:bold;")
        gpu = (
            t("kernels_gpu_ok")
            if s.gpu_ok
            else t("kernels_gpu_other", cc=s.gpu_major if s.gpu_major else "?")
        )
        self.env_lbl.setText(
            t("kernels_env", gpu=gpu, stack=s.saved_stack or t("kernels_stack_default"))
        )
        notes = []
        if s.platform_tag is None:
            notes.append(t("kernels_note_platform"))
        elif not s.gpu_ok:
            notes.append(t("kernels_note_gpu"))
        if s.recommended_stack and not kitchen_available:
            notes.append(t("kernels_note_glibcxx"))
        self.note_lbl.setText("\n".join(notes))
        self.note_lbl.setVisible(bool(notes))
        self._set_busy(self._proc.is_running())

    def _set_busy(self, busy: bool) -> None:
        super()._set_busy(busy)
        s = self._status
        all_current = bool(
            s
            and s.fa2.current
            and (s.kitchen.current or not CK.has_kitchen(s.recommended_stack))
        )
        can_install = bool(s and s.recommended_stack and s.gpu_ok)
        self.install_btn.setEnabled(not busy and can_install and not all_current)
        self.revert_btn.setEnabled(
            not busy and bool(s and (s.fa2.custom or s.kitchen.custom))
        )
        self.refresh_btn.setEnabled(not busy)

    def _confirm_sync(self, stack: str) -> bool:
        from gui.jobs import daemon

        msg = t("kernels_confirm", stack=stack)
        if daemon.active_job_id():
            msg += "\n\n" + t("kernels_confirm_running")
        return (
            QMessageBox.question(
                self,
                t("kernels_title"),
                msg,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
        )

    def _sync(self, stack: str) -> None:
        if self._confirm_sync(stack):
            self._run(["sync"], env={"ANIMA_TORCH": stack})

    def _install(self) -> None:
        if self._status and self._status.recommended_stack:
            self._sync(self._status.recommended_stack)

    def _revert(self) -> None:
        self._sync(CK.STOCK_STACK)

    def _after_finished(self, exit_code: int) -> None:
        self._refresh()
        if exit_code != 0:
            QMessageBox.warning(
                self, t("kernels_title"), t("kernels_failed", code=exit_code)
            )


def open_kernels_dialog(parent=None) -> None:
    CustomKernelsDialog(parent).exec()
