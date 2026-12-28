"""Small keyboard-accessible contextual scientific help controls."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QToolButton, QWidget


class ContextHelpButton(QToolButton):
    """An unobtrusive question-mark button with hover and click help."""

    def __init__(self, title: str, explanation: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.title = title
        self.explanation = explanation
        self.setText("?")
        self.setToolTip(explanation)
        self.setAccessibleName(f"Help: {title}")
        self.setAccessibleDescription(explanation)
        self.setAutoRaise(True)
        self.setFixedSize(22, 22)
        self.clicked.connect(self._show_help)

    def _show_help(self) -> None:
        QMessageBox.information(self, self.title, self.explanation)
