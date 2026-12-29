"""Application appearance preferences and explicit scientific figure styling."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import matplotlib as mpl
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

ThemeName = Literal["dark", "dark_contrast", "light"]


@dataclass(frozen=True, slots=True)
class ThemePalette:
    """Small palette used by Qt controls and interactive Matplotlib canvases."""

    window: str
    surface: str
    field: str
    text: str
    muted_text: str
    border: str
    accent: str
    selection: str
    tooltip: str
    disabled_text: str


THEME_PALETTES: dict[ThemeName, ThemePalette] = {
    "dark": ThemePalette(
        "#252a2e", "#2d3338", "#353c42", "#edf1f2", "#bac4c8",
        "#566169", "#4b9aa5", "#326f7b", "#333a40", "#879197",
    ),
    "dark_contrast": ThemePalette(
        "#171a1d", "#202428", "#292e33", "#ffffff", "#d0d7da",
        "#77838a", "#57c4d2", "#126b7b", "#202428", "#aab2b7",
    ),
    "light": ThemePalette(
        "#f5f7f8", "#ffffff", "#ffffff", "#263238", "#53636b",
        "#c5d0d4", "#277f8b", "#cde7eb", "#ffffff", "#879399",
    ),
}


def theme_stylesheet(theme: ThemeName) -> str:
    """Return one complete stylesheet including an explicit combo popup palette."""
    palette = THEME_PALETTES[theme]
    return f"""
        QWidget {{ background-color: {palette.window}; color: {palette.text}; }}
        QMainWindow, QDialog {{ background-color: {palette.window}; }}
        QGroupBox {{ border: 1px solid {palette.border}; border-radius: 8px; margin-top: 8px; padding: 7px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 3px; color: {palette.text}; }}
        QPushButton, QToolButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit,
        QTextEdit, QPlainTextEdit, QTableWidget, QTreeWidget, QListWidget {{
            background-color: {palette.field}; color: {palette.text};
            border: 1px solid {palette.border}; border-radius: 7px; padding: 4px 7px;
            selection-background-color: {palette.selection}; selection-color: #ffffff;
        }}
        QPushButton:hover, QToolButton:hover {{ border-color: {palette.accent}; }}
        QPushButton:focus, QToolButton:focus, QComboBox:focus, QSpinBox:focus,
        QDoubleSpinBox:focus, QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{
            border: 1px solid {palette.accent};
        }}
        QPushButton:disabled, QToolButton:disabled, QComboBox:disabled,
        QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{ color: {palette.disabled_text}; }}
        QComboBox QAbstractItemView {{
            background-color: {palette.field}; color: {palette.text};
            selection-background-color: {palette.selection}; selection-color: #ffffff;
            border: 1px solid {palette.border}; outline: 0;
        }}
        QHeaderView::section {{ background-color: {palette.surface}; color: {palette.text};
            border: 1px solid {palette.border}; padding: 4px; }}
        QTabWidget::pane {{ border: 1px solid {palette.border}; border-radius: 7px; }}
        QTabBar::tab {{ background-color: {palette.surface}; color: {palette.muted_text};
            border: 1px solid {palette.border}; border-bottom: 0; border-radius: 7px 7px 0 0; padding: 6px 9px; }}
        QTabBar::tab:selected {{ background-color: {palette.field}; color: {palette.text}; }}
        QScrollBar:vertical, QScrollBar:horizontal {{ background-color: {palette.surface}; border: 0; }}
        QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{ background-color: {palette.border}; border-radius: 4px; min-width: 12px; min-height: 12px; }}
        QToolTip {{ background-color: {palette.tooltip}; color: {palette.text};
            border: 1px solid {palette.border}; padding: 4px; }}
        QCheckBox, QRadioButton {{ spacing: 5px; color: {palette.text}; }}
    """


def resolve_font_family(
    requested: str, installed_families: set[str] | frozenset[str], system_default: str
) -> tuple[str, str | None]:
    """Resolve requested family with stable fallbacks without downloading fonts."""
    if requested == "System default":
        return system_default, None
    installed = {family.casefold(): family for family in installed_families}
    resolved = installed.get(requested.casefold())
    if resolved is not None:
        return resolved, None
    for fallback in ("Segoe UI", "Inter", system_default):
        resolved = installed.get(fallback.casefold())
        if resolved is not None:
            return resolved, f"{requested} is not installed; using {resolved}."
    return system_default, f"{requested} is not installed; using the system default ({system_default})."


def installed_font_families() -> frozenset[str]:
    """Return locally installed font family names."""
    return frozenset(QFontDatabase.families())


def apply_application_appearance(theme: ThemeName, font_family: str, font_size: int) -> str:
    """Apply Qt appearance immediately and return the resolved font family."""
    app = QApplication.instance()
    if app is None:
        return font_family
    resolved, _warning = resolve_font_family(
        font_family,
        set(installed_font_families()),
        app.font().family(),
    )
    app.setStyleSheet(theme_stylesheet(theme))
    palette = THEME_PALETTES[theme]
    mpl.rcParams.update(
        {
            "figure.facecolor": palette.window,
            "axes.facecolor": palette.surface,
            "axes.edgecolor": palette.border,
            "axes.labelcolor": palette.text,
            "text.color": palette.text,
            "xtick.color": palette.muted_text,
            "ytick.color": palette.muted_text,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )
    font = app.font()
    font.setFamily(resolved)
    font.setPointSize(font_size)
    app.setFont(font)
    return resolved


def apply_figure_appearance(figure, theme: ThemeName) -> None:
    """Style interactive plot surfaces while keeping data and transforms intact."""
    palette = THEME_PALETTES[theme]
    figure.set_facecolor(palette.window)
    for axis in figure.axes:
        axis.set_facecolor(palette.surface)
        axis.title.set_color(palette.text)
        axis.xaxis.label.set_color(palette.text)
        axis.yaxis.label.set_color(palette.text)
        axis.tick_params(axis="both", colors=palette.muted_text)
        for spine in axis.spines.values():
            spine.set_color(palette.border)
        for text in axis.texts:
            text.set_color(palette.text)
        legend = axis.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(palette.surface)
            legend.get_frame().set_edgecolor(palette.border)
            for text in legend.get_texts():
                text.set_color(palette.text)


@contextmanager
def light_export_style(figure) -> Iterator[None]:
    """Temporarily use explicit light styling for scientific figure export."""
    figure_color = figure.get_facecolor()
    snapshots = []
    for axis in figure.axes:
        legend = axis.get_legend()
        snapshots.append(
            (
                axis,
                axis.get_facecolor(),
                axis.title.get_color(),
                axis.xaxis.label.get_color(),
                axis.yaxis.label.get_color(),
                [tick.get_color() for tick in (*axis.get_xticklabels(), *axis.get_yticklabels())],
                [tick.get_color() for tick in (*axis.get_xticklines(), *axis.get_yticklines())],
                [spine.get_edgecolor() for spine in axis.spines.values()],
                [text.get_color() for text in axis.texts],
                None if legend is None else (
                    legend.get_frame().get_facecolor(),
                    legend.get_frame().get_edgecolor(),
                    [text.get_color() for text in legend.get_texts()],
                ),
            )
        )
    apply_figure_appearance(figure, "light")
    try:
        yield
    finally:
        figure.set_facecolor(figure_color)
        for (
            axis,
            face,
            title,
            xlabel,
            ylabel,
            tick_colors,
            tickline_colors,
            spine_colors,
            text_colors,
            legend_colors,
        ) in snapshots:
            axis.set_facecolor(face)
            axis.title.set_color(title)
            axis.xaxis.label.set_color(xlabel)
            axis.yaxis.label.set_color(ylabel)
            for tick, color in zip((*axis.get_xticklabels(), *axis.get_yticklabels()), tick_colors):
                tick.set_color(color)
            for tickline, color in zip((*axis.get_xticklines(), *axis.get_yticklines()), tickline_colors):
                tickline.set_color(color)
            for spine, color in zip(axis.spines.values(), spine_colors):
                spine.set_edgecolor(color)
            for text, color in zip(axis.texts, text_colors):
                text.set_color(color)
            legend = axis.get_legend()
            if legend is not None and legend_colors is not None:
                legend.get_frame().set_facecolor(legend_colors[0])
                legend.get_frame().set_edgecolor(legend_colors[1])
                for text, color in zip(legend.get_texts(), legend_colors[2]):
                    text.set_color(color)


class AppearanceSettingsDialog(QDialog):
    """Compact immediate-apply application appearance preferences dialog."""

    def __init__(
        self,
        theme: ThemeName,
        font_family: str,
        font_size: int,
        on_change: Callable[[ThemeName, str, int], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Appearance settings")
        self.setSizeGripEnabled(True)
        self.setMinimumWidth(360)
        self._on_change = on_change
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.theme_box = QComboBox(self)
        for label, value in (
            ("Dark", "dark"),
            ("Dark contrast", "dark_contrast"),
            ("Light", "light"),
        ):
            self.theme_box.addItem(label, value)
        self.theme_box.setCurrentIndex(max(0, self.theme_box.findData(theme)))
        self.font_box = QComboBox(self)
        for value in ("Nunito Sans", "Inter", "Segoe UI", "System default"):
            self.font_box.addItem(value, value)
        if self.font_box.findData(font_family) < 0:
            self.font_box.addItem(font_family, font_family)
        self.font_box.setCurrentIndex(max(0, self.font_box.findData(font_family)))
        self.font_size = QSpinBox(self)
        self.font_size.setRange(8, 18)
        self.font_size.setSuffix(" pt")
        self.font_size.setValue(font_size)
        self.font_status = QLabel(self)
        self.font_status.setWordWrap(True)
        form.addRow("Theme", self.theme_box)
        form.addRow("Interface font", self.font_box)
        form.addRow("Font size", self.font_size)
        form.addRow("Font status", self.font_status)
        layout.addLayout(form)
        self.restore_button = QPushButton("Restore defaults", self)
        self.restore_button.clicked.connect(self._restore_defaults)
        layout.addWidget(self.restore_button)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
        self.theme_box.currentIndexChanged.connect(self._apply)
        self.font_box.currentIndexChanged.connect(self._apply)
        self.font_size.valueChanged.connect(self._apply)
        self._refresh_font_status()

    def _refresh_font_status(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        _resolved, warning = resolve_font_family(
            str(self.font_box.currentData()),
            set(installed_font_families()),
            app.font().family(),
        )
        self.font_status.setText(warning or "Selected font is available locally.")

    def _apply(self, *_args) -> None:
        theme = self.theme_box.currentData()
        if theme not in THEME_PALETTES:
            return
        font = str(self.font_box.currentData())
        size = self.font_size.value()
        self._on_change(theme, font, size)
        self._refresh_font_status()

    def _restore_defaults(self) -> None:
        self.theme_box.setCurrentIndex(self.theme_box.findData("dark"))
        self.font_box.setCurrentIndex(self.font_box.findData("Nunito Sans"))
        self.font_size.setValue(10)
        self._apply()
