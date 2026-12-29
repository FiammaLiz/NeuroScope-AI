from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib as mpl
import pytest
from matplotlib.figure import Figure
from PySide6.QtWidgets import QApplication

from neuroscope.ui import main_window as main_window_module
from neuroscope.ui.appearance import (
    AppearanceSettingsDialog,
    apply_application_appearance,
    light_export_style,
    resolve_font_family,
    theme_stylesheet,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("theme", ["dark", "dark_contrast", "light"])
def test_every_theme_sets_explicit_readable_combo_popup_colors(theme):
    stylesheet = theme_stylesheet(theme)
    assert "QComboBox QAbstractItemView" in stylesheet
    assert "background-color:" in stylesheet
    assert "color:" in stylesheet
    assert "selection-background-color:" in stylesheet


def test_font_resolution_prefers_installed_family_and_falls_back_safely():
    assert resolve_font_family("Nunito Sans", {"Nunito Sans", "Segoe UI"}, "Segoe UI") == (
        "Nunito Sans",
        None,
    )
    assert resolve_font_family("Nunito Sans", {"Segoe UI", "Inter"}, "Segoe UI") == (
        "Segoe UI",
        "Nunito Sans is not installed; using Segoe UI.",
    )
    assert resolve_font_family("System default", set(), "System UI") == ("System UI", None)


def test_appearance_dialog_applies_immediately_and_restores_defaults(app):
    changes = []
    dialog = AppearanceSettingsDialog(
        "dark", "System default", 10, lambda *values: changes.append(values)
    )
    dialog.theme_box.setCurrentIndex(dialog.theme_box.findData("light"))
    dialog.font_size.setValue(13)
    assert changes[-1] == ("light", "System default", 13)
    dialog.restore_button.click()
    assert changes[-1] == ("dark", "Nunito Sans", 10)
    dialog.close()


def test_application_theme_updates_qt_and_light_export_style_restores_plot(app):
    old_stylesheet = app.styleSheet()
    old_font = app.font()
    mpl_snapshot = {
        key: mpl.rcParams[key]
        for key in (
            "figure.facecolor",
            "axes.facecolor",
            "axes.labelcolor",
            "text.color",
            "xtick.color",
            "ytick.color",
        )
    }
    figure = Figure()
    axis = figure.add_subplot(111)
    axis.plot([0, 1], [1, 0])
    try:
        apply_application_appearance("dark_contrast", "System default", 12)
        assert "QComboBox QAbstractItemView" in app.styleSheet()
        assert app.font().pointSize() == 12
        axis.set_facecolor("#202428")
        figure.set_facecolor("#171a1d")
        with light_export_style(figure):
            assert figure.get_facecolor() == mpl.colors.to_rgba("#f5f7f8")
            assert axis.get_facecolor() == mpl.colors.to_rgba("#ffffff")
        assert figure.get_facecolor() == mpl.colors.to_rgba("#171a1d")
        assert axis.get_facecolor() == mpl.colors.to_rgba("#202428")
    finally:
        app.setStyleSheet(old_stylesheet)
        app.setFont(old_font)
        mpl.rcParams.update(mpl_snapshot)


def test_main_window_persists_appearance_as_application_preferences(app, monkeypatch):
    class MemorySettings:
        def __init__(self):
            self.values = {}

        def value(self, key, default=None):
            return self.values.get(key, default)

        def setValue(self, key, value):
            self.values[key] = value

        def sync(self):
            return None

    settings = MemorySettings()
    monkeypatch.setattr(main_window_module, "QSettings", lambda *_args: settings)
    old_stylesheet = app.styleSheet()
    old_font = app.font()
    mpl_snapshot = {
        key: mpl.rcParams[key]
        for key in ("figure.facecolor", "axes.facecolor", "axes.labelcolor", "text.color")
    }
    window = main_window_module.MainWindow()
    try:
        window._apply_appearance_preferences("light", "Inter", 13)
        assert settings.values == {
            "appearance/theme": "light",
            "appearance/font_family": "Inter",
            "appearance/font_size": 13,
        }
        assert window._appearance_theme == "light"
        assert window._appearance_font_size == 13
    finally:
        window.close()
        app.setStyleSheet(old_stylesheet)
        app.setFont(old_font)
        mpl.rcParams.update(mpl_snapshot)
