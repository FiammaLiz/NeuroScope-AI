from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from neuroscope.analysis.filtering import register_signal_filter
from neuroscope.analysis.isi_operation import register_isi_analysis
from neuroscope.analysis.mua_average_operation import register_mua_average
from neuroscope.analysis.mua_operation import register_calc_mua
from neuroscope.analysis.registry import OperationRegistry
from neuroscope.analysis.signed_peak_operation import register_signed_peak_detector
from neuroscope.analysis.spike_operation import register_negative_spike_detector
from neuroscope.analysis.waveform_operation import register_waveform_extraction
from neuroscope.exploration import MetadataStatus
from neuroscope.signal_capabilities import SignalCapabilityRegistry
from neuroscope.ui import main_window as main_window_module
from neuroscope.ui.analysis_library import (
    AnalysisLibraryDialog,
    AnalysisLibraryEntry,
    LibraryStatus,
    analysis_library_entries,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _registries():
    operations = OperationRegistry()
    for register in (
        register_negative_spike_detector,
        register_signed_peak_detector,
        register_waveform_extraction,
        register_isi_analysis,
        register_calc_mua,
        register_mua_average,
        register_signal_filter,
    ):
        register(operations)
    capabilities = SignalCapabilityRegistry(operations.list_operations())
    return operations, capabilities


def _find_entry(entries, entry_id):
    return next(entry for entry in entries if entry.entry_id == entry_id)


def _tree_item(dialog, entry_id):
    for category_index in range(dialog.tree.topLevelItemCount()):
        category = dialog.tree.topLevelItem(category_index)
        for child_index in range(category.childCount()):
            item = category.child(child_index)
            if item.data(0, Qt.UserRole) == entry_id:
                return item
    raise AssertionError(f"library entry {entry_id!r} was not shown")


def test_available_operation_entries_exactly_follow_the_operation_registry():
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    available_ids = {
        entry.entry_id
        for entry in entries
        if entry.entry_id.startswith("neuroscope.")
        and entry.status is LibraryStatus.AVAILABLE
    }
    assert available_ids == {
        operation.operation_id for operation in operations.list_operations()
    }
    assert all(
        entry.action_key is not None
        for entry in entries
        if entry.entry_id.startswith("neuroscope.")
    )


def test_operation_contract_metadata_outputs_and_limits_are_visible():
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    calc_mua = _find_entry(entries, "neuroscope.mua.calc-mua")
    assert calc_mua.status is LibraryStatus.AVAILABLE
    assert "raw_voltage" in calc_mua.compatible_data
    assert any("signal_kind" in item for item in calc_mua.prerequisites)
    assert any("sampling_rate_hz" in item for item in calc_mua.prerequisites)
    assert "filtering" in " ".join(calc_mua.limitations).casefold()
    assert "artifact_reference" in calc_mua.outputs


def test_audio_display_entries_follow_registered_signal_representations():
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    audio_representations = capabilities.for_metadata(
        "audio", MetadataStatus.CONFIRMED
    ).display_representations
    available_audio = {
        entry.entry_id.removeprefix("audio.")
        for entry in entries
        if entry.entry_id.startswith("audio.")
        and entry.status is LibraryStatus.AVAILABLE
    }
    assert available_audio == {
        representation
        for representation in audio_representations
        if representation in {"oscillogram", "spectrogram", "envelope"}
    }


def test_planned_entries_are_informational_and_have_no_execution_route(app):
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    assert {
        "Multimodal scientific exploration",
        "Acoustic and behavioral analysis",
        "Electrophysiology",
        "Signal processing",
        "Sorted neural units",
        "Epoch collections and event-based analysis",
        "Time-series relationships",
        "Population dynamics",
        "Deep learning and neural networks",
        "Custom pipelines and AI",
        "Video and multimodal behavior",
    }.issubset({entry.category for entry in entries})
    assert all(
        entry.action_key is None
        for entry in entries
        if entry.status is not LibraryStatus.AVAILABLE
    )
    planned = _find_entry(entries, "epochs.psth")
    calls = []
    dialog = AnalysisLibraryDialog(entries, calls.append)
    try:
        dialog.tree.setCurrentItem(_tree_item(dialog, planned.entry_id))
        assert "not be executed" in dialog.details.toPlainText()
        assert not dialog.open_button.isEnabled()
        dialog.open_button.click()
        assert calls == []
    finally:
        dialog.close()


def test_status_filter_and_search_reflect_entry_status_and_contract_text(app):
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    dialog = AnalysisLibraryDialog(entries, lambda _entry: None)
    try:
        dialog.status_filter.setCurrentIndex(
            dialog.status_filter.findData(LibraryStatus.NEXT.value)
        )
        visible_ids = {
            child.data(0, Qt.UserRole)
            for index in range(dialog.tree.topLevelItemCount())
            for child_index in range(dialog.tree.topLevelItem(index).childCount())
            if (
                child := dialog.tree.topLevelItem(index).child(child_index)
            ) is not None
        }
        assert visible_ids
        assert all(
            _find_entry(entries, entry_id).status is LibraryStatus.NEXT
            for entry_id in visible_ids
        )
        dialog.status_filter.setCurrentIndex(0)
        dialog.search_box.setText("sampling_rate_hz")
        assert dialog.tree.topLevelItemCount() > 0
        calc_mua_item = _tree_item(dialog, "neuroscope.mua.calc-mua")
        dialog.tree.setCurrentItem(calc_mua_item)
        assert "sampling_rate_hz" in dialog.details.toPlainText()
    finally:
        dialog.close()


def test_available_entries_route_to_existing_action_without_approving_execution(app):
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    routed = []
    dialog = AnalysisLibraryDialog(entries, routed.append)
    try:
        entry = _find_entry(entries, "neuroscope.spike.detect-negative")
        dialog.tree.setCurrentItem(_tree_item(dialog, entry.entry_id))
        assert dialog.open_button.isEnabled()
        dialog.open_button.click()
        assert routed == [entry]
        assert dialog.isHidden()
    finally:
        dialog.close()


@pytest.mark.parametrize("theme", ["dark", "dark_contrast", "light"])
@pytest.mark.parametrize("font_size", [8, 14, 18])
def test_library_uses_current_theme_and_resizes_for_font_settings(app, theme, font_size):
    from neuroscope.ui.appearance import theme_stylesheet

    previous_stylesheet = app.styleSheet()
    previous_font = app.font()
    app.setStyleSheet(theme_stylesheet(theme))
    font = QFont(previous_font)
    font.setPointSize(font_size)
    app.setFont(font)
    operations, capabilities = _registries()
    entries = analysis_library_entries(operations, capabilities)
    dialog = AnalysisLibraryDialog(entries, lambda _entry: None)
    try:
        assert "QTreeWidget" in app.styleSheet()
        assert dialog.minimumHeight() < dialog.maximumHeight()
        assert dialog.isSizeGripEnabled()
        assert dialog.font().pointSize() == font_size
    finally:
        dialog.close()
        app.setStyleSheet(previous_stylesheet)
        app.setFont(previous_font)


def test_duplicate_workflow_entry_ids_are_rejected():
    operations, capabilities = _registries()
    duplicate = AnalysisLibraryEntry(
        "workflow.same",
        "First",
        "Custom pipelines and AI",
        LibraryStatus.AVAILABLE,
        "First workflow.",
        action_key="first",
    )
    same_id = AnalysisLibraryEntry(
        "workflow.same",
        "Second",
        "Custom pipelines and AI",
        LibraryStatus.AVAILABLE,
        "Second workflow.",
        action_key="second",
    )
    with pytest.raises(ValueError, match="entry IDs must be unique"):
        analysis_library_entries(operations, capabilities, (duplicate, same_id))


def test_main_window_library_button_routes_existing_workflows(app, monkeypatch):
    class MemorySettings:
        def __init__(self):
            self.values = {}

        def value(self, key, default=None):
            return self.values.get(key, default)

        def setValue(self, key, value):
            self.values[key] = value

        def sync(self):
            return None

    monkeypatch.setattr(main_window_module, "QSettings", lambda *_args: MemorySettings())
    window = main_window_module.MainWindow()
    detector_routes = []
    monkeypatch.setattr(
        window, "_open_analysis_launcher", lambda action: detector_routes.append(action)
    )
    try:
        assert window.analysis_library_button.text() == "Analysis Library"
        window.analysis_library_button.click()
        dialog = window.analysis_library_dialog
        assert dialog is not None and dialog.isVisible()
        detector = _find_entry(
            dialog.entries, "neuroscope.spike.detect-negative"
        )
        dialog.tree.setCurrentItem(_tree_item(dialog, detector.entry_id))
        dialog.open_button.click()
        assert detector_routes == ["detections"]
        assert window._prepared_execution is None
        assert window._execution_records == []

        window.analysis_library_button.click()
        dialog = window.analysis_library_dialog
        assert dialog is not None
        pipeline = _find_entry(dialog.entries, "workflow.pipelines")
        dialog.tree.setCurrentItem(_tree_item(dialog, pipeline.entry_id))
        dialog.open_button.click()
        assert window.workspace_tabs.tabText(
            window.workspace_tabs.currentIndex()
        ) == "Pipelines"
    finally:
        window.close()
