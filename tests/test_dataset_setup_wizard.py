import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from scipy.io import savemat

from neuroscope.dataset_loading import prepare_dataset
from neuroscope.exploration import MetadataStatus, SampleWindow
from neuroscope.mat_setup import (
    MatVariable,
    VariableSetup,
    apply_variable_setup,
    discover_mat_variables,
    suggested_kind,
)
from neuroscope.ui.context_help import ContextHelpButton
from neuroscope.ui.dataset_setup import DatasetSetupWizard
from neuroscope.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_discovery_and_variable_identity_for_classic_mat(tmp_path):
    path = tmp_path / "signals.mat"
    savemat(path, {"neural": np.zeros((2, 10)), "audio": np.arange(8), "label": "text"})
    variables = {item.name: item for item in discover_mat_variables(path)}
    assert set(variables) == {"neural", "audio"}
    assert variables["neural"].shape == (2, 10)
    assert variables["audio"].shape == (8,)
    assert suggested_kind(variables["neural"]) == "raw_voltage"
    assert variables["neural"].dtype == "MATLAB double"

    profiles = []
    for name, axis in (("neural", 0), ("audio", None)):
        prepared = prepare_dataset(
            path, variable_name=name, confirm_channel_axis=lambda _, axis=axis: axis
        )
        setup = VariableSetup(
            variables[name], suggested_kind(variables[name]), None, axis, None, False
        )
        configured = apply_variable_setup(prepared, setup)
        profiles.append(configured.profile)
        assert (
            configured.exploration.summary.metadata["signal_kind"].status.value
            == "inferred"
        )
        assert (
            configured.exploration.summary.metadata["sampling_rate_hz"].status.value
            == "unknown"
        )
        configured.close()
    assert profiles[0].dataset_id != profiles[1].dataset_id
    assert [profile.dataset_path for profile in profiles] == ["neural", "audio"]


def test_wizard_requires_orientation_and_keeps_suggestions_unconfirmed(
    app, tmp_path, monkeypatch
):
    path = tmp_path / "signals.mat"
    savemat(path, {"neural": np.zeros((2, 10)), "audio": np.arange(8)})
    wizard = DatasetSetupWizard(discover_mat_variables(path))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    wizard.accept()
    assert warnings and not wizard.configurations
    wizard.table.cellWidget(0, 6).setCurrentIndex(1)
    wizard.import_items[1].setCheckState(Qt.Checked)
    wizard.table.cellWidget(0, 5).setText("30000")
    wizard.table.cellWidget(0, 7).setText("uV")
    wizard.confirmations[0].setChecked(True)
    wizard.accept()
    assert len(wizard.configurations) == 2
    neural = wizard.configurations[0]
    assert (
        neural.confirmed
        and neural.sampling_rate_hz == 30000
        and neural.channel_axis == 0
    )
    assert not wizard.configurations[1].confirmed
    assert wizard.open_name == neural.variable.name
    prepared = prepare_dataset(
        path, variable_name=neural.variable.name, confirm_channel_axis=lambda _: 0
    )
    configured = apply_variable_setup(prepared, neural)
    assert (
        configured.exploration.summary.metadata["sampling_rate_hz"].status.value
        == "confirmed"
    )
    assert configured.exploration.summary.metadata["units"].status.value == "confirmed"
    configured.close()
    wizard.close()


def test_explicitly_entered_wizard_fields_confirm_individually(app, tmp_path):
    path = tmp_path / "explicit.mat"
    savemat(path, {"neural_signal": np.zeros((2, 20))})
    variable = discover_mat_variables(path)[0]
    wizard = DatasetSetupWizard((variable,))
    wizard.table.cellWidget(0, 6).setCurrentIndex(1)
    kind = wizard.table.cellWidget(0, 4)
    kind.setCurrentIndex(kind.findData("lfp"))
    kind.setCurrentIndex(kind.findData("raw_voltage"))
    wizard.table.cellWidget(0, 5).setText("30000")
    wizard.accept()
    setup = wizard.configurations[0]
    assert not wizard.confirmations[0].isChecked()
    assert setup.status_for("signal_kind") is MetadataStatus.CONFIRMED
    assert setup.status_for("sampling_rate_hz") is MetadataStatus.CONFIRMED
    assert setup.status_for("units") is MetadataStatus.UNKNOWN

    prepared = prepare_dataset(
        path, variable_name=variable.name, confirm_channel_axis=lambda _shape: 0
    )
    configured = apply_variable_setup(prepared, setup)
    summary = configured.exploration.summary.metadata
    assert summary["signal_kind"].status is MetadataStatus.CONFIRMED
    assert summary["sampling_rate_hz"].status is MetadataStatus.CONFIRMED
    assert summary["units"].status is MetadataStatus.UNKNOWN
    assert configured.profile.metadata_provenance["sampling_rate_hz"] == (
        "researcher-entered or confirmed in Dataset Setup Wizard"
    )
    configured.close()
    wizard.close()


def test_unreviewed_imported_metadata_retains_origin_and_inferred_status(app):
    variable = MatVariable(
        "imported_neural",
        (2, 10),
        "MATLAB double",
        {"signal_kind": "raw_voltage", "sampling_rate_hz": 20000, "units": "uV"},
    )
    wizard = DatasetSetupWizard((variable,))
    wizard.table.cellWidget(0, 6).setCurrentIndex(1)
    wizard.accept()
    setup = wizard.configurations[0]
    assert setup.status_for("signal_kind") is MetadataStatus.INFERRED
    assert setup.status_for("sampling_rate_hz") is MetadataStatus.INFERRED
    assert setup.provenance_for("signal_kind") == "imported from MATLAB variable metadata"
    assert setup.provenance_for("sampling_rate_hz") == "imported from MATLAB variable metadata"
    wizard.close()


def test_wizard_prefers_configured_raw_neural_variable(tmp_path):
    path = tmp_path / "signals.mat"
    savemat(path, {"MUAtraces": np.zeros(10), "neural_signal": np.zeros(10)})
    wizard = DatasetSetupWizard(discover_mat_variables(path))
    assert wizard.open_box.currentData() == "neural_signal"
    wizard.close()


def test_confirm_all_selected_marks_review_without_filling_unknown_metadata(app, tmp_path):
    path = tmp_path / "signals.mat"
    savemat(path, {"neural": np.arange(5), "audio": np.arange(7)})
    wizard = DatasetSetupWizard(discover_mat_variables(path))
    wizard.import_items[1].setCheckState(Qt.Checked)
    wizard.confirm_all_button.click()
    assert all(item.isChecked() for item in wizard.confirmations)
    help_buttons = wizard.findChildren(ContextHelpButton)
    assert help_buttons and help_buttons[0].accessibleName() == "Help: Metadata confirmation"
    wizard.accept()
    assert all(setup.confirmed for setup in wizard.configurations)
    assert all(setup.sampling_rate_hz is None and setup.units is None for setup in wizard.configurations)
    assert wizard.findChildren(type(wizard.confirmations[0]))
    wizard.close()


@pytest.mark.parametrize("rate", [0, -1, float("nan"), float("inf")])
def test_invalid_rates_rejected(app, tmp_path, monkeypatch, rate):
    path = tmp_path / "signal.mat"
    savemat(path, {"audio": np.arange(5)})
    wizard = DatasetSetupWizard(discover_mat_variables(path))
    wizard.table.cellWidget(0, 5).setText(str(rate))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    wizard.accept()
    assert warnings and not wizard.configurations
    wizard.close()


def test_synthetic_v73_discovery_and_bounded_selection():
    path = (
        Path(__file__).parents[1]
        / "examples/synthetic_neural_recording/demo_recording.mat"
    )
    variables = {item.name: item for item in discover_mat_variables(path)}
    assert set(variables) == {
        "channel_neural_data",
        "channel_lfp_data",
        "filtered_audio_data",
        "MUAtraces",
    }
    assert variables["channel_neural_data"].shape == (16, 180000)
    assert variables["MUAtraces"].shape == (6000, 4)
    prepared = prepare_dataset(
        path, variable_name="channel_neural_data", confirm_channel_axis=lambda _: 0
    )
    assert prepared.profile.content_validation == "windowed"
    assert prepared.exploration.window(SampleWindow(10, 20), channel_index=1).shape == (
        10,
    )
    prepared.close()


def test_unsupported_numeric_shapes_are_visible_but_cannot_be_imported(app, tmp_path):
    path = tmp_path / "dimensions.mat"
    savemat(path, {"volume": np.zeros((2, 3, 4)), "trace": np.arange(5)})
    variables = discover_mat_variables(path)
    wizard = DatasetSetupWizard(variables)
    row = next(i for i, item in enumerate(variables) if item.name == "volume")
    assert not variables[row].supported
    assert not wizard.import_items[row].flags() & Qt.ItemIsUserCheckable
    wizard.close()


def test_selected_variables_remain_available_for_later_open(app, tmp_path, monkeypatch):
    from neuroscope.ui import main_window as main

    path = tmp_path / "signals.mat"
    savemat(path, {"neural": np.arange(5), "audio": np.arange(7)})
    window = main.MainWindow()
    opened = []

    def accept_both(wizard):
        wizard.import_items[1].setCheckState(Qt.Checked)
        wizard.accept()
        return wizard.result()

    monkeypatch.setattr(
        main.QFileDialog, "getOpenFileName", lambda *args: (str(path), "")
    )
    monkeypatch.setattr(DatasetSetupWizard, "exec", accept_both)
    monkeypatch.setattr(
        window,
        "_open_mat_setup",
        lambda path, setup: opened.append(setup.variable.name),
    )
    window.load_dataset()
    assert len(window._mat_setups) == 2
    assert window.configured_variables_button.isEnabled()
    monkeypatch.setattr(main.QInputDialog, "getItem", lambda *args: ("audio", True))
    window.open_configured_variable()
    assert opened == ["neural", "audio"]
    window.close()


def test_opening_another_variable_preserves_its_identity_and_metadata(
    app, tmp_path, monkeypatch
):
    from neuroscope.ui import main_window as main

    path = tmp_path / "signals.mat"
    savemat(path, {"neural": np.arange(5), "audio": np.arange(7)})
    variables = discover_mat_variables(path)
    window = main.MainWindow()
    resolutions = []
    monkeypatch.setattr(
        window,
        "_resolve_project_source",
        lambda prepared: resolutions.append(prepared) or prepared,
    )

    def commit(prepared):
        if window.active_dataset is not None:
            window.active_dataset.close()
        window.active_dataset = prepared

    monkeypatch.setattr(window, "_commit_dataset", commit)
    for variable, kind in zip(variables, ("raw_voltage", "audio"), strict=True):
        window._open_mat_setup(
            path, VariableSetup(variable, kind, 30000, None, "uV", True)
        )
    assert len(resolutions) == 1
    assert window.active_dataset.profile.dataset_path == "audio"
    assert (
        window.active_dataset.exploration.summary.metadata[
            "sampling_rate_hz"
        ].status.value
        == "confirmed"
    )
    assert window.active_dataset.profile.dataset_id != resolutions[0].profile.dataset_id
    window.active_dataset.close()
    window.active_dataset = None
    window.close()


def test_confirmed_variable_metadata_survives_project_reopen(app, tmp_path, monkeypatch):
    from neuroscope.ui import main_window as main

    for method in ("question", "critical", "warning"):
        monkeypatch.setattr(main.QMessageBox, method, lambda *a, **k: pytest.fail(str(a)))

    path = tmp_path / "multimodal.mat"
    savemat(path, {"neural": np.zeros((2, 100)), "audio": np.zeros(200)})
    variables = {item.name: item for item in discover_mat_variables(path)}
    window = main.MainWindow()
    neural = VariableSetup(variables["neural"], "raw_voltage", 30000, 0, "uV", True, "bandpass")
    audio = VariableSetup(variables["audio"], "audio", 44100, None, "V", True)
    window._open_mat_setup(path, neural)
    window._open_mat_setup(path, audio)
    assert window.active_dataset.profile.metadata.sampling_rate_hz == 44100
    assert window._saved_mat_profiles(path)["neural"].metadata.sampling_rate_hz == 30000
    monkeypatch.setattr(main.QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    monkeypatch.setattr(main.QInputDialog, "getText", lambda *a, **k: ("saved", True))
    assert window.save_quick_session_as_project()
    window.close()

    reopened = main.MainWindow()
    reopened.open_project(str(tmp_path / "saved"))
    profiles = reopened._saved_mat_profiles(path)
    assert profiles["neural"].metadata.sampling_rate_hz == 30000
    assert profiles["audio"].metadata.sampling_rate_hz == 44100
    wizard = DatasetSetupWizard(tuple(variables.values()), profiles=profiles)
    assert all(box.isChecked() for box in wizard.confirmations)
    wizard.close()
    reopened._open_mat_setup(path, neural)
    assert reopened.active_dataset.exploration.summary.metadata["filtering_description"].status.value == "confirmed"
    reopened.close()


def test_dataset_explorer_groups_variables_and_opens_selection_directly(app, tmp_path, monkeypatch):
    path = tmp_path / "signals.mat"
    variables = (
        MatVariable("channel_neural_data", (2, 20), "MATLAB double", {}),
        MatVariable("channel_lfp_data", (2, 20), "MATLAB double", {}),
        MatVariable("filtered_audio_data", (20,), "MATLAB double", {}),
        MatVariable("MUAtraces", (20, 2), "MATLAB double", {}),
        MatVariable("custom_data", (20,), "MATLAB double", {}),
    )
    setups = tuple(
        VariableSetup(variable, kind, 30000 if kind != "audio" else 44100,
                      0 if len(variable.shape) == 2 else None, "uV", True)
        for variable, kind in zip(
            variables, ("raw_voltage", "lfp", "audio", "mua", None), strict=True
        )
    )
    window = MainWindow()
    window._mat_setup_path = path
    window._mat_setup_signature = (0, 0)
    window._mat_setups = setups
    window._refresh_dataset_explorer()
    groups = {
        window.dataset_explorer.topLevelItem(index).text(0).split(" (")[0]:
        window.dataset_explorer.topLevelItem(index)
        for index in range(window.dataset_explorer.topLevelItemCount())
    }
    assert set(groups) == {
        "Raw neural voltage", "LFP", "Audio and behavioral signals",
        "MUA and spike events", "Other configured signals",
    }
    opened = []
    monkeypatch.setattr(window, "_open_mat_setup", lambda source, setup: opened.append((source, setup.variable.name)))
    item = groups["Audio and behavioral signals"].child(0)
    tooltip = item.toolTip(0)
    window.dataset_explorer.itemDoubleClicked.emit(item, 0)
    assert opened == [(path, "filtered_audio_data")]
    assert "Sampling rate: 44100 Hz [confirmed;" in tooltip
    window.close()


def test_focus_mode_restores_dataset_explorer_with_escape(app):
    window = MainWindow()
    window.show()
    app.processEvents()
    window.workspace_tabs.setCurrentIndex(0)
    initial_tab = window.workspace_tabs.currentIndex()
    window.focus_mode_button.setChecked(True)
    app.processEvents()
    assert window._sidebar_collapsed
    assert window.project_row_widget.isHidden()
    assert window.workspace_tabs.currentIndex() == initial_tab
    QTest.keyClick(window.workspace_tabs, Qt.Key_Escape)
    app.processEvents()
    assert not window.focus_mode_button.isChecked()
    assert not window._sidebar_collapsed
    assert not window.project_row_widget.isHidden()
    assert window.workspace_tabs.currentIndex() == initial_tab
    window.close()
