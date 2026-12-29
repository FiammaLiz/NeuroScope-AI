import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QScrollArea
from scipy.io import savemat

from neuroscope.analysis.contracts import SampleInterval
from neuroscope.audio_visualization import EnvelopeConfig, SpectrogramConfig
from neuroscope.dataset_loading import prepare_dataset
from neuroscope.mat_setup import (
    VariableSetup,
    apply_variable_setup,
    discover_mat_variables,
)
from neuroscope.signal_sources import SignalSubplot
from neuroscope.ui import main_window as main_window_module
from neuroscope.ui.audio_plot_dialog import AudioPlotChoice, AudioPlotDialog
from neuroscope.ui.context_help import ContextHelpButton
from neuroscope.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _variable_setups(path, definitions):
    variables = {item.name: item for item in discover_mat_variables(path)}
    return tuple(
        VariableSetup(
            variables[name], signal_kind, sampling_rate, channel_axis, units, True
        )
        for name, signal_kind, sampling_rate, channel_axis, units in definitions
    )


def _configured_dataset(path, setup):
    prepared = prepare_dataset(
        path,
        variable_name=setup.variable.name,
        confirm_channel_axis=lambda _shape: setup.channel_axis,
    )
    assert prepared is not None
    return apply_variable_setup(prepared, setup)


def _variable_item(window, name):
    for index in range(window.dataset_explorer.topLevelItemCount()):
        parent = window.dataset_explorer.topLevelItem(index)
        for child_index in range(parent.childCount()):
            child = parent.child(child_index)
            if (
                child.data(0, Qt.UserRole + 1) == "variable"
                and child.data(0, Qt.UserRole) == name
            ):
                return child
    raise AssertionError(f"configured variable {name!r} is not in the explorer")


def _subplot_item(window, source_id):
    for index in range(window.dataset_explorer.topLevelItemCount()):
        parent = window.dataset_explorer.topLevelItem(index)
        for child_index in range(parent.childCount()):
            child = parent.child(child_index)
            if (
                child.data(0, Qt.UserRole + 1) == "subplot"
                and child.data(0, Qt.UserRole + 2) == source_id
            ):
                return child
    raise AssertionError(f"subplot for source {source_id!r} is not in the explorer")


def _wait_for_view(window, app, name, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if not any(worker._view_name == name and thread.isRunning() for thread, worker in window._view_workers):
            app.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError(f"{name} worker did not finish")


def _add_variable(window, name, representations=("oscillogram",)):
    item = _variable_item(window, name)
    window.dataset_explorer.setCurrentItem(item)
    setup = next(value for value in window._mat_setups if value.variable.name == name)
    if setup.signal_kind == "audio":
        source = window._load_configured_signal_source(window._mat_setup_path, setup)
        choices = []
        for representation in representations:
            if representation == "spectrogram":
                config = SpectrogramConfig(
                    window_unit="samples", window_size=256, overlap_percent=50,
                    fft_length=512, maximum_frequency_hz=setup.sampling_rate_hz / 2,
                )
            elif representation == "envelope":
                config = EnvelopeConfig(
                    method="rms", window_unit="samples", window_size=101,
                )
            else:
                config = None
            choices.append(
                AudioPlotChoice(
                    source.source_id, 0, representation, "top", 0,
                    source.sample_count, config,
                )
            )
        window._add_audio_plot_choices(tuple(choices))
    else:
        window._add_selected_to_signal_view()


def test_independent_sources_render_with_separate_rates_and_analysis_target(
    app, tmp_path
):
    path = tmp_path / "independent_sources.mat"
    neural = np.arange(40, dtype=np.float64).reshape(2, 20)
    audio = np.linspace(-1, 1, 30)
    lfp = np.arange(180, dtype=np.float64).reshape(3, 60)
    savemat(path, {"neural": neural, "audio": audio, "lfp": lfp})
    setups = _variable_setups(
        path,
        (
            ("neural", "raw_voltage", 10, 0, "uV"),
            ("audio", "audio", 30, None, "arbitrary"),
            ("lfp", "lfp", 30, 0, "uV"),
        ),
    )
    by_name = {setup.variable.name: setup for setup in setups}
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(_configured_dataset(path, by_name["neural"]))
    initial_registration = window.active_registration
    window._mat_setup_path = path
    stat = path.stat()
    window._mat_setup_signature = (stat.st_size, stat.st_mtime_ns)
    window._mat_setups = setups
    window._refresh_dataset_explorer()

    window.display_channel_list.blockSignals(True)
    window.display_channel_list.item(1).setCheckState(Qt.Unchecked)
    window.display_channel_list.blockSignals(False)
    window.navigation_state.select_channels((0,))
    window._redraw_navigation_view()

    _add_variable(window, "audio")
    _add_variable(window, "lfp")

    assert window.active_registration is initial_registration
    assert window.active_dataset.profile.dataset_path == "neural"
    assert len(window.signal_sources.values()) == 3
    assert len(window.figure.axes) == 3
    assert [axis.get_xlim() for axis in window.figure.axes] == [
        (0.0, 1.0), (0.0, 2.0), (0.0, 2.0)
    ]
    assert window.figure.axes[0].get_ylabel() == "Value (arbitrary; CONFIRMED)"
    np.testing.assert_array_equal(window.figure.axes[0].lines[0].get_ydata(), audio)

    lfp_item = _subplot_item(window, window.signal_sources.find_mat_variable(path, "lfp").source_id)
    window.dataset_explorer.setCurrentItem(lfp_item)
    window.subplot_channel_box.setCurrentIndex(window.subplot_channel_box.findData(2))
    assert window.signal_subplots[-1].channel_index == 2
    np.testing.assert_array_equal(window.figure.axes[2].lines[0].get_ydata(), lfp[2])
    window.figure.axes[2].set_xlim(0.2, 0.8)
    assert window.signal_subplots[-1].window.start == 6
    assert window.signal_subplots[-1].window.stop == 24
    np.testing.assert_array_equal(window.figure.axes[2].lines[0].get_ydata(), lfp[2, 6:24])
    independent_limits = tuple(window.figure.axes[2].get_xlim())
    window.figure.axes[0].set_xlim(0.2, 1.8)
    assert tuple(window.figure.axes[2].get_xlim()) == independent_limits

    audio_source = window.signal_sources.find_mat_variable(path, "audio")
    assert audio_source is not None
    reference = audio_source.registration.reference(
        (0,),
        SampleInterval(start=0, stop=5),
    )
    window.dataset_explorer.setCurrentItem(_subplot_item(window, audio_source.source_id))
    window._remove_selected_signal_subplot()
    assert len(window.signal_subplots) == 1
    assert len(window.signal_sources.values()) == 3
    np.testing.assert_array_equal(
        window.dataset_store.resolve(reference).channels[0].samples, audio[:5]
    )
    window.close()


def test_official_synthetic_demo_renders_neural_audio_mua_and_lfp_together(app):
    path = (
        Path(__file__).parents[1]
        / "examples/synthetic_neural_recording/demo_recording.mat"
    )
    setups = _variable_setups(
        path,
        (
            ("channel_neural_data", "raw_voltage", 30_000, 0, "uV"),
            ("filtered_audio_data", "audio", 30_000, None, "arbitrary"),
            ("MUAtraces", "mua", 1_000, 1, "events/s/channel"),
            ("channel_lfp_data", "lfp", 30_000, 0, "uV"),
        ),
    )
    by_name = {setup.variable.name: setup for setup in setups}
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(
        _configured_dataset(path, by_name["channel_neural_data"])
    )
    window.display_channel_list.blockSignals(True)
    for index in range(1, window.display_channel_list.count()):
        window.display_channel_list.item(index).setCheckState(Qt.Unchecked)
    window.display_channel_list.blockSignals(False)
    window.navigation_state.select_channels((0,))
    window._redraw_navigation_view()
    stat = path.stat()
    window._mat_setup_path = path
    window._mat_setup_signature = (stat.st_size, stat.st_mtime_ns)
    window._mat_setups = setups
    window._refresh_dataset_explorer()

    _add_variable(
        window,
        "filtered_audio_data",
        representations=("oscillogram", "spectrogram", "envelope"),
    )
    for name in ("MUAtraces", "channel_lfp_data"):
        _add_variable(window, name)
    QTest.qWait(1_000)

    assert window.active_dataset.profile.dataset_path == "channel_neural_data"
    assert len(window.figure.axes) == 6
    assert len(window.signal_sources.values()) == 4
    plotted_sources = [
        (window.signal_sources.get(source_id).variable_name, plot_id)
        for source_id, _channel, plot_id in window._plot_source_by_axis.values()
        if plot_id is not None
    ]
    assert [name for name, _plot_id in plotted_sources[:3]] == [
        "filtered_audio_data", "filtered_audio_data", "filtered_audio_data"
    ]
    assert {name for name, _plot_id in plotted_sources} == {
        "filtered_audio_data", "MUAtraces", "channel_lfp_data"
    }
    audio_representations = [
        item.representation
        for item in window.signal_subplots
        if window.signal_sources.get(item.source_id).variable_name == "filtered_audio_data"
    ]
    assert audio_representations == ["oscillogram", "spectrogram", "envelope"]
    transformed_representations = {
        item.representation
        for item in window.signal_subplots
        if item.plot_id in window._subplot_transform_cache
    }
    assert transformed_representations == {"spectrogram", "envelope"}
    assert all(
        axis.get_title(loc="left").find("filtered_audio_data") >= 0
        for axis in window.figure.axes[:3]
    )
    assert all(axis._left_title.get_wrap() for axis in window.figure.axes[:3])
    assert window.figure.subplotpars.hspace >= 0.55
    assert window.dataset_explorer.textElideMode() == Qt.ElideMiddle
    audio_source = window.signal_sources.find_mat_variable(path, "filtered_audio_data")
    assert audio_source is not None
    audio_plot = _subplot_item(window, audio_source.source_id)
    assert "Signal type: audio" in audio_plot.toolTip(0)
    assert "Sampling rate: 30000.0 Hz [confirmed]" in audio_plot.toolTip(0)
    assert [axis.get_xlim() for axis in window.figure.axes] == [
        (0.0, 6.0), (0.0, 6.0), (0.0, 6.0),
        (0.0, 6.0), (0.0, 6.0), (0.0, 6.0)
    ]
    assert "events/s/channel" in window.figure.axes[4].get_ylabel()
    assert "uV" in window.figure.axes[5].get_ylabel()
    window.close()


def test_audio_plot_dialog_exposes_independent_representations_and_explicit_order(app, tmp_path):
    path = tmp_path / "audio_dialog.mat"
    savemat(path, {"audio": np.sin(np.arange(2_000) * 2 * np.pi / 100)})
    setup = _variable_setups(path, (("audio", "audio", 1_000, None, "arbitrary"),))[0]
    source = _configured_dataset(path, setup)
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(source)
    registered = window.signal_sources.get(source.profile.dataset_id)
    dialog = AudioPlotDialog(registered, tuple(window.signal_sources.values()), window)
    assert dialog.oscillogram_check.isChecked()
    assert dialog.spectrogram_check.isChecked()
    assert dialog.envelope_check.isChecked()
    choices = dialog.choices()
    assert [item.representation for item in choices] == ["oscillogram", "spectrogram", "envelope"]
    assert all(item.position == "top" for item in choices)
    assert dialog.maximumHeight() <= int(app.primaryScreen().availableGeometry().height() * 0.9)
    assert dialog.findChild(QScrollArea) is not None
    assert window.active_dataset is source
    window.close()


def test_contextual_analysis_navigation_requires_confirmed_compatible_target(app, tmp_path):
    window = MainWindow()
    assert not window.mua_parameters_group.isChecked()
    assert not hasattr(window, "analysis_launcher_toolbar")
    assert not hasattr(window, "analysis_launcher_buttons")
    assert not hasattr(window, "sidebar_tabs")
    assert [
        window.workspace_tabs.tabText(index)
        for index in range(window.workspace_tabs.count())
    ] == ["Signal & detections", "Waveforms", "ISIs", "MUAtrace", "Pipelines", "Literature"]
    assert not window.open_detection_controls_button.isEnabled()

    path = tmp_path / "launcher_neural.mat"
    savemat(path, {"neural": np.arange(1_000, dtype=np.float64)})
    setup = _variable_setups(
        path, (("neural", "raw_voltage", 1_000, None, "uV"),)
    )[0]
    window._ensure_quick_session = lambda: None
    window._commit_dataset(_configured_dataset(path, setup))
    assert window.dataset_summary_label.toolTip() == window.dataset_summary_label.text()
    assert window.open_detection_controls_button.isEnabled()
    window._open_analysis_launcher("mua")
    assert window.workspace_tabs.tabText(window.workspace_tabs.currentIndex()) == "MUAtrace"
    assert window.mua_parameters_group.isChecked()
    window.workspace_tabs.setCurrentIndex(0)
    window.open_detection_controls_button.click()
    assert window.workspace_tabs.tabText(window.workspace_tabs.currentIndex()) == "Signal & detections"
    assert not window.detector_settings_dialog.isModal()
    assert window.detector_settings_dialog.findChild(QScrollArea) is not None
    assert "Active analysis source: neural" in window.detection_target_label.text()
    robot = window.assistant_floating_button
    assert robot.accessibleName() == "Open Research Assistant"
    assert "scientific research assistant" in robot.accessibleDescription().lower()
    window.close()


def test_capability_controls_distinguish_active_analysis_and_selected_display_sources(
    app, tmp_path
):
    path = tmp_path / "capability_targets.mat"
    savemat(
        path,
        {
            "neural": np.arange(1_000, dtype=np.float64),
            "audio": np.sin(np.arange(2_000, dtype=np.float64)),
            "lfp": np.arange(1_000, dtype=np.float64),
        },
    )
    setups = _variable_setups(
        path,
        (
            ("neural", "raw_voltage", 1_000, None, "uV"),
            ("audio", "audio", 2_000, None, "arbitrary"),
            ("lfp", "lfp", 1_000, None, "uV"),
        ),
    )
    by_name = {item.variable.name: item for item in setups}
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(_configured_dataset(path, by_name["neural"]))
    window._mat_setup_path = path
    stat = path.stat()
    window._mat_setup_signature = (stat.st_size, stat.st_mtime_ns)
    window._mat_setups = setups
    window._refresh_dataset_explorer()

    # The analysis target remains neural while the explorer selection controls
    # which display representations can be added.
    assert window.open_detection_controls_button.isEnabled()
    assert not hasattr(window, "analysis_launcher_toolbar")
    window.dataset_explorer.setCurrentItem(_variable_item(window, "audio"))
    assert window.open_detection_controls_button.isEnabled()
    assert window.add_signal_plot_button.isEnabled()

    window.dataset_explorer.setCurrentItem(_variable_item(window, "lfp"))
    assert window.open_detection_controls_button.isEnabled()
    assert window.signal_capability_label.text().startswith(
        "Selected display source: lfp (confirmed)"
    )
    assert "Active analysis target:" in window.signal_capability_label.text()
    window.close()


def test_inferred_modality_keeps_detection_controls_disabled(app, tmp_path):
    path = tmp_path / "inferred_neural.mat"
    savemat(path, {"neural": np.arange(1_000, dtype=np.float64)})
    setup = _variable_setups(
        path,
        (("neural", "raw_voltage", 1_000, None, "uV"),),
    )[0]
    inferred_setup = replace(setup, confirmed=False)
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(_configured_dataset(path, inferred_setup))
    assert not window.open_detection_controls_button.isEnabled()
    assert "inferred" in window.signal_capability_label.text()
    window.close()


def test_spectrogram_and_envelope_launchers_open_targeted_audio_configuration(
    app, tmp_path, monkeypatch
):
    path = tmp_path / "launcher_audio.mat"
    savemat(path, {"audio": np.sin(np.arange(800) / 20)})
    setup = _variable_setups(path, (("audio", "audio", 1_000, None, "arbitrary"),))[0]
    prepared = _configured_dataset(path, setup)
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(prepared)
    opened = []

    class Check:
        def __init__(self):
            self.value = False

        def setChecked(self, value):
            self.value = bool(value)

    class Dialog:
        def __init__(self, source, _candidates, _parent):
            self.source = source
            self.oscillogram_check = Check()
            self.spectrogram_check = Check()
            self.envelope_check = Check()
            opened.append(self)

        def exec(self):
            return QDialog.Rejected

    monkeypatch.setattr(main_window_module, "AudioPlotDialog", Dialog)
    window._open_analysis_launcher("spectrogram")
    assert opened[-1].source.source_id == window.active_registration.dataset.dataset_id
    assert not opened[-1].oscillogram_check.value
    assert opened[-1].spectrogram_check.value
    assert not opened[-1].envelope_check.value
    window._open_analysis_launcher("envelope")
    assert not opened[-1].oscillogram_check.value
    assert not opened[-1].spectrogram_check.value
    assert opened[-1].envelope_check.value
    window.close()


def test_scientific_parameter_help_icons_are_accessible(app):
    window = MainWindow()
    names = {button.accessibleName() for button in window.findChildren(ContextHelpButton)}
    assert "Help: Sampling rate" in names
    assert "Help: threshold_sd (negative MAD multiplier; dimensionless)" in names
    assert "Help: Pre-spike" in names
    assert "Help: Bin width" in names
    assert "Help: Signed threshold multiplier (stdmin)" in names
    window.close()


def test_relative_time_link_propagates_navigation_from_neural_and_spectrogram(app, tmp_path):
    path = tmp_path / "relative_time_link.mat"
    savemat(
        path,
        {
            "neural": np.arange(1_000, dtype=np.float64),
            "audio": np.sin(np.arange(600) * 2 * np.pi / 20),
            "amplitude_envelope": np.linspace(0, 1, 100),
        },
    )
    setups = _variable_setups(
        path,
        (
            ("neural", "raw_voltage", 1_000, None, "uV"),
            ("audio", "audio", 2_000, None, "arbitrary"),
            ("amplitude_envelope", "acoustic_envelope", 250, None, "arbitrary"),
        ),
    )
    neural = _configured_dataset(path, setups[0])
    audio = _configured_dataset(path, setups[1])
    envelope = _configured_dataset(path, setups[2])
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(neural)
    audio_source = window.signal_sources.register(audio)
    envelope_source = window.signal_sources.register(envelope)
    spectrogram = SignalSubplot.for_source(
        audio_source,
        representation="spectrogram",
        position="top",
        config=SpectrogramConfig(
            window_unit="samples",
            window_size=40,
            overlap_percent=50,
            maximum_frequency_hz=1_000,
        ),
    )
    window.signal_subplots.append(spectrogram)
    window.sync_x_axes_check.setChecked(True)
    window._redraw_navigation_view()

    def current_axis(source_id):
        return next(
            axis for axis, source in window._plot_source_by_axis.items()
            if source[0] == source_id
        )

    neural_axis = current_axis(neural.profile.dataset_id)
    spectrogram_axis = current_axis(audio_source.source_id)
    assert not neural_axis.get_shared_x_axes().joined(neural_axis, spectrogram_axis)
    window.relative_time_link_check.setChecked(True)
    app.processEvents()
    neural_axis = current_axis(neural.profile.dataset_id)
    spectrogram_axis = current_axis(audio_source.source_id)
    assert neural_axis.get_shared_x_axes().joined(neural_axis, spectrogram_axis)

    envelope_plot = SignalSubplot.for_source(
        envelope_source,
        representation="imported_envelope",
        position="bottom",
        associated_source_id=audio_source.source_id,
    )
    window.signal_subplots.append(envelope_plot)
    window._redraw_navigation_view()
    neural_axis = current_axis(neural.profile.dataset_id)
    spectrogram_axis = current_axis(audio_source.source_id)
    envelope_axis = current_axis(envelope_source.source_id)
    assert neural_axis.get_shared_x_axes().joined(neural_axis, envelope_axis)

    neural_axis.set_xlim(0.05, 0.2)
    app.processEvents()
    neural_axis = current_axis(neural.profile.dataset_id)
    spectrogram_axis = current_axis(audio_source.source_id)
    envelope_axis = current_axis(envelope_source.source_id)
    assert np.allclose(spectrogram_axis.get_xlim(), (0.05, 0.2))
    assert np.allclose(envelope_axis.get_xlim(), (0.05, 0.2))
    assert window.navigation_state.visible_window.start == 50
    assert window.navigation_state.visible_window.stop == 200
    window._on_cursor_motion(SimpleNamespace(inaxes=spectrogram_axis, xdata=0.12))
    assert all(line.get_visible() for line in window._cursor_lines.values())
    assert all(float(line.get_xdata()[0]) == pytest.approx(0.12) for line in window._cursor_lines.values())

    spectrogram_axis.set_xlim(0.1, 0.15)
    QTest.qWait(200)
    app.processEvents()
    neural_axis = current_axis(neural.profile.dataset_id)
    spectrogram_axis = current_axis(audio_source.source_id)
    envelope_axis = current_axis(envelope_source.source_id)
    assert np.allclose(neural_axis.get_xlim(), (0.1, 0.15))
    assert np.allclose(envelope_axis.get_xlim(), (0.1, 0.15))
    assert window.navigation_state.visible_window.start == 100
    assert window.navigation_state.visible_window.stop == 150
    assert "not acquisition alignment" in window.relative_time_link_status.text()
    assert audio_source.sample_count / 2_000 < neural.exploration.summary.sample_count / 1_000
    envelope_times = envelope_axis.lines[0].get_xdata()
    assert max(envelope_times) < envelope_source.sample_count / 250
    window.close()


def test_relative_time_link_excludes_unconfirmed_rate_and_keeps_y_independent(app, tmp_path):
    path = tmp_path / "relative_time_unknown.mat"
    savemat(path, {"neural": np.arange(1_000), "audio": np.arange(400)})
    setups = _variable_setups(
        path,
        (
            ("neural", "raw_voltage", 1_000, None, "uV"),
            ("audio", "audio", None, None, "arbitrary"),
        ),
    )
    neural = _configured_dataset(path, setups[0])
    audio = _configured_dataset(path, setups[1])
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(neural)
    audio_source = window.signal_sources.register(audio)
    plot = SignalSubplot.for_source(audio_source, representation="oscillogram", position="top")
    window.signal_subplots.append(plot)
    window.sync_x_axes_check.setChecked(True)
    window.relative_time_link_check.setChecked(True)
    window._redraw_navigation_view()
    neural_axis = next(
        axis for axis, source in window._plot_source_by_axis.items()
        if source[0] == neural.profile.dataset_id
    )
    audio_axis = next(
        axis for axis, source in window._plot_source_by_axis.items()
        if source[0] == audio_source.source_id
    )
    assert not neural_axis.get_shared_x_axes().joined(neural_axis, audio_axis)
    assert not neural_axis.get_shared_y_axes().joined(neural_axis, audio_axis)
    assert "Relative-time navigation is active" in window.relative_time_link_status.text()
    window.close()


def test_official_demo_wheel_navigation_links_all_rendered_modalities(
    app, monkeypatch
):
    """Exercise linked rendered axes through the configured-variable GUI flow."""
    path = (
        Path(__file__).parents[1]
        / "examples/synthetic_neural_recording/demo_recording.mat"
    )
    setups = _variable_setups(
        path,
        (
            ("channel_neural_data", "raw_voltage", 30_000, 0, "uV"),
            ("filtered_audio_data", "audio", 30_000, None, "arbitrary"),
        ),
    )
    setup_by_name = {item.variable.name: item for item in setups}
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(
        _configured_dataset(path, setup_by_name["channel_neural_data"])
    )
    window._mat_setup_path = path
    stat = path.stat()
    window._mat_setup_signature = (stat.st_size, stat.st_mtime_ns)
    window._mat_setups = setups
    window._refresh_dataset_explorer()
    window.show()
    app.processEvents()

    # Accept the real configuration dialog with its default oscilloscope,
    # spectrogram, and RMS-envelope selections; the MainWindow button dispatch,
    # source registration, choices, and rendered axes are all exercised.
    monkeypatch.setattr(
        AudioPlotDialog, "exec", lambda _dialog: QDialog.Accepted
    )
    audio_item = _variable_item(window, "filtered_audio_data")
    window.dataset_explorer.setCurrentItem(audio_item)
    QTest.mouseClick(window.add_signal_plot_button, Qt.LeftButton)
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        app.processEvents()
        if not any(
            worker._view_name.startswith("subplot-transform:")
            and thread.isRunning()
            for thread, worker in window._view_workers
        ):
            app.processEvents()
            break
        time.sleep(0.005)

    def rendered_axes():
        axes = {"neural": None}
        for axis, source in window._plot_source_by_axis.items():
            if source[2] is not None:
                axes[source[2]] = axis
            elif (
                window.active_registration is not None
                and source[0] == window.active_registration.dataset.dataset_id
            ):
                axes["neural"] = axis
        return axes

    def axis_for_representation(representation):
        plot = next(
            item for item in window.signal_subplots
            if item.representation == representation
        )
        return rendered_axes()[plot.plot_id]

    assert {plot.representation for plot in window.signal_subplots} == {
        "oscillogram", "spectrogram", "envelope"
    }
    window.sync_x_axes_check.setChecked(True)
    window.relative_time_link_check.setChecked(True)
    app.processEvents()

    def wheel_over(axis):
        left, right = axis.get_xlim()
        bottom, top = axis.get_ylim()
        display_x, display_y = axis.transData.transform(
            ((left + right) / 2, (bottom + top) / 2)
        )
        position = QPointF(float(display_x), float(window.canvas.height() - display_y))
        event = QWheelEvent(
            position,
            QPointF(window.canvas.mapToGlobal(position.toPoint())),
            QPoint(),
            QPoint(0, 120),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(window.canvas, event)
        QTest.qWait(250)
        app.processEvents()
        limits = [axis.get_xlim() for axis in window.figure.axes]
        assert all(np.allclose(limits[0], value) for value in limits[1:])

    # Axes are looked up again after each redraw because transformed views can
    # be rebuilt when their bounded source interval changes.
    # Simulate the Qt backend losing Matplotlib's shared-axis membership for a
    # transformed axis. Application-level synchronization must still propagate
    # the physical-time viewport and survive the transform-triggered redraw.
    spectrogram_axis = axis_for_representation("spectrogram")
    spectrogram_axis._shared_axes["x"].remove(spectrogram_axis)
    wheel_over(spectrogram_axis)
    for representation in ("oscillogram", "envelope"):
        wheel_over(axis_for_representation(representation))
    wheel_over(rendered_axes()["neural"])

    before_add = tuple(window.figure.axes[0].get_xlim())
    window.dataset_explorer.setCurrentItem(
        _variable_item(window, "filtered_audio_data")
    )
    QTest.mouseClick(window.add_signal_plot_button, Qt.LeftButton)
    assert len(window.signal_subplots) == 6
    assert all(
        np.allclose(axis.get_xlim(), before_add)
        for axis in window.figure.axes
    )

    window.navigation_toolbar.home()
    app.processEvents()
    home_limits = [axis.get_xlim() for axis in window.figure.axes]
    assert all(np.allclose(home_limits[0], value) for value in home_limits[1:])

    window.sync_x_axes_check.setChecked(False)
    app.processEvents()
    axes = rendered_axes()
    neural_axis = axes["neural"]
    other_axis = axes[next(key for key in axes if key != "neural")]
    neural_before = tuple(neural_axis.get_xlim())
    other_before = tuple(other_axis.get_xlim())
    left, right = other_axis.get_xlim()
    event = SimpleNamespace(
        inaxes=other_axis,
        xdata=(left + right) / 2,
        ydata=0.0,
        step=1.0,
        key=None,
        guiEvent=SimpleNamespace(
            angleDelta=lambda: SimpleNamespace(y=lambda: 120),
            pixelDelta=lambda: SimpleNamespace(y=lambda: 0),
            modifiers=lambda: Qt.NoModifier,
            accept=lambda: None,
        ),
    )
    window._on_plot_scroll(event)
    assert tuple(neural_axis.get_xlim()) == pytest.approx(neural_before)
    assert tuple(other_axis.get_xlim()) != pytest.approx(other_before)
    window.close()


def test_cursor_waveform_inspector_reads_original_samples_and_clips_boundaries(app, tmp_path):
    path = tmp_path / "inspector.mat"
    signal = np.arange(20, dtype=np.float64)
    savemat(path, {"neural": signal})
    setup = _variable_setups(path, (("neural", "raw_voltage", 1_000, None, "uV"),))[0]
    prepared = _configured_dataset(path, setup)
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(prepared)
    direct_reference = window.active_registration.reference(
        (0,), SampleInterval(start=0, stop=3)
    )
    np.testing.assert_array_equal(
        window.dataset_store.resolve(direct_reference).channels[0].samples,
        signal[:3],
    )
    window.show_waveform_inspector_check.setChecked(True)
    window._cursor_selection(0, 0)
    assert not window.waveform_inspector_panel.isHidden()
    assert window._waveform_inspector_timer.isActive()
    window._waveform_inspector_timer.stop()
    window._start_cursor_inspector()
    _wait_for_view(window, app, "waveform_inspector")

    assert window.waveform_inspector_figure.axes
    axis = window.waveform_inspector_figure.axes[0]
    np.testing.assert_array_equal(axis.lines[0].get_ydata(), signal[:3])
    assert "samples [0, 3)" in window.waveform_inspector_status.text()
    assert "clipped at recording boundary" in window.waveform_inspector_status.text()

    window.waveform_inspector_pin.setChecked(True)
    window._cursor_selection(0, 10)
    QTest.qWait(200)
    assert int(window._waveform_inspector_data["center_sample"]) == 0
    window.close()


def test_imported_envelope_requires_explicit_source_and_keeps_its_timebase(app, tmp_path):
    path = tmp_path / "audio_and_envelope.mat"
    savemat(
        path,
        {
            "neural": np.zeros(20),
            "audio": np.sin(np.arange(100) * 2 * np.pi / 10),
            "amplitude_envelope": np.linspace(0, 1, 50),
        },
    )
    setups = _variable_setups(
        path,
        (
            ("neural", "raw_voltage", 1_000, None, "uV"),
            ("audio", "audio", 1_000, None, "arbitrary"),
            ("amplitude_envelope", "acoustic_envelope", 50, None, "arbitrary"),
        ),
    )
    by_name = {item.variable.name: item for item in setups}
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(_configured_dataset(path, by_name["neural"]))
    window._mat_setup_path = path
    window._mat_setups = setups
    stat = path.stat()
    window._mat_setup_signature = (stat.st_size, stat.st_mtime_ns)
    audio = window._load_configured_signal_source(path, by_name["audio"])
    envelope = window._load_configured_signal_source(path, by_name["amplitude_envelope"])

    dialog = AudioPlotDialog(audio, (audio, envelope), window)
    dialog.oscillogram_check.setChecked(False)
    dialog.spectrogram_check.setChecked(False)
    dialog.envelope_method.setCurrentIndex(dialog.envelope_method.findData("imported"))
    dialog.imported_envelope_box.setCurrentIndex(
        dialog.imported_envelope_box.findData(envelope.source_id)
    )
    choice, = dialog.choices()
    assert choice.representation == "imported_envelope"
    assert choice.source_id == envelope.source_id
    assert choice.associated_source_id == audio.source_id
    window._add_audio_plot_choices((choice,))
    assert window.active_dataset.profile.dataset_path == "neural"
    assert window.figure.axes[0].get_xlim() == (0.0, 1.0)
    assert "Time from this source's sample 0" in window.figure.axes[0].get_xlabel()
    window.close()


def test_imported_envelope_selection_cannot_be_silently_omitted(app, tmp_path):
    path = tmp_path / "audio_and_envelope_selection.mat"
    savemat(
        path,
        {
            "audio": np.sin(np.arange(100) * 2 * np.pi / 10),
            "amplitude_envelope": np.linspace(0, 1, 50),
        },
    )
    setups = _variable_setups(
        path,
        (
            ("audio", "audio", 1_000, None, "arbitrary"),
            ("amplitude_envelope", "acoustic_envelope", 500, None, "arbitrary"),
        ),
    )
    audio = _configured_dataset(path, setups[0])
    window = MainWindow()
    window._ensure_quick_session = lambda: None
    window._commit_dataset(audio)
    registered_audio = window.signal_sources.get(audio.profile.dataset_id)
    registered_envelope = window._load_configured_signal_source(path, setups[1])

    dialog = AudioPlotDialog(registered_audio, (registered_audio, registered_envelope), window)
    dialog.oscillogram_check.setChecked(False)
    dialog.spectrogram_check.setChecked(False)
    dialog.envelope_method.setCurrentIndex(dialog.envelope_method.findData("imported"))
    dialog.imported_envelope_box.setCurrentIndex(0)
    with pytest.raises(ValueError, match="Select an imported envelope source"):
        dialog.choices()
    window.close()
