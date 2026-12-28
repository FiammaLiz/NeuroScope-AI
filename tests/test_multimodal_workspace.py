import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from scipy.io import savemat

from neuroscope.analysis.contracts import SampleInterval
from neuroscope.dataset_loading import prepare_dataset
from neuroscope.mat_setup import (
    VariableSetup,
    apply_variable_setup,
    discover_mat_variables,
)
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


def _add_variable(window, name):
    item = _variable_item(window, name)
    window.dataset_explorer.setCurrentItem(item)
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
        (0.0, 2.0), (0.0, 1.0), (0.0, 2.0)
    ]
    assert window.figure.axes[1].get_ylabel() == "Value (arbitrary; CONFIRMED)"
    np.testing.assert_array_equal(window.figure.axes[1].lines[0].get_ydata(), audio)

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

    for name in ("filtered_audio_data", "MUAtraces", "channel_lfp_data"):
        _add_variable(window, name)

    assert window.active_dataset.profile.dataset_path == "channel_neural_data"
    assert len(window.figure.axes) == 4
    assert len(window.signal_sources.values()) == 4
    plotted_source_names = {
        window.signal_sources.get(source_id).variable_name
        for source_id, _channel, plot_id in window._plot_source_by_axis.values()
        if plot_id is not None
    }
    assert plotted_source_names == {
        "filtered_audio_data", "MUAtraces", "channel_lfp_data"
    }
    assert [axis.get_xlim() for axis in window.figure.axes] == [
        (0.0, 6.0), (0.0, 6.0), (0.0, 6.0), (0.0, 6.0)
    ]
    assert "events/s/channel" in window.figure.axes[2].get_ylabel()
    assert "uV" in window.figure.axes[3].get_ylabel()
    window.close()
