import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from scipy.io import savemat

from neuroscope.ui import main_window as main_window_module
from neuroscope.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance
    instance.processEvents()


@pytest.fixture
def window(app, monkeypatch):
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "question",
        lambda *args, **kwargs: main_window_module.QMessageBox.No,
    )
    instance = MainWindow()
    yield instance
    instance.close()


def _open(window, monkeypatch, path, *, project_response=None):
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "question",
        lambda *args, **kwargs: (
            main_window_module.QMessageBox.No
            if project_response is None else project_response
        ),
    )
    monkeypatch.setattr(
        main_window_module.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(path), ""),
    )
    window.load_dataset()


def _visible_state(window):
    axes = window.figure.axes
    plot_title = axes[0].get_title() if axes else None
    channels = tuple(
        window.channel_box.itemText(index)
        for index in range(window.channel_box.count())
    )
    plotted_values = tuple(
        tuple(axis.lines[0].get_ydata().tolist()) if axis.lines else None
        for axis in axes
    )
    return (
        window.active_dataset,
        window.project_label.text(),
        window.profile_view.toPlainText(),
        channels,
        plot_title,
        plotted_values,
        (
            window.navigation_state.selected_channels,
            window.navigation_state.visible_window,
        )
        if window.navigation_state is not None
        else None,
    )


def test_valid_dataset_commits_into_provenance_preserving_quick_session(
    window, monkeypatch, tmp_path
):
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    path = tmp_path / "recording.npy"
    np.save(path, values)
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )

    _open(window, monkeypatch, path)

    assert window.active_dataset is not None
    assert window.active_dataset.profile.metadata.channel_axis == 0
    assert window.project_label.text() == "recording.npy"
    assert "Dataset: recording.npy" in window.assistant_context_label.text()
    assert "Quick session" in window.assistant_context_label.text()
    assert tuple(window.channel_box.itemText(i) for i in range(3)) == (
        "Channel 1",
        "Channel 2",
        "Channel 3",
    )
    assert "Channel orientation: channels on axis 0 [CONFIRMED]" in window.profile_view.toPlainText()
    assert window.figure.axes[-1].get_xlabel() == "Sample index"
    assert not (tmp_path / ".recording_neuroscope").exists()
    assert window.store is not None
    assert window._quick_session_root == window.store.root
    assert "Quick session" in window.project_path_label.text()
    assert window.save_session_button.isEnabled()


def test_multichannel_selection_updates_stacked_plot_without_changing_time(
    window, monkeypatch, tmp_path
):
    values = np.arange(30, dtype=np.float64).reshape(3, 10)
    path = tmp_path / "channels.npy"
    np.save(path, values)
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)
    assert len(window.figure.axes) == 3
    window.navigation_state.zoom(2, 7)
    window._redraw_navigation_view()

    window.display_channel_list.item(1).setCheckState(main_window_module.Qt.Unchecked)

    assert window.navigation_state.selected_channels == (0, 2)
    assert window.channel_box.currentData() == 0
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (2, 7)
    assert len(window.figure.axes) == 2
    assert [axis.get_title(loc="left") for axis in window.figure.axes] == [
        "Ch 0",
        "Ch 2",
    ]
    np.testing.assert_array_equal(
        window.figure.axes[0].lines[0].get_ydata(), values[0, 2:7]
    )
    np.testing.assert_array_equal(
        window.figure.axes[1].lines[0].get_ydata(), values[2, 2:7]
    )


def test_display_channels_remain_independent_from_analysis_target_and_tab_switching(
    window, monkeypatch, tmp_path
):
    path = tmp_path / "selection.npy"
    np.save(path, np.arange(3 * 20).reshape(3, 20))
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)
    window.channel_box.setCurrentIndex(window.channel_box.findData(2))
    window.display_channel_list.item(1).setCheckState(Qt.Unchecked)
    assert window.navigation_state.selected_channels == (0, 2)
    assert window.channel_box.currentData() == 2
    window.waveform_channel_box.setCurrentIndex(window.waveform_channel_box.findData(1))
    window.workspace_tabs.setCurrentIndex(1)
    assert window.sidebar_tabs.currentIndex() == 1
    assert window.waveform_channel_box.currentData() == 1
    assert window.channel_box.currentData() == 2


def test_clear_channels_shows_empty_state_and_reset_restores_full_recording(
    window, monkeypatch, tmp_path
):
    path = tmp_path / "channels.npy"
    np.save(path, np.arange(30).reshape(3, 10))
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)
    window.navigation_state.zoom(3, 8)
    window._redraw_navigation_view()
    window.clear_channels_button.click()

    assert window.navigation_state.selected_channels == ()
    assert "No channels or independent plots selected" in window.figure.axes[0].texts[0].get_text()

    window.select_all_channels_button.click()
    window.figure.axes[0].set_xlim(5, 8)
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (5, 8)
    window.navigation_toolbar.home()

    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (0, 10)
    assert window.figure.axes[0].get_xlim() == (0.0, 10.0)


def test_sample_index_navigation_and_confirmed_seconds_axis(
    window, monkeypatch, tmp_path
):
    path = tmp_path / "unknown_rate.npy"
    np.save(path, np.arange(8))
    _open(window, monkeypatch, path)
    assert window.figure.axes[0].get_xlabel() == "Sample index"
    window.figure.axes[0].set_xlim(2, 5)
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (2, 5)

    prepared = window.active_dataset
    metadata = prepared.profile.metadata.model_copy(
        update={"sampling_rate_hz": 4.0}
    )
    profile = prepared.profile.model_copy(
        update={
            "metadata": metadata,
            "confirmed_fields": ["sampling_rate_hz"],
            "unknown_fields": ["units", "signal_kind"],
        }
    )
    from neuroscope.dataset_loading import PreparedDataset
    from neuroscope.exploration import DatasetExploration

    confirmed = PreparedDataset(
        prepared.path,
        prepared.array,
        profile,
        DatasetExploration(prepared.array, profile),
    )
    window._commit_dataset(confirmed)
    axis = window.figure.axes[0]
    assert axis.get_xlabel() == "Time relative to sample 0 (s)"
    axis.set_xlim(0.5, 1.25)
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (2, 5)


def test_new_dataset_resets_navigation_state_and_failed_load_preserves_it(
    window, monkeypatch, tmp_path
):
    first_path = tmp_path / "first.npy"
    second_path = tmp_path / "second.npy"
    np.save(first_path, np.arange(30).reshape(3, 10))
    np.save(second_path, np.arange(12).reshape(2, 6))
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, first_path)
    window.navigation_state.zoom(2, 8)
    window.display_channel_list.item(1).setCheckState(main_window_module.Qt.Unchecked)
    before = _visible_state(window)
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("", False),
    )
    _open(window, monkeypatch, second_path)
    assert _visible_state(window) == before

    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(
        window, monkeypatch, second_path,
        project_response=main_window_module.QMessageBox.Yes,
    )
    assert window.navigation_state.selected_channels == (0, 1)
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (0, 6)
    assert window._render_cache_key[0] == id(window.active_dataset)
    np.testing.assert_array_equal(
        window.figure.axes[0].lines[0].get_ydata(), np.arange(6)
    )


def test_cursor_readout_uses_original_sample_and_synchronizes_channels(
    window, monkeypatch, tmp_path
):
    values = np.vstack((np.arange(1000), 1000 + np.arange(1000), 2000 + np.arange(1000)))
    values[2, 567] = 99_999
    path = tmp_path / "long.npy"
    np.save(path, values)
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)
    window.display_channel_list.item(0).setCheckState(main_window_module.Qt.Unchecked)
    window.display_channel_list.item(1).setCheckState(main_window_module.Qt.Unchecked)

    selected_axis = window.figure.axes[0]
    window._on_cursor_motion(
        SimpleNamespace(inaxes=selected_axis, xdata=567.0)
    )

    message = window.statusBar().currentMessage()
    assert "Channel 2" in message
    assert "sample 567" in message
    assert "99999" in message
    assert "t=" not in message
    assert selected_axis.lines[1].get_visible()
    assert selected_axis.lines[1].get_xdata()[0] == 567

    window._on_cursor_motion(SimpleNamespace(inaxes=None, xdata=None))
    assert window.statusBar().currentMessage() == ""
    assert not selected_axis.lines[1].get_visible()


def test_cursor_uses_confirmed_seconds_but_original_value_when_reduced(
    window, monkeypatch, tmp_path
):
    values = np.zeros(5000, dtype=np.float64)
    values[4321] = 12.5
    path = tmp_path / "spike.npy"
    np.save(path, values)
    _open(window, monkeypatch, path)
    prepared = window.active_dataset
    metadata = prepared.profile.metadata.model_copy(
        update={"sampling_rate_hz": 1000.0}
    )
    profile = prepared.profile.model_copy(
        update={
            "metadata": metadata,
            "confirmed_fields": ["sampling_rate_hz"],
            "unknown_fields": ["units", "signal_kind"],
        }
    )
    from neuroscope.dataset_loading import PreparedDataset
    from neuroscope.exploration import DatasetExploration

    window._commit_dataset(
        PreparedDataset(
            prepared.path,
            prepared.array,
            profile,
            DatasetExploration(prepared.array, profile),
        )
    )
    axis = window.figure.axes[0]
    assert len(axis.lines[0].get_xdata()) < len(values)
    assert "min/max envelope (display only)" in axis.get_title(loc="left")
    window._on_cursor_motion(
        SimpleNamespace(inaxes=axis, xdata=4321 / 1000)
    )

    message = window.statusBar().currentMessage()
    assert "sample 4321" in message
    assert "value 12.5" in message
    assert "t=4.321 s" in message


def test_resize_and_zoom_adapt_render_representation_and_reuse_unchanged_cache(
    window, monkeypatch, tmp_path
):
    values = np.sin(np.arange(5000, dtype=np.float64) / 7)
    path = tmp_path / "long.npy"
    np.save(path, values)
    _open(window, monkeypatch, path)
    width = [100]
    monkeypatch.setattr(window, "_available_plot_width", lambda: width[0])
    window._redraw_navigation_view()
    first_cache = window._render_cache[0]
    initial_key = window._render_cache_key
    assert len(window.figure.axes[0].lines[0].get_xdata()) <= 200

    window._redraw_navigation_view()
    assert window._render_cache[0] is first_cache
    assert window._render_cache_key == initial_key

    width[0] = 20
    window._on_canvas_resize(None)
    assert window._render_cache_key != initial_key
    assert len(window.figure.axes[0].lines[0].get_xdata()) <= 40

    window.figure.axes[0].set_xlim(100, 130)
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (100, 130)
    assert len(window.figure.axes[0].lines[0].get_xdata()) == 30


def test_sixteen_channel_view_is_scrollable_with_compact_identifiers(
    window, monkeypatch, tmp_path
):
    values = np.arange(16 * 300, dtype=np.float64).reshape(16, 300)
    path = tmp_path / "sixteen-channels.npy"
    np.save(path, values)
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)

    assert len(window.figure.axes) == 16
    assert window.canvas.minimumHeight() >= 16 * 135
    assert window.figure.axes[0].get_title(loc="left") == "Ch 0"
    assert all("Time" not in axis.get_xlabel() for axis in window.figure.axes[:-1])
    assert "Sample index" == window.figure.axes[-1].get_xlabel()


def test_channel_zoom_is_independent_until_explicit_synchronization(
    window, monkeypatch, tmp_path
):
    path = tmp_path / "independent.npy"
    np.save(path, np.arange(2 * 20, dtype=np.float64).reshape(2, 20))
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)

    assert not window.sync_x_axes_check.isChecked()
    window.figure.axes[0].set_xlim(2, 7)
    assert window.figure.axes[0].get_xlim() == (2.0, 7.0)
    assert window.figure.axes[1].get_xlim() == (0.0, 20.0)
    assert (window.navigation_state.visible_window.start,
            window.navigation_state.visible_window.stop) == (2, 7)

    window.sync_x_axes_check.setChecked(True)
    assert window.figure.axes[1].get_xlim() == (2.0, 7.0)
    window.figure.axes[1].set_xlim(4, 9)
    assert window.figure.axes[0].get_xlim() == (4.0, 9.0)
    assert window.figure.axes[1].get_xlim() == (4.0, 9.0)


def _plot_wheel_event(axis, x, y, *, angle_delta=120, pixel_delta=0, modifiers=Qt.NoModifier):
    accepted = []
    native = SimpleNamespace(
        angleDelta=lambda: SimpleNamespace(y=lambda: angle_delta),
        pixelDelta=lambda: SimpleNamespace(y=lambda: pixel_delta),
        modifiers=lambda: modifiers,
        accept=lambda: accepted.append(True),
    )
    event = SimpleNamespace(
        inaxes=axis,
        xdata=x,
        ydata=y,
        step=angle_delta / 120 if angle_delta else pixel_delta,
        key=None,
        guiEvent=native,
    )
    return event, accepted


def _open_long_vector(window, monkeypatch, tmp_path):
    path = tmp_path / "wheel-navigation.npy"
    np.save(path, np.linspace(-1, 1, 1000))
    _open(window, monkeypatch, path)
    axis = window.figure.axes[0]
    axis.set_xlim(100, 900)
    return axis


def test_mouse_wheel_zoom_is_progressive_cursor_centered_and_reversible(
    window, monkeypatch, tmp_path
):
    axis = _open_long_vector(window, monkeypatch, tmp_path)
    callbacks = window.canvas.callbacks.callbacks.get("scroll_event", {})
    receivers = [callback() for callback in callbacks.values()]
    assert sum(
        getattr(receiver, "__self__", None) is window
        and getattr(receiver, "__name__", "") == "_on_plot_scroll"
        for receiver in receivers
    ) == 1
    event, accepted = _plot_wheel_event(axis, 300, 0, angle_delta=120)
    window._on_plot_scroll(event)
    assert axis.get_xlim() == pytest.approx((133, 800), abs=1)
    assert accepted == [True]

    first_width = axis.get_xlim()[1] - axis.get_xlim()[0]
    for _ in range(2):
        event, _accepted = _plot_wheel_event(axis, 300, 0, angle_delta=120)
        window._on_plot_scroll(event)
    zoomed_width = axis.get_xlim()[1] - axis.get_xlim()[0]
    assert zoomed_width < first_width * 0.72

    event, _accepted = _plot_wheel_event(axis, 300, 0, angle_delta=-120)
    window._on_plot_scroll(event)
    assert axis.get_xlim()[1] - axis.get_xlim()[0] > zoomed_width


def test_high_resolution_wheel_events_are_normalized_and_ctrl_zoom_is_vertical(
    window, monkeypatch, tmp_path
):
    axis = _open_long_vector(window, monkeypatch, tmp_path)
    original_x = axis.get_xlim()
    original_y = axis.get_ylim()
    event, _accepted = _plot_wheel_event(axis, 300, 0, angle_delta=15)
    window._on_plot_scroll(event)
    high_resolution_width = axis.get_xlim()[1] - axis.get_xlim()[0]
    assert 760 < high_resolution_width < 800

    axis.set_xlim(*original_x)
    axis.set_ylim(-100, 900)
    original_y = axis.get_ylim()
    event, _accepted = _plot_wheel_event(
        axis, 300, 300, angle_delta=120, modifiers=Qt.ControlModifier
    )
    window._on_plot_scroll(event)
    assert axis.get_xlim() == original_x
    assert axis.get_ylim()[1] - axis.get_ylim()[0] < original_y[1] - original_y[0]

    axis.set_xlim(*original_x)
    event, _accepted = _plot_wheel_event(axis, 300, 0, angle_delta=0, pixel_delta=4)
    window._on_plot_scroll(event)
    pixel_width = axis.get_xlim()[1] - axis.get_xlim()[0]
    assert 760 < pixel_width < 800


def test_shift_wheel_and_middle_drag_pan_and_home_reset(window, monkeypatch, tmp_path):
    axis = _open_long_vector(window, monkeypatch, tmp_path)
    axis.set_xlim(200, 400)
    event, _accepted = _plot_wheel_event(
        axis, 300, 0, angle_delta=120, modifiers=Qt.ShiftModifier
    )
    window._on_plot_scroll(event)
    assert axis.get_xlim() == pytest.approx((170, 370))

    press_x = axis.bbox.x0 + axis.bbox.width / 2
    press = SimpleNamespace(
        inaxes=axis, xdata=270, ydata=0, x=press_x, button=2
    )
    window._on_plot_button_press(press)
    move = SimpleNamespace(x=press_x + axis.bbox.width / 2)
    window._on_plot_pan_motion(move)
    assert axis.get_xlim() == pytest.approx((70, 270), abs=1)
    window._on_plot_button_release(SimpleNamespace(button=2))
    assert window._plot_pan_drag is None

    window.navigation_toolbar.home()
    axis = window.figure.axes[0]
    assert axis.get_xlim() == pytest.approx((0, 1000))


def test_plot_gestures_keep_interval_selection_and_escape_cancellation(
    window, monkeypatch, tmp_path
):
    axis = _open_long_vector(window, monkeypatch, tmp_path)
    window.interval_select_button.setChecked(True)
    window._on_plot_button_press(
        SimpleNamespace(inaxes=axis, xdata=120.0, ydata=0.0, x=100.0, button=1)
    )
    assert window._interval_drag_start == 120
    window._on_plot_button_release(
        SimpleNamespace(inaxes=axis, xdata=180.0, ydata=0.0, button=1)
    )
    assert window.scientific_selection.analysis_interval.start == 120
    assert window.scientific_selection.analysis_interval.stop == 181
    assert not window.interval_select_button.isChecked()

    window.navigation_toolbar.zoom()
    window._on_plot_button_press(
        SimpleNamespace(inaxes=axis, xdata=150.0, ydata=0.0, x=100.0, button=2)
    )
    assert window._plot_pan_drag is None
    window.interval_select_button.setChecked(True)
    window._interval_drag_start = 150
    window._exit_focus_mode()
    assert window._interval_drag_start is None
    assert not window.interval_select_button.isChecked()
    assert not window.navigation_toolbar.mode


def test_wheel_zoom_preserves_confirmed_physical_time_coordinates(
    window, monkeypatch, tmp_path
):
    axis = _open_long_vector(window, monkeypatch, tmp_path)
    window.set_confirmed_sampling_rate(1000)
    axis = window.figure.axes[0]
    axis.set_xlim(0.2, 0.8)
    event, _accepted = _plot_wheel_event(axis, 0.4, 0, angle_delta=120)
    window._on_plot_scroll(event)
    left, right = axis.get_xlim()
    assert right > left
    assert right - left == pytest.approx(0.5, abs=0.003)
    assert window.navigation_state.visible_window.start == pytest.approx(left * 1000, abs=1)
    assert window.navigation_state.visible_window.stop == pytest.approx(right * 1000, abs=1)
    assert axis.get_xlabel() == "Time relative to sample 0 (s)"


def test_collapsible_panels_resize_and_context_controls_preserve_state(window, app):
    window.resize(960, 600)
    window.show()
    app.processEvents()
    window.main_splitter.setSizes([285, 675])
    app.processEvents()
    narrow_sizes = window.main_splitter.sizes()
    assert narrow_sizes[0] >= 255
    assert narrow_sizes[1] > 0
    window.resize(1280, 800)
    app.processEvents()
    window.main_splitter.setSizes([360, 920])
    app.processEvents()
    assert window.main_splitter.sizes()[0] > narrow_sizes[0]
    expanded_workspace = window.workspace_tabs.size()
    assert expanded_workspace.width() > 600
    assert expanded_workspace.height() > 400
    assert not window.operation_review_group.isChecked()
    assert window.operation_review_group.isHidden()
    assert window.profile_view.isHidden()
    assert window.display_channel_list.maximumHeight() <= 100
    assert window.display_channel_list.viewMode() == main_window_module.QListView.IconMode

    window.chat_history.setPlainText("conversation retained")
    window.assistant_toggle_button.click()
    app.processEvents()
    assert window.assistant_dialog.isVisible()
    assert not window._assistant_panel_collapsed
    assert window.assistant_dialog.windowModality() == Qt.NonModal
    window.workspace_tabs.setCurrentIndex(1)
    assert window.workspace_tabs.currentIndex() == 1
    window.assistant_dialog.resize(640, 720)
    assert window.assistant_dialog.size().width() == 640
    window.assistant_dialog.close()
    app.processEvents()
    assert not window.assistant_dialog.isVisible()
    assert window._assistant_panel_collapsed
    window.assistant_floating_button.click()
    app.processEvents()
    assert window.assistant_dialog.isVisible()
    assert window.chat_history.toPlainText() == "conversation retained"

    window.sidebar_toggle_button.click()
    assert window._sidebar_collapsed
    window.sidebar_toggle_button.click()
    assert not window._sidebar_collapsed
    for index in range(window.workspace_tabs.count()):
        window.workspace_tabs.setCurrentIndex(index)
        assert window.sidebar_tabs.currentIndex() == index


def test_dataset_properties_are_on_demand_and_keep_complete_metadata(
    window, monkeypatch, tmp_path
):
    path = tmp_path / "properties.npy"
    np.save(path, np.arange(20).reshape(2, 10))
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    _open(window, monkeypatch, path)
    assert window.profile_view.isHidden()
    assert "properties" in window.dataset_summary_label.text()
    assert "unknown" in window.dataset_summary_label.text()
    dialogs = []
    monkeypatch.setattr(
        window,
        "_show_details_dialog",
        lambda title, details: dialogs.append((title, details)),
    )
    window._inspect_dataset_properties()
    assert dialogs and dialogs[0][0] == "Dataset properties"
    assert "Original shape: (2, 10)" in dialogs[0][1]
    assert "Channels: 2" in dialogs[0][1]
    window.operation_review.setPlainText("saved operation and warning details")
    window._inspect_operation_details()
    assert dialogs[-1] == (
        "Analysis details and provenance",
        "saved operation and warning details",
    )


def test_signal_canvas_tracks_available_width_after_resize(
    window, monkeypatch, tmp_path, app
):
    path = tmp_path / "wide-view.npy"
    np.save(path, np.arange(2 * 100, dtype=np.float64).reshape(2, 100))
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: ("Axis 0 (rows are channels)", True),
    )
    window.resize(1380, 820)
    window.show()
    _open(window, monkeypatch, path)
    app.processEvents()
    assert window.canvas.width() > 700
    assert window.figure.get_figwidth() * window.figure.dpi == pytest.approx(
        window.canvas.width(), abs=2
    )
    assert window.main_splitter.sizes()[1] > window.main_splitter.sizes()[0] * 2


def test_quick_session_can_be_saved_as_reopenable_project(
    window, monkeypatch, tmp_path
):
    path = tmp_path / "quick.npy"
    np.save(path, np.arange(20, dtype=np.float64))
    _open(window, monkeypatch, path)
    quick_root = window._quick_session_root
    assert quick_root is not None
    window._quick_session_dirty = True
    monkeypatch.setattr(
        main_window_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: str(tmp_path),
    )
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getText",
        lambda *args, **kwargs: ("saved-session", True),
    )

    assert window.save_quick_session_as_project()
    project_path = tmp_path / "saved-session"
    assert window.store is not None
    assert window.store.root == project_path
    assert window._quick_session_root is None
    assert window.active_dataset is not None
    assert main_window_module.ProjectStore.open_existing(project_path).manifest is not None
    assert not quick_root.exists()


def test_cancelled_orientation_preserves_all_visible_state(
    window, monkeypatch, tmp_path
):
    first_path = tmp_path / "first.npy"
    second_path = tmp_path / "second.npy"
    np.save(first_path, np.arange(5))
    np.save(second_path, np.zeros((2, 5)))
    _open(window, monkeypatch, first_path)
    before = _visible_state(window)

    def cancel_orientation(*args, **kwargs):
        assert _visible_state(window) == before
        return "", False

    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getItem",
        cancel_orientation,
    )

    _open(window, monkeypatch, second_path)

    after = _visible_state(window)
    assert after == before


def test_cancelled_mat_variable_selection_preserves_all_visible_state(
    window, monkeypatch, tmp_path
):
    first_path = tmp_path / "first.npy"
    mat_path = tmp_path / "multiple.mat"
    np.save(first_path, np.arange(5))
    savemat(mat_path, {"left": np.arange(2), "right": np.arange(3)})
    _open(window, monkeypatch, first_path)
    before = _visible_state(window)

    def cancel_wizard(*args, **kwargs):
        assert _visible_state(window) == before
        return main_window_module.QDialog.Rejected

    monkeypatch.setattr(
        main_window_module.DatasetSetupWizard,
        "exec",
        cancel_wizard,
    )

    _open(window, monkeypatch, mat_path)

    assert _visible_state(window) == before


def test_loading_error_preserves_all_visible_state(window, monkeypatch, tmp_path):
    first_path = tmp_path / "first.npy"
    missing_path = tmp_path / "missing.npy"
    np.save(first_path, np.arange(5))
    _open(window, monkeypatch, first_path)
    before = _visible_state(window)
    errors = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "critical",
        lambda *args: errors.append(args[-1]),
    )

    _open(window, monkeypatch, missing_path)

    assert errors
    assert _visible_state(window) == before


@pytest.mark.parametrize("bad_data", [np.array([], dtype=float), np.array([1.0, np.nan])])
def test_invalid_dataset_preserves_all_visible_state(
    window, monkeypatch, tmp_path, bad_data
):
    first_path = tmp_path / "first.npy"
    invalid_path = tmp_path / "invalid.npy"
    np.save(first_path, np.arange(5))
    np.save(invalid_path, bad_data)
    _open(window, monkeypatch, first_path)
    before = _visible_state(window)
    monkeypatch.setattr(main_window_module.QMessageBox, "critical", lambda *args: None)

    _open(window, monkeypatch, invalid_path)

    assert _visible_state(window) == before

