import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication

from neuroscope.analysis.contracts import (
    MetadataSnapshot,
    OperationContext,
    SampleInterval,
)
from neuroscope.analysis.filtering import (
    OPERATION_ID,
    SignalFilterInput,
    SignalFilterParameters,
)
from neuroscope.data_access import DatasetStore
from neuroscope.dataset_loading import PreparedDataset
from neuroscope.domain import DatasetMetadata, DatasetProfile
from neuroscope.exploration import DatasetExploration, MetadataStatus, SampleWindow
from neuroscope.mat_setup import (
    discover_mat_variables,
)
from neuroscope.memory.project_store import ProjectStore
from neuroscope.signal_sources import SignalSourceRegistry, SignalSubplot
from neuroscope.ui.analysis_library import LibraryStatus
from neuroscope.ui.dataset_setup import DatasetSetupWizard
from neuroscope.ui.filter_dialog import FilterConfigurationDialog
from neuroscope.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _prepared(tmp_path: Path, *, rate=1000.0, channel_count=2, samples=2000):
    array = np.vstack(
        [np.sin(np.arange(samples) * (channel + 1) / 20) for channel in range(channel_count)]
    )
    metadata = DatasetMetadata(
        sampling_rate_hz=rate,
        units="mV",
        signal_kind="raw_voltage",
        channel_axis=0,
        time_axis=1,
    )
    confirmed = ["channel_axis", "time_axis", "signal_kind", "units"]
    unknown = ["filtering_description"]
    if rate is None:
        unknown.append("sampling_rate_hz")
    else:
        confirmed.append("sampling_rate_hz")
    profile = DatasetProfile(
        dataset_id=f"ui-source-{channel_count}-{samples}-{rate}",
        name="Configured neural source",
        source_path=str(tmp_path / "source.npy"),
        file_format="npy",
        shape=list(array.shape),
        dtype=str(array.dtype),
        metadata=metadata,
        confirmed_fields=confirmed,
        unknown_fields=unknown,
    )
    return PreparedDataset(
        tmp_path / "source.npy", array, profile, DatasetExploration(array, profile)
    )


def test_filter_dialog_requires_explicit_parameters_and_shows_optional_response(app, tmp_path):
    registry = SignalSourceRegistry(DatasetStore())
    source = registry.register(_prepared(tmp_path))
    dialog = FilterConfigurationDialog(
        source,
        default_channels=(1,),
        default_interval=SampleWindow(100, 1000),
    )
    assert not dialog.run_button.isEnabled()
    assert dialog.selected_channels() == (1,)
    assert dialog.selected_interval() == SampleWindow(100, 1000)

    dialog.filter_type_box.setCurrentIndex(dialog.filter_type_box.findData("lowpass"))
    dialog.cutoff_edit.setText("20")
    dialog.order_edit.setText("4")
    dialog.mode_box.setCurrentIndex(dialog.mode_box.findData("zero_phase"))
    assert dialog.run_button.isEnabled()
    parameters = dialog.parameters()
    assert parameters == SignalFilterParameters(
        filter_type="lowpass", mode="zero_phase", cutoff_hz=20.0, order=4
    )
    dialog.preview_check.setChecked(True)
    dialog.show()
    app.processEvents()
    assert dialog.response_canvas.isVisible()
    assert dialog.response_figure.axes[0].get_xlabel() == "Frequency (Hz)"
    dialog.close()


def test_filter_dialog_disables_run_when_rate_is_unknown(app, tmp_path):
    registry = SignalSourceRegistry(DatasetStore())
    source = registry.register(_prepared(tmp_path, rate=None))
    dialog = FilterConfigurationDialog(source)
    assert not dialog.run_button.isEnabled()
    assert "confirmed, finite sampling rate" in dialog.metadata_status.text()
    dialog.sampling_rate_edit.setText("1000")
    dialog.confirm_sampling_rate_button.click()
    assert dialog.sampling_rate_hz == 1000
    assert not dialog.run_button.isEnabled()
    dialog.filter_type_box.setCurrentIndex(dialog.filter_type_box.findData("lowpass"))
    dialog.cutoff_edit.setText("20")
    dialog.order_edit.setText("2")
    dialog.mode_box.setCurrentIndex(dialog.mode_box.findData("causal"))
    assert dialog.run_button.isEnabled()
    dialog.close()


def test_filter_dialog_inline_metadata_confirmation_updates_source_and_enables_run(
    app, tmp_path
):
    window = MainWindow()
    window._activate_project_store(ProjectStore(tmp_path / "project"))
    prepared = _prepared(tmp_path)
    profile = prepared.profile.model_copy(
        update={
            "confirmed_fields": ["channel_axis", "time_axis", "units"],
            "inferred_fields": ["signal_kind", "sampling_rate_hz"],
            "metadata_provenance": {
                "signal_kind": "suggested from variable name",
                "sampling_rate_hz": "imported from MATLAB variable metadata",
            },
        }
    )
    prepared.exploration.update_profile(profile)
    source = window.signal_sources.register(prepared)
    dialog = FilterConfigurationDialog(
        source,
        default_channels=(1,),
        metadata_update=lambda field, value: window._update_filter_source_metadata(
            source, field, value
        ),
    )
    assert not dialog.run_button.isEnabled()
    assert "suggested from variable name" in dialog.signal_kind_status.text()
    assert "imported from MATLAB variable metadata" in dialog.sampling_rate_status.text()

    dialog.confirm_signal_kind_button.click()
    assert not dialog.run_button.isEnabled()
    dialog.confirm_sampling_rate_button.click()
    assert not dialog.run_button.isEnabled()
    dialog.filter_type_box.setCurrentIndex(dialog.filter_type_box.findData("lowpass"))
    dialog.cutoff_edit.setText("20")
    dialog.order_edit.setText("2")
    dialog.mode_box.setCurrentIndex(dialog.mode_box.findData("causal"))
    assert dialog.run_button.isEnabled()
    saved = window.store.load_profile()
    assert saved is not None
    assert {"signal_kind", "sampling_rate_hz"}.issubset(saved.confirmed_fields)
    assert saved.metadata_provenance["signal_kind"].startswith("researcher-entered")
    assert saved.metadata_provenance["sampling_rate_hz"].startswith("researcher-entered")
    dialog.close()
    window.close()


def test_filter_dialog_interval_modes_channel_actions_and_seconds_mapping(app, tmp_path):
    registry = SignalSourceRegistry(DatasetStore())
    source = registry.register(
        _prepared(tmp_path, samples=2000), sample_origin=900
    )
    dialog = FilterConfigurationDialog(
        source,
        default_channels=(1,),
        default_interval=SampleWindow(100, 300),
    )
    assert dialog.selected_interval() == SampleWindow(100, 300)
    dialog.interval_mode_box.setCurrentIndex(dialog.interval_mode_box.findData("entire"))
    assert dialog.selected_interval() == SampleWindow(0, 2000)
    dialog.interval_mode_box.setCurrentIndex(dialog.interval_mode_box.findData("custom"))
    dialog.start_edit.setText("10")
    dialog.stop_edit.setText("110")
    assert dialog.selected_interval() == SampleWindow(10, 110)
    seconds_index = dialog.interval_units_box.findData("seconds")
    dialog.interval_units_box.setCurrentIndex(seconds_index)
    assert dialog.start_edit.text() == "0.01"
    assert dialog.stop_edit.text() == "0.11"
    dialog.start_edit.setText("0.111")
    dialog.stop_edit.setText("0.251")
    assert dialog.selected_interval() == SampleWindow(111, 251)
    assert source.sample_origin == 900

    dialog.channel_selection.select_all_button.click()
    assert dialog.selected_channels() == (0, 1)
    dialog.channel_selection.clear_button.click()
    assert dialog.selected_channels() == ()
    dialog.close()


def test_derived_source_retains_interval_origin_and_channel_mapping_in_plots(app, tmp_path):
    window = MainWindow()
    project = ProjectStore(tmp_path / "project")
    window._activate_project_store(project)
    source = window.signal_sources.register(
        _prepared(tmp_path), sample_origin=1200, source_channel_indices=(4, 7)
    )
    subplot = SignalSubplot.for_source(source, channel_index=1)
    axis = Figure().add_subplot(111)
    window._draw_signal_subplot(axis, subplot, source, pixel_width=500)
    line = axis.lines[0]
    assert line.get_xdata()[0] == 1.2
    assert axis.get_xlim() == (1.2, 3.2)
    assert "source Ch 7" in axis.get_title(loc="left")
    assert source.source_channel(1) == 7
    window.close()


def test_filter_execution_registers_independent_derived_source_with_original_timebase(app, tmp_path):
    window = MainWindow()
    window._activate_project_store(ProjectStore(tmp_path / "project"))
    original = _prepared(tmp_path, channel_count=2, samples=2000)
    source = window.signal_sources.register(original)
    reference = source.registration.reference(
        (1,), SampleInterval(start=200, stop=1200)
    )
    summary = source.prepared.exploration.summary.metadata
    context = OperationContext(
        dataset_reference=reference.dataset,
        selected_channels=(1,),
        sample_interval=reference.sample_interval,
        metadata=tuple(
            MetadataSnapshot(name=name, value=summary[name].value, status=summary[name].status)
            for name in ("signal_kind", "sampling_rate_hz", "units", "filtering_description")
        ),
    )
    prepared = window.operation_runner.prepare(
        OPERATION_ID,
        "1.0.0",
        SignalFilterInput(signal=reference),
        SignalFilterParameters(
            filter_type="lowpass", mode="causal", cutoff_hz=50, order=2
        ),
        context=context,
    )
    record = window.operation_runner.execute(
        window.operation_runner.approve(prepared, approved_by="researcher_manual_action")
    )
    derived = window._register_filtered_signal(record)
    assert derived.source_channel_indices == (1,)
    assert derived.sample_origin == 200
    assert derived.sample_count == 1000
    assert derived.prepared.profile.metadata.filtering_description
    assert derived.prepared.exploration.summary.metadata["sampling_rate_hz"].status is MetadataStatus.CONFIRMED
    assert len(window.signal_subplots) == 1

    axis = Figure().add_subplot(111)
    subplot = window.signal_subplots[0]
    window._draw_signal_subplot(axis, subplot, derived, pixel_width=500)
    assert axis.get_xlim() == (0.2, 1.2)
    assert axis.get_xlabel() == "Time from source sample 0 (s)"
    assert "source Ch 1" in axis.get_title(loc="left")
    output_ref = derived.registration.reference((0,), SampleInterval(start=0, stop=1000))
    resolved = window.dataset_store.resolve(output_ref)
    with window.store.filter_artifacts.open(record.output.artifact_reference) as artifact:
        np.testing.assert_array_equal(resolved.channels[0].samples, artifact.signal[0])
    window.close()


def test_filtering_is_registered_in_analysis_library_and_not_listed_as_future(app, tmp_path):
    window = MainWindow()
    entries = window._analysis_library_workflows()
    from neuroscope.ui.analysis_library import analysis_library_entries

    catalog = analysis_library_entries(
        window.operation_registry, window.signal_capability_registry, entries
    )
    matching = [item for item in catalog if item.entry_id in {OPERATION_ID, "signal.filtering"}]
    assert len(matching) == 1
    assert matching[0].entry_id == OPERATION_ID
    assert matching[0].status.value == "Available"
    window.close()


def test_production_library_opens_and_runs_filter_on_official_demo(app, tmp_path, monkeypatch):
    """Exercise wizard confirmation, MainWindow startup, library, and filter execution."""
    repository = Path(__file__).resolve().parents[1]
    demo_path = repository / "examples" / "synthetic_neural_recording" / "demo_recording.mat"
    import neuroscope.ui.main_window as main

    original_format = QSettings.defaultFormat()
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    window = MainWindow()
    window._activate_project_store(ProjectStore(tmp_path / "project"))
    monkeypatch.setattr(
        main.QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(demo_path), ""),
    )

    def configure_through_wizard(wizard):
        row = next(
            index for index, variable in enumerate(wizard.variables)
            if variable.name == "channel_neural_data"
        )
        for index, item in enumerate(wizard.import_items):
            item.setCheckState(Qt.Checked if index == row else Qt.Unchecked)
        wizard.table.cellWidget(row, 6).setCurrentIndex(1)
        kind = wizard.table.cellWidget(row, 4)
        kind.setCurrentIndex(kind.findData("lfp"))
        kind.setCurrentIndex(kind.findData("raw_voltage"))
        wizard.table.cellWidget(row, 5).setText("30000")
        wizard.open_box.setCurrentIndex(wizard.open_box.findData("channel_neural_data"))
        wizard.accept()
        return wizard.result()

    monkeypatch.setattr(DatasetSetupWizard, "exec", configure_through_wizard)
    window.load_dataset()
    neural = next(
        item for item in discover_mat_variables(demo_path)
        if item.name == "channel_neural_data"
    )
    assert window.active_dataset is not None
    source_metadata = window.active_dataset.exploration.summary.metadata
    assert source_metadata["signal_kind"].status is MetadataStatus.CONFIRMED
    assert source_metadata["sampling_rate_hz"].status is MetadataStatus.CONFIRMED
    assert source_metadata["sampling_rate_hz"].value == 30_000
    saved_profile = next(
        profile for profile in window.store.load_profiles()
        if profile.dataset_path == "channel_neural_data"
    )
    assert {"signal_kind", "sampling_rate_hz"}.issubset(saved_profile.confirmed_fields)
    original_preview = window.active_dataset.exploration.window(
        SampleWindow(100, 120), channel_index=0
    ).copy()

    assert window.operation_registry.get(OPERATION_ID).operation_id == OPERATION_ID
    window.analysis_library_button.click()
    library = window.analysis_library_dialog
    assert library is not None and library.isVisible()
    category = next(
        library.tree.topLevelItem(index)
        for index in range(library.tree.topLevelItemCount())
        if library.tree.topLevelItem(index).text(0) == "Signal processing"
    )
    filtering_item = next(
        category.child(index)
        for index in range(category.childCount())
        if category.child(index).data(0, Qt.UserRole) == OPERATION_ID
    )
    assert filtering_item.text(0) == "Explicit digital filter"
    assert filtering_item.text(1) == LibraryStatus.AVAILABLE.value
    library.tree.setCurrentItem(filtering_item)
    details = library.details.toPlainText()
    assert "signal_kind (confirmed required)" in details
    assert "sampling_rate_hz (confirmed required)" in details

    library.status_filter.setCurrentIndex(
        library.status_filter.findData(LibraryStatus.AVAILABLE.value)
    )
    filtering_item = next(
        library.tree.topLevelItem(category_index).child(child_index)
        for category_index in range(library.tree.topLevelItemCount())
        for child_index in range(library.tree.topLevelItem(category_index).childCount())
        if library.tree.topLevelItem(category_index).child(child_index).data(0, Qt.UserRole)
        == OPERATION_ID
    )
    library.tree.setCurrentItem(filtering_item)

    opened_dialogs = []
    original_exec = FilterConfigurationDialog.exec

    def run_actual_filter_dialog(dialog):
        opened_dialogs.append(dialog)
        assert dialog.source.prepared.profile.dataset_path == neural.name
        assert dialog.sampling_rate_hz == 30_000.0
        assert dialog.channel_list.count() == 16
        assert dialog.channel_list.item(0).data(Qt.UserRole) == 0

        def configure_and_run():
            dialog.filter_type_box.setCurrentIndex(
                dialog.filter_type_box.findData("lowpass")
            )
            dialog.cutoff_edit.setText("4000")
            dialog.order_edit.setText("2")
            dialog.mode_box.setCurrentIndex(dialog.mode_box.findData("causal"))
            assert dialog.run_button.isEnabled()
            dialog.run_button.click()

        QTimer.singleShot(0, configure_and_run)
        return original_exec(dialog)

    monkeypatch.setattr(FilterConfigurationDialog, "exec", run_actual_filter_dialog)
    library.open_button.click()
    assert len(opened_dialogs) == 1
    assert opened_dialogs[0].selected_channels() == (0,)

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        app.processEvents()
        if window._worker_thread is None and not window._execution_in_flight:
            break
        time.sleep(0.005)
    app.processEvents()
    assert window._worker_thread is None
    record = next(
        item for item in window._execution_records if item.operation_id == OPERATION_ID
    )
    assert record.status.value == "succeeded"
    derived = window.signal_sources.get(record.output.derived_dataset_id)
    assert derived.sample_origin == record.output.sample_interval.start
    assert derived.channel_count == 1
    assert any(item.source_id == derived.source_id for item in window.signal_subplots)
    np.testing.assert_array_equal(
        window.active_dataset.exploration.window(SampleWindow(100, 120), channel_index=0),
        original_preview,
    )
    record_metadata = next(
        item for item in record.context.metadata if item.name == "sampling_rate_hz"
    )
    assert record_metadata.value == 30_000
    assert record_metadata.provenance == "researcher-entered or confirmed in Dataset Setup Wizard"
    source = window.signal_sources.get(record.output.dataset_id)
    window._update_filter_source_metadata(source, "sampling_rate_hz", 31_000.0)
    assert source.profile.metadata.sampling_rate_hz == 31_000.0
    assert record_metadata.value == 30_000
    assert record_metadata.provenance == "researcher-entered or confirmed in Dataset Setup Wizard"
    assert derived.profile.metadata.sampling_rate_hz == 30_000.0
    window.close()
    QSettings.setDefaultFormat(original_format)


def test_filter_dialog_sample_interval_is_half_open(app, tmp_path):
    registry = SignalSourceRegistry(DatasetStore())
    source = registry.register(_prepared(tmp_path, samples=1000))
    dialog = FilterConfigurationDialog(
        source,
        default_channels=(0,),
        default_interval=SampleWindow(10, 900),
    )
    dialog.interval_mode_box.setCurrentIndex(
        dialog.interval_mode_box.findData("custom")
    )
    dialog.start_edit.setText("20")
    dialog.stop_edit.setText("800")
    assert dialog.selected_interval() == SampleWindow(20, 800)
    assert dialog.selected_interval().stop - dialog.selected_interval().start == 780
    dialog.close()
