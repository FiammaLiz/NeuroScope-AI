import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.figure import Figure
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
from neuroscope.memory.project_store import ProjectStore
from neuroscope.signal_sources import SignalSourceRegistry, SignalSubplot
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
    assert dialog.run_button.isEnabled()
    assert dialog.selected_channels() == (1,)
    assert dialog.selected_interval() == SampleWindow(100, 1000)

    dialog.filter_type_box.setCurrentIndex(dialog.filter_type_box.findData("lowpass"))
    dialog.cutoff_edit.setText("20")
    dialog.order_edit.setText("4")
    dialog.mode_box.setCurrentIndex(dialog.mode_box.findData("zero_phase"))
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
    assert "confirmed sampling rate" in dialog.metadata_status.text()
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


def test_filter_dialog_sample_interval_is_half_open(app, tmp_path):
    registry = SignalSourceRegistry(DatasetStore())
    source = registry.register(_prepared(tmp_path, samples=1000))
    dialog = FilterConfigurationDialog(
        source,
        default_channels=(0,),
        default_interval=SampleWindow(10, 900),
    )
    dialog.start_edit.setText("20")
    dialog.stop_edit.setText("800")
    assert dialog.selected_interval() == SampleWindow(20, 800)
    assert dialog.selected_interval().stop - dialog.selected_interval().start == 780
    dialog.close()
