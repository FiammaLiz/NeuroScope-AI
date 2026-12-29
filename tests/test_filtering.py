from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from neuroscope.analysis.contracts import (
    MetadataSnapshot,
    OperationContext,
    SampleInterval,
)
from neuroscope.analysis.filtering import (
    OPERATION_ID,
    SignalFilterInput,
    SignalFilterParameters,
    apply_filter,
    design_sos,
    register_signal_filter,
    scipy_default_sos_padlen,
)
from neuroscope.analysis.operations import (
    ApprovalRequiredError,
    OperationRunner,
    OperationValidationError,
)
from neuroscope.analysis.registry import OperationRegistry
from neuroscope.data_access import DatasetStore
from neuroscope.domain import DatasetMetadata, DatasetProfile
from neuroscope.exploration import DatasetExploration, MetadataStatus
from neuroscope.filter_artifacts import FilterArtifactStore
from neuroscope.memory.project_store import ProjectStore


def _parameters(kind: str, mode: str = "zero_phase") -> SignalFilterParameters:
    common = {"filter_type": kind, "mode": mode}
    if kind in {"highpass", "lowpass"}:
        return SignalFilterParameters(**common, cutoff_hz=20.0, order=4)
    if kind == "bandpass":
        return SignalFilterParameters(
            **common, low_cutoff_hz=10.0, high_cutoff_hz=40.0, order=4
        )
    return SignalFilterParameters(
        **common, notch_frequency_hz=50.0, quality_factor=30.0
    )


def _runner(
    tmp_path,
    samples,
    *,
    sampling_rate=1000.0,
    signal_kind="raw_voltage",
    units="mV",
    artifact_store=None,
):
    values = np.asarray(samples)
    metadata = DatasetMetadata(
        sampling_rate_hz=sampling_rate,
        units=units,
        signal_kind=signal_kind,
        channel_axis=0 if values.ndim == 2 else None,
        time_axis=1 if values.ndim == 2 else None,
    )
    confirmed = ["signal_kind"]
    unknown = ["filtering_description"]
    (confirmed if units is not None else unknown).append("units")
    if sampling_rate is not None:
        confirmed.append("sampling_rate_hz")
    else:
        unknown.append("sampling_rate_hz")
    if values.ndim == 2:
        confirmed.extend(("channel_axis", "time_axis"))
    profile = DatasetProfile(
        dataset_id="filter-test-recording",
        name="filter test recording",
        source_path=str(tmp_path / "source.npy"),
        file_format="npy",
        shape=list(values.shape),
        dtype=str(values.dtype),
        metadata=metadata,
        confirmed_fields=confirmed,
        unknown_fields=unknown,
    )
    exploration = DatasetExploration(values, profile)
    data_store = DatasetStore()
    registration = data_store.register(exploration)
    registry = OperationRegistry()
    register_signal_filter(registry)
    artifact_store = artifact_store or FilterArtifactStore(tmp_path / "filtered")
    runner = OperationRunner(
        registry, data_store=data_store, filter_artifact_store=artifact_store
    )
    interval = SampleInterval(start=0, stop=exploration.summary.sample_count)
    reference = registration.reference(tuple(range(exploration.summary.channel_count)), interval)
    summary = exploration.summary.metadata
    context = OperationContext(
        dataset_reference=reference.dataset,
        selected_channels=reference.channels,
        sample_interval=interval,
        metadata=tuple(
            MetadataSnapshot(name=name, value=summary[name].value, status=summary[name].status)
            for name in ("signal_kind", "sampling_rate_hz", "units", "filtering_description")
        ),
    )
    return runner, reference, context, artifact_store, values


def _amplitude(signal: np.ndarray, sampling_rate: float, frequency: float) -> float:
    indices = np.arange(signal.size)
    sine = np.sin(2 * np.pi * frequency * indices / sampling_rate)
    cosine = np.cos(2 * np.pi * frequency * indices / sampling_rate)
    return float(2 * np.hypot(np.dot(signal, sine), np.dot(signal, cosine)) / signal.size)


@pytest.mark.parametrize("kind", ("highpass", "lowpass", "bandpass", "notch"))
def test_filter_families_attenuate_stopband_and_preserve_expected_components(kind):
    rate = 1000.0
    indices = np.arange(10_000)
    if kind == "lowpass":
        values = np.sin(2 * np.pi * 5 * indices / rate) + np.sin(2 * np.pi * 100 * indices / rate)
        preserved, rejected = 5, 100
    elif kind == "highpass":
        values = np.sin(2 * np.pi * 5 * indices / rate) + np.sin(2 * np.pi * 100 * indices / rate)
        preserved, rejected = 100, 5
    elif kind == "bandpass":
        values = (
            np.sin(2 * np.pi * 5 * indices / rate)
            + np.sin(2 * np.pi * 20 * indices / rate)
            + np.sin(2 * np.pi * 100 * indices / rate)
        )
        preserved, rejected = 20, 100
    else:
        values = np.sin(2 * np.pi * 10 * indices / rate) + np.sin(2 * np.pi * 50 * indices / rate)
        preserved, rejected = 10, 50
    result, sos, _order = apply_filter(values, _parameters(kind), rate)
    assert sos.shape[1] == 6
    assert _amplitude(result[500:-500], rate, preserved) > 0.75
    assert _amplitude(result[500:-500], rate, rejected) < 0.15


def test_causal_and_zero_phase_modes_are_distinct_and_zero_phase_has_less_phase_error():
    rate = 1000.0
    indices = np.arange(5000)
    values = np.sin(2 * np.pi * 10 * indices / rate)
    causal, _, _ = apply_filter(values, _parameters("lowpass", "causal"), rate)
    zero_phase, _, _ = apply_filter(values, _parameters("lowpass", "zero_phase"), rate)
    assert not np.allclose(causal, zero_phase)
    assert np.mean((zero_phase[500:-500] - values[500:-500]) ** 2) < np.mean(
        (causal[500:-500] - values[500:-500]) ** 2
    )


def test_bandpass_order_and_notch_order_semantics_are_explicit():
    band = _parameters("bandpass")
    notch = _parameters("notch")
    _, _, band_order = apply_filter(np.zeros(1000), band, 1000)
    _, _, notch_order = apply_filter(np.zeros(1000), notch, 1000)
    assert band_order == 8  # Butterworth prototype order 4 gives an eighth-order band-pass system.
    assert notch_order == 2  # scipy.signal.iirnotch is second order.
    assert scipy_default_sos_padlen(design_sos(band, 1000)) > 0


def test_frequency_validation_and_zero_phase_minimum_length_are_informative():
    with pytest.raises(ValueError, match="Nyquist"):
        design_sos(_parameters("lowpass"), 40)
    with pytest.raises(ValueError, match="below the Nyquist"):
        design_sos(_parameters("notch"), 100)
    sos = design_sos(_parameters("lowpass"), 1000)
    padlen = scipy_default_sos_padlen(sos)
    with pytest.raises(ValueError, match=f"more than {padlen} samples"):
        apply_filter(np.ones(padlen), _parameters("lowpass"), 1000)


@pytest.mark.parametrize(
    "payload",
    (
        {"filter_type": "lowpass", "mode": "causal", "cutoff_hz": 20.0},
        {"filter_type": "notch", "mode": "causal", "notch_frequency_hz": 50.0},
        {"filter_type": "bandpass", "mode": "causal", "low_cutoff_hz": 50.0, "high_cutoff_hz": 10.0, "order": 2},
        {"filter_type": "highpass", "mode": "causal", "cutoff_hz": 20.0, "order": 0},
    ),
)
def test_parameter_schema_requires_explicit_consistent_filter_settings(payload):
    with pytest.raises((ValidationError, ValueError)):
        SignalFilterParameters(**payload)


def test_operation_requires_approval_and_writes_non_destructive_multichannel_artifact(tmp_path):
    rate = 1000.0
    indices = np.arange(3000)
    original = np.vstack((
        np.sin(2 * np.pi * 5 * indices / rate) + np.sin(2 * np.pi * 100 * indices / rate),
        np.sin(2 * np.pi * 8 * indices / rate) + np.sin(2 * np.pi * 100 * indices / rate),
    ))
    runner, reference, context, artifacts, source = _runner(tmp_path, original)
    interval = SampleInterval(start=100, stop=2200)
    reference = reference.model_copy(update={"channels": (1,), "sample_interval": interval})
    context = context.model_copy(update={
        "dataset_reference": reference.dataset,
        "selected_channels": (1,),
        "sample_interval": interval,
    })
    prepared = runner.prepare(
        OPERATION_ID,
        "1.0.0",
        SignalFilterInput(signal=reference),
        _parameters("lowpass"),
        context=context,
    )
    assert not list(artifacts.root.iterdir())
    with pytest.raises(ApprovalRequiredError):
        runner.execute(prepared)
    approval = runner.approve(prepared, approved_by="researcher_manual_action")
    assert not list(artifacts.root.iterdir())
    record = runner.execute(approval)
    assert record.status.value == "succeeded"
    assert record.provenance.approved_by == "researcher_manual_action"
    output = record.output
    assert output.source_channels == (1,)
    assert output.sample_interval == interval
    assert output.passes == 2
    assert output.causal_system_order == 4
    assert output.effective_order == 8
    assert output.units == "mV" and output.units_status is MetadataStatus.CONFIRMED
    np.testing.assert_array_equal(source, original)
    with artifacts.open(output.artifact_reference) as artifact:
        assert artifact.signal.shape == (1, interval.stop - interval.start)
        assert artifact.manifest["execution_id"] == record.execution_id
        assert artifact.manifest["sample_interval"] == {"start": 100, "stop": 2200}
        assert artifact.manifest["derived_dataset_id"] == output.derived_dataset_id
        assert artifact.signal.flags.writeable is False
        assert artifact.manifest["parameters"]["filter_type"] == "lowpass"


def test_operation_rejects_unconfirmed_rate_discrete_signals_and_nonfinite_input(tmp_path):
    finite = np.sin(np.arange(1000) / 10)
    runner, reference, context, _artifacts, _source = _runner(
        tmp_path / "rate", finite, sampling_rate=None
    )
    with pytest.raises(OperationValidationError, match="sampling_rate_hz"):
        runner.prepare(
            OPERATION_ID, "1.0.0", SignalFilterInput(signal=reference),
            _parameters("lowpass"), context=context,
        )

    discrete_runner, discrete_ref, discrete_context, _store, _source = _runner(
        tmp_path / "discrete", finite, sampling_rate=1000, signal_kind="spike_times"
    )
    prepared = discrete_runner.prepare(
        OPERATION_ID, "1.0.0", SignalFilterInput(signal=discrete_ref),
        _parameters("lowpass"), context=discrete_context,
    )
    failed = discrete_runner.execute(discrete_runner.approve(prepared, approved_by="researcher"))
    assert failed.status.value == "failed"
    assert "discrete" in failed.error.message

    nonfinite = finite.copy()
    nonfinite[20] = np.nan
    bad_runner, bad_ref, bad_context, bad_store, _source = _runner(
        tmp_path / "nonfinite", nonfinite
    )
    bad_prepared = bad_runner.prepare(
        OPERATION_ID, "1.0.0", SignalFilterInput(signal=bad_ref),
        _parameters("lowpass"), context=bad_context,
    )
    bad_record = bad_runner.execute(
        bad_runner.approve(bad_prepared, approved_by="researcher")
    )
    assert bad_record.status.value == "failed"
    assert "NaN or infinite" in bad_record.error.message
    assert not list(bad_store.root.iterdir())


def test_multichannel_filtering_writes_each_selected_channel_without_changing_source(tmp_path):
    rate = 1000.0
    indices = np.arange(3000)
    original = np.vstack(
        (
            np.sin(2 * np.pi * 8 * indices / rate),
            np.sin(2 * np.pi * 12 * indices / rate) + np.sin(2 * np.pi * 120 * indices / rate),
            np.sin(2 * np.pi * 20 * indices / rate),
        )
    )
    runner, full_reference, context, artifacts, source = _runner(tmp_path, original)
    interval = SampleInterval(start=250, stop=2250)
    reference = full_reference.model_copy(
        update={"channels": (0, 2), "sample_interval": interval}
    )
    selected_context = context.model_copy(
        update={"selected_channels": (0, 2), "sample_interval": interval}
    )
    parameters = _parameters("lowpass", "causal")
    prepared = runner.prepare(
        OPERATION_ID,
        "1.0.0",
        SignalFilterInput(signal=reference),
        parameters,
        context=selected_context,
    )
    record = runner.execute(runner.approve(prepared, approved_by="researcher"))
    assert record.status.value == "succeeded"
    assert record.output.source_channels == (0, 2)
    with artifacts.open(record.output.artifact_reference) as artifact:
        assert artifact.signal.shape == (2, interval.stop - interval.start)
        for position, channel in enumerate((0, 2)):
            expected, _, _ = apply_filter(
                original[channel, interval.start : interval.stop], parameters, rate
            )
            np.testing.assert_allclose(artifact.signal[position], expected)
    np.testing.assert_array_equal(source, original)


def test_lazy_filtering_reads_only_each_selected_channel_and_interval(tmp_path):
    class TrackingArraySource:
        def __init__(self, array):
            self.array = array
            self.shape = array.shape
            self.dtype = array.dtype
            self.reads = []
            self.closed = False

        def read_window(self, start, stop, *, channel_axis=None, channel_index=None):
            self.reads.append((start, stop, channel_axis, channel_index))
            if channel_index is None:
                if channel_axis == 0:
                    value = self.array[:, start:stop]
                else:
                    value = self.array[start:stop, :]
            elif channel_axis == 0:
                value = self.array[channel_index, start:stop]
            else:
                value = self.array[start:stop, channel_index]
            result = np.asarray(value)
            result.setflags(write=False)
            return result

        def close(self):
            self.closed = True

    rate = 1000.0
    sample_count = 250_000
    indices = np.arange(sample_count)
    backing = np.vstack(
        [np.sin(2 * np.pi * (5 + channel) * indices / rate) for channel in range(5)]
    )
    source = TrackingArraySource(backing)
    profile = DatasetProfile(
        dataset_id="lazy-filter-source",
        name="lazy test source",
        source_path=str(tmp_path / "lazy.mat"),
        file_format="mat73",
        shape=list(source.shape),
        dtype=str(source.dtype),
        metadata=DatasetMetadata(
            sampling_rate_hz=rate,
            units="mV",
            signal_kind="raw_voltage",
            channel_axis=0,
            time_axis=1,
        ),
        confirmed_fields=[
            "sampling_rate_hz", "units", "signal_kind", "channel_axis", "time_axis"
        ],
        unknown_fields=["filtering_description"],
    )
    exploration = DatasetExploration(source, profile)
    data_store = DatasetStore()
    registration = data_store.register(exploration)
    interval = SampleInterval(start=90_000, stop=91_200)
    reference = registration.reference((3,), interval)
    summary = exploration.summary.metadata
    context = OperationContext(
        dataset_reference=reference.dataset,
        selected_channels=(3,),
        sample_interval=interval,
        metadata=tuple(
            MetadataSnapshot(name=name, value=summary[name].value, status=summary[name].status)
            for name in ("signal_kind", "sampling_rate_hz", "units", "filtering_description")
        ),
    )
    artifacts = FilterArtifactStore(tmp_path / "lazy-artifacts")
    registry = OperationRegistry()
    register_signal_filter(registry)
    runner = OperationRunner(
        registry, data_store=data_store, filter_artifact_store=artifacts
    )
    prepared = runner.prepare(
        OPERATION_ID,
        "1.0.0",
        SignalFilterInput(signal=reference),
        _parameters("lowpass", "causal"),
        context=context,
    )
    assert source.reads == []
    record = runner.execute(runner.approve(prepared, approved_by="researcher"))
    assert record.status.value == "succeeded"
    assert source.reads == [(interval.start, interval.stop, 0, 3)]
    with artifacts.open(record.output.artifact_reference) as artifact:
        assert artifact.signal.shape == (1, interval.stop - interval.start)
    np.testing.assert_array_equal(backing[3], np.sin(2 * np.pi * 8 * indices / rate))


def test_project_discovery_validates_filter_artifact_against_execution_lineage(tmp_path):
    project = ProjectStore(tmp_path / "project")
    values = np.sin(np.arange(1200) / 10)
    runner, reference, context, _store, _source = _runner(
        tmp_path, values, artifact_store=project.filter_artifacts
    )
    prepared = runner.prepare(
        OPERATION_ID,
        "1.0.0",
        SignalFilterInput(signal=reference),
        _parameters("lowpass", "causal"),
        context=context,
    )
    record = runner.execute(runner.approve(prepared, approved_by="researcher"))
    project.append_execution_record(record)
    entries = [item for item in project.discover_artifacts() if item["kind"] == "filtered-signals"]
    assert len(entries) == 1
    assert entries[0]["status"] == "available"
    assert entries[0]["manifest"]["derived_dataset_id"] == record.output.derived_dataset_id
    assert entries[0]["manifest"]["execution_id"] == record.execution_id


def test_filtering_rejects_unconfirmed_signal_kind_before_execution(tmp_path):
    values = np.sin(np.arange(1200) / 10)
    runner, reference, context, artifacts, _source = _runner(tmp_path, values)
    unknown_metadata = tuple(
        item.model_copy(update={"status": MetadataStatus.UNKNOWN, "value": None})
        if item.name == "signal_kind"
        else item
        for item in context.metadata
    )
    unknown_context = context.model_copy(update={"metadata": unknown_metadata})
    with pytest.raises(OperationValidationError, match="signal_kind"):
        runner.prepare(
            OPERATION_ID,
            "1.0.0",
            SignalFilterInput(signal=reference),
            _parameters("lowpass", "causal"),
            context=unknown_context,
        )
    assert not list(artifacts.root.iterdir())


def test_context_provenance_records_unknown_units_and_prior_filter_state(tmp_path):
    values = np.sin(np.arange(1000) / 10)
    runner, reference, context, artifacts, _source = _runner(
        tmp_path, values, units=None
    )
    prepared = runner.prepare(
        OPERATION_ID, "1.0.0", SignalFilterInput(signal=reference),
        _parameters("lowpass"), context=context,
    )
    assert any("Prior filtering history" in warning for warning in prepared.warnings)
    record = runner.execute(runner.approve(prepared, approved_by="researcher"))
    assert record.status.value == "succeeded"
    assert record.output.units is None
    assert record.output.units_status is MetadataStatus.UNKNOWN
    assert record.output.prior_filtering_status is MetadataStatus.UNKNOWN
    assert record.output_metadata[-1].name == "filtering_description"
    assert record.output_metadata[-1].status is MetadataStatus.CONFIRMED
    with artifacts.open(record.output.artifact_reference) as artifact:
        assert artifact.manifest["prior_filtering_status"] == "unknown"
        assert artifact.manifest["filtering_status"] == "confirmed"


def test_empty_channel_and_invalid_multichannel_shape_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="non-empty"):
        apply_filter(np.array([], dtype=float), _parameters("lowpass"), 1000)
    with pytest.raises(ValueError, match="one-dimensional"):
        apply_filter(np.zeros((2, 20)), _parameters("lowpass"), 1000)
    with pytest.raises(ValueError, match="finite"):
        apply_filter(np.array([1.0, np.inf]), _parameters("lowpass"), 1000)
