"""Explicit digital filtering for confirmed, continuous scientific signals."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from numbers import Real
from typing import Literal

import numpy as np
from pydantic import Field, StrictInt, field_validator, model_validator
from scipy.signal import butter, iirnotch, sosfilt, sosfiltfilt, tf2sos

from ..exploration import MetadataStatus, MetadataValue
from ..filter_artifacts import FilterArtifactStore
from .contracts import (
    DataReference,
    MetadataRequirement,
    MetadataSnapshot,
    OperationContext,
    OperationDefinition,
    OperationModel,
    OperationResult,
    OperationRuntimeAccess,
    SampleInterval,
)
from .registry import OperationRegistry

OPERATION_ID = "neuroscope.signal.filter"
OPERATION_VERSION = "1.0.0"
IMPLEMENTATION_VERSION = "scipy-sos-filter-1"
_METADATA_FIELDS = (
    "signal_kind",
    "sampling_rate_hz",
    "units",
    "filtering_description",
)
_DISCRETE_SIGNAL_KINDS = frozenset(
    {"spike_times", "event_ids", "events", "timestamps", "event_timestamps"}
)


class SignalFilterInput(OperationModel):
    """One or more selected channels in a controlled original-sample interval."""

    signal: DataReference


class SignalFilterParameters(OperationModel):
    """Filter-specific explicit settings; irrelevant frequency fields must be absent."""

    filter_type: Literal["highpass", "lowpass", "bandpass", "notch"]
    mode: Literal["causal", "zero_phase"]
    cutoff_hz: float | None = None
    low_cutoff_hz: float | None = None
    high_cutoff_hz: float | None = None
    order: StrictInt | None = Field(default=None, ge=1, le=20)
    notch_frequency_hz: float | None = None
    quality_factor: float | None = None

    @field_validator(
        "cutoff_hz", "low_cutoff_hz", "high_cutoff_hz",
        "notch_frequency_hz", "quality_factor", mode="before"
    )
    @classmethod
    def finite_positive_real(cls, value: object, info) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{info.field_name} must be a finite positive number.")
        result = float(value)
        if not np.isfinite(result) or result <= 0:
            raise ValueError(f"{info.field_name} must be finite and greater than zero.")
        return result

    @model_validator(mode="after")
    def fields_match_filter_type(self) -> SignalFilterParameters:
        expected = {
            "highpass": ("cutoff_hz", "order"),
            "lowpass": ("cutoff_hz", "order"),
            "bandpass": ("low_cutoff_hz", "high_cutoff_hz", "order"),
            "notch": ("notch_frequency_hz", "quality_factor"),
        }[self.filter_type]
        for name in (
            "cutoff_hz", "low_cutoff_hz", "high_cutoff_hz", "order",
            "notch_frequency_hz", "quality_factor"
        ):
            value = getattr(self, name)
            if name in expected and value is None:
                raise ValueError(f"{name} is required for a {self.filter_type} filter.")
            if name not in expected and value is not None:
                raise ValueError(f"{name} does not apply to a {self.filter_type} filter.")
        if self.filter_type == "bandpass" and self.low_cutoff_hz >= self.high_cutoff_hz:
            raise ValueError("band-pass low cutoff must be below its high cutoff.")
        return self


class SignalFilterOutput(OperationModel):
    """Compact artifact reference and exact source/filter coordinate metadata."""

    artifact_reference: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    derived_dataset_id: str = Field(min_length=1)
    source_channels: tuple[StrictInt, ...] = Field(min_length=1)
    sample_interval: SampleInterval
    sample_count: StrictInt = Field(gt=0)
    sampling_rate_hz: float = Field(gt=0, allow_inf_nan=False)
    sampling_rate_status: MetadataStatus
    signal_kind: str
    signal_kind_status: MetadataStatus
    units: str | None = None
    units_status: MetadataStatus
    prior_filtering_description: str | None = None
    prior_filtering_status: MetadataStatus
    metadata_provenance: dict[str, str] = Field(default_factory=dict)
    filter_type: Literal["highpass", "lowpass", "bandpass", "notch"]
    mode: Literal["causal", "zero_phase"]
    parameters: SignalFilterParameters
    causal_system_order: StrictInt = Field(ge=1)
    effective_order: StrictInt = Field(ge=1)
    passes: Literal[1, 2]
    boundary_handling: str
    implementation_version: str
    scipy_version: str
    execution_id: str = Field(min_length=1)


def design_sos(
    parameters: SignalFilterParameters, sampling_rate_hz: float
) -> np.ndarray:
    """Design a stable SOS filter after checking every frequency against Nyquist."""
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
        raise ValueError("sampling rate must be finite and greater than zero.")
    nyquist = sampling_rate_hz / 2.0
    if parameters.filter_type == "notch":
        frequency = float(parameters.notch_frequency_hz)
        if frequency >= nyquist:
            raise ValueError("notch frequency must be below the Nyquist frequency.")
        b, a = iirnotch(frequency, float(parameters.quality_factor), fs=sampling_rate_hz)
        return tf2sos(b, a)

    if parameters.filter_type == "bandpass":
        low, high = float(parameters.low_cutoff_hz), float(parameters.high_cutoff_hz)
        if low >= nyquist or high >= nyquist:
            raise ValueError("both band-pass cutoffs must be below the Nyquist frequency.")
        return butter(
            parameters.order, (low, high), btype="bandpass",
            fs=sampling_rate_hz, output="sos"
        )

    cutoff = float(parameters.cutoff_hz)
    if cutoff >= nyquist:
        raise ValueError("cutoff frequency must be below the Nyquist frequency.")
    btype = "highpass" if parameters.filter_type == "highpass" else "lowpass"
    return butter(
        parameters.order, cutoff, btype=btype, fs=sampling_rate_hz, output="sos"
    )


def scipy_default_sos_padlen(sos: np.ndarray) -> int:
    """Return the default odd-extension pad length used by scipy.signal.sosfiltfilt."""
    zeros_b2 = int((sos[:, 2] == 0).sum())
    zeros_a2 = int((sos[:, 5] == 0).sum())
    return 3 * (2 * len(sos) + 1 - min(zeros_b2, zeros_a2))


def apply_filter(
    samples: np.ndarray,
    parameters: SignalFilterParameters,
    sampling_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return filtered samples, designed SOS coefficients, and the causal system order."""
    values = np.asarray(samples)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("filter input must be a non-empty one-dimensional signal.")
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        raise TypeError("filter input must contain real numeric samples.")
    if not _array_is_finite(values):
        raise ValueError("filter input contains NaN or infinite values; no repair is applied.")
    sos = design_sos(parameters, sampling_rate_hz)
    system_order = 2 if parameters.filter_type == "notch" else int(parameters.order)
    if parameters.filter_type == "bandpass":
        system_order *= 2
    if parameters.mode == "causal":
        result = sosfilt(sos, values)
    else:
        padlen = scipy_default_sos_padlen(sos)
        if values.size <= padlen:
            raise ValueError(
                f"zero-phase filtering requires more than {padlen} samples; "
                f"the selected interval contains {values.size}."
            )
        result = sosfiltfilt(sos, values, padtype="odd", padlen=None)
    if not _array_is_finite(result):
        raise ValueError("filter output contains nonfinite values.")
    return np.asarray(result), sos, system_order


def _array_is_finite(values: np.ndarray, block_size: int = 1_048_576) -> bool:
    """Check large one-dimensional arrays without a full-size boolean mask."""
    for start in range(0, values.size, block_size):
        if not np.isfinite(values[start : start + block_size]).all():
            return False
    return True


def _metadata_snapshot(
    name: str,
    actual: dict[str, MetadataValue],
    requested: dict[str, MetadataSnapshot],
) -> MetadataValue:
    value = actual[name]
    declared = requested.get(name)
    if declared is None:
        if value.status is MetadataStatus.UNKNOWN and value.value is None:
            return value
        raise ValueError(f"execution context must snapshot metadata {name!r} and its status.")
    if declared.status is not value.status or declared.value != value.value:
        raise ValueError(f"execution context metadata {name!r} does not match the dataset.")
    return value


def _prepare_warnings(
    operation_input: SignalFilterInput,
    _parameters: SignalFilterParameters,
    context: OperationContext,
) -> tuple[str, ...]:
    reference = operation_input.signal
    if context.dataset_reference != reference.dataset:
        raise ValueError("operation context dataset identity must match the filter input.")
    if context.selected_channels != reference.channels:
        raise ValueError("operation context channels must match the filter input.")
    if context.sample_interval != reference.sample_interval:
        raise ValueError("operation context interval must match the filter input.")
    metadata = {item.name: item for item in context.metadata}
    prior = metadata.get("filtering_description")
    if prior is None or prior.status is not MetadataStatus.CONFIRMED:
        return (
            "Prior filtering history is not confirmed; this operation filters the selected signal as currently loaded.",
        )
    return ()


def _execute_filter(
    input_data: SignalFilterInput,
    parameters: SignalFilterParameters,
    context: OperationContext,
    runtime: OperationRuntimeAccess,
) -> OperationResult[SignalFilterOutput]:
    reference = input_data.signal
    resolved = runtime.data_for(reference)
    if len(resolved.channels) != len(reference.channels):
        raise ValueError("runtime access does not match the requested channel selection.")
    actual = dict(resolved.metadata)
    requested = {item.name: item for item in context.metadata}
    metadata = {
        name: _metadata_snapshot(name, actual, requested)
        for name in _METADATA_FIELDS
    }
    kind = metadata["signal_kind"]
    if kind.status is not MetadataStatus.CONFIRMED or not isinstance(kind.value, str):
        raise ValueError("filtering requires a confirmed continuous signal kind.")
    normalized_kind = kind.value.casefold().replace("-", "_").replace(" ", "_")
    if normalized_kind in _DISCRETE_SIGNAL_KINDS or "timestamp" in normalized_kind or normalized_kind.endswith("_events"):
        raise ValueError(
            f"signal kind {kind.value!r} is discrete; continuous digital filtering is not applicable."
        )
    rate_value = metadata["sampling_rate_hz"]
    if rate_value.status is not MetadataStatus.CONFIRMED or rate_value.value is None:
        raise ValueError("filtering requires a confirmed sampling rate in Hz.")
    rate = float(rate_value.value)
    if runtime.filter_artifact_store is None:
        raise RuntimeError("filtering requires a project-owned FilterArtifactStore.")
    if not isinstance(runtime.filter_artifact_store, FilterArtifactStore):
        raise TypeError("runtime filter artifact service is not a FilterArtifactStore.")

    sos = design_sos(parameters, rate)
    causal_order = 2 if parameters.filter_type == "notch" else int(parameters.order)
    if parameters.filter_type == "bandpass":
        causal_order *= 2
    if parameters.mode == "zero_phase":
        padlen = scipy_default_sos_padlen(sos)
        if reference.sample_interval.stop - reference.sample_interval.start <= padlen:
            raise ValueError(
                f"zero-phase filtering requires more than {padlen} samples; "
                f"the selected interval contains {reference.sample_interval.stop - reference.sample_interval.start}."
            )
        boundary = f"SciPy sosfiltfilt; odd extension; default padlen={padlen}; no samples outside the selected interval read"
        passes = 2
    else:
        boundary = "SciPy sosfilt; zero initial state at selected interval start; causal edge transient; no samples outside interval read"
        passes = 1
    effective_order = causal_order * passes

    prior_filtering = metadata["filtering_description"]
    prior_text = str(prior_filtering.value) if prior_filtering.value is not None else None
    current_text = (
        f"{parameters.filter_type} {parameters.mode} filter; "
        f"parameters={parameters.model_dump(mode='json')}; scipy={_scipy_version()}"
    )
    filtering_description = (
        f"{prior_text}; then {current_text}"
        if prior_filtering.status is MetadataStatus.CONFIRMED and prior_text
        else current_text
    )
    metadata_provenance = {
        item.name: item.provenance
        for item in context.metadata
        if item.provenance is not None
    }
    metadata_provenance["filtering_description"] = (
        f"created by {OPERATION_ID} {OPERATION_VERSION}; execution {runtime.execution_id}"
    )
    manifest = {
        "operation_id": OPERATION_ID,
        "operation_version": OPERATION_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "execution_id": runtime.execution_id,
        "approval_id": runtime.approval_id,
        "approved_by": runtime.approved_by,
        "dataset_id": reference.dataset.dataset_id,
        "source_dataset_reference": reference.dataset.model_dump(mode="json"),
        "source_channels": list(reference.channels),
        "sample_interval": reference.sample_interval.model_dump(mode="json"),
        "sample_coordinate": "zero-based half-open source sample interval; output sample zero maps to interval start",
        "sampling_rate_hz": rate,
        "sampling_rate_status": rate_value.status.value,
        "signal_kind": kind.value,
        "signal_kind_status": kind.status.value,
        "units": metadata["units"].value,
        "units_status": metadata["units"].status.value,
        "prior_filtering_description": prior_text,
        "prior_filtering_status": prior_filtering.status.value,
        "metadata_provenance": metadata_provenance,
        "filtering_description": filtering_description,
        "filtering_status": MetadataStatus.CONFIRMED.value,
        "parameters": parameters.model_dump(mode="json"),
        "causal_system_order": causal_order,
        "effective_order": effective_order,
        "passes": passes,
        "boundary_handling": boundary,
        "scipy_version": _scipy_version(),
    }
    with runtime.filter_artifact_store.writer(
        channel_count=len(reference.channels),
        sample_count=reference.sample_interval.stop - reference.sample_interval.start,
        manifest=manifest,
    ) as writer:
        for position, channel_index in enumerate(reference.channels):
            samples = resolved.channel(channel_index).samples
            output, _, _ = apply_filter(samples, parameters, rate)
            writer.write_channel(position, output)
        artifact_reference = writer.commit()
        derived_dataset_id = f"filtered-{writer.artifact_id}"

    units = metadata["units"]
    output = SignalFilterOutput(
        artifact_reference=artifact_reference,
        dataset_id=reference.dataset.dataset_id,
        derived_dataset_id=derived_dataset_id,
        source_channels=reference.channels,
        sample_interval=reference.sample_interval,
        sample_count=reference.sample_interval.stop - reference.sample_interval.start,
        sampling_rate_hz=rate,
        sampling_rate_status=rate_value.status,
        signal_kind=str(kind.value),
        signal_kind_status=kind.status,
        units=str(units.value) if units.value is not None else None,
        units_status=units.status,
        prior_filtering_description=prior_text,
        prior_filtering_status=prior_filtering.status,
        metadata_provenance=metadata_provenance,
        filter_type=parameters.filter_type,
        mode=parameters.mode,
        parameters=parameters,
        causal_system_order=causal_order,
        effective_order=effective_order,
        passes=passes,
        boundary_handling=boundary,
        implementation_version=IMPLEMENTATION_VERSION,
        scipy_version=_scipy_version(),
        execution_id=runtime.execution_id,
    )
    output_metadata = tuple(
        MetadataSnapshot(name=name, value=value.value, status=value.status)
        for name, value in metadata.items()
        if name != "filtering_description"
    ) + (
        MetadataSnapshot(
            name="filtering_description",
            value=filtering_description,
            status=MetadataStatus.CONFIRMED,
        ),
    )
    warnings = list(_prepare_warnings(input_data, parameters, context))
    if parameters.mode == "causal":
        warnings.append(
            "Causal filtering starts with zero state at the selected interval boundary; edge transients may affect early samples."
        )
    else:
        warnings.append(
            "Zero-phase filtering uses forward-backward passes and odd boundary extension; edge behavior is affected by padding."
        )
    return OperationResult(output, output_metadata, tuple(warnings))


def _scipy_version() -> str:
    try:
        return version("scipy")
    except PackageNotFoundError:
        return "unavailable"


FILTER_OPERATION = OperationDefinition(
    operation_id=OPERATION_ID,
    name="Explicit digital filter",
    description=(
        "Apply one explicitly configured SciPy second-order-section digital filter "
        "to selected channels of a confirmed continuous signal and selected sample interval."
    ),
    version=OPERATION_VERSION,
    implementation_version=IMPLEMENTATION_VERSION,
    input_model=SignalFilterInput,
    parameters_model=SignalFilterParameters,
    output_model=SignalFilterOutput,
    execute=_execute_filter,
    metadata_requirements=(
        MetadataRequirement(name="signal_kind", require_confirmed=True),
        MetadataRequirement(name="sampling_rate_hz", require_confirmed=True),
        MetadataRequirement(name="units", required=False),
        MetadataRequirement(name="filtering_description", required=False),
    ),
    warnings=(
        "Filtering is non-destructive and applies only to the approved channels and sample interval.",
        "The filter output is a derived signal; filter choice can alter waveform amplitude, shape, timing, and edge behavior.",
    ),
    limitations=(
        "No missing or nonfinite observations are interpolated or repaired.",
        "Causal mode uses zero initial state; zero-phase mode uses SciPy's odd-padding forward-backward procedure.",
        "Notch design uses SciPy iirnotch and is second order; order is not configurable for notch filters.",
        "Filtering discrete event timestamps or event identifiers is not supported.",
        "Downstream event timestamps are not shifted or recomputed by this operation.",
    ),
    prepare_warnings=_prepare_warnings,
)


def register_signal_filter(registry: OperationRegistry) -> OperationDefinition:
    """Register the explicit filtering operation under its stable identity."""
    if not isinstance(registry, OperationRegistry):
        raise TypeError("registry must be an OperationRegistry.")
    registry.register(FILTER_OPERATION)
    return FILTER_OPERATION
