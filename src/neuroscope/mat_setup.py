"""MAT variable discovery and explicit setup for the single-array workspace."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from scipy.io import whosmat

from .data.hdf5_source import inspect_matlab_v73, is_matlab_v73
from .data.loaders import DataLoadError
from .domain import DatasetMetadata
from .exploration import MetadataStatus

SIGNAL_TYPES = {
    "Raw neural signal": "raw_voltage",
    "LFP": "lfp",
    "EEG": "eeg",
    "ECG": "ecg",
    "Audio": "audio",
    "Acoustic envelope": "acoustic_envelope",
    "Multi-unit activity (MUA)": "mua",
    "Spike timestamps": "spike_times",
    "Behavioral signal": "behavioral",
    "Other / Unclassified": "",
}


@dataclass(frozen=True, slots=True)
class MatVariable:
    name: str
    shape: tuple[int, ...]
    dtype: str
    attributes: dict[str, object]

    @property
    def supported(self) -> bool:
        return len(self.shape) in (1, 2) and all(size > 0 for size in self.shape)


@dataclass(frozen=True, slots=True)
class VariableSetup:
    variable: MatVariable
    signal_kind: str | None
    sampling_rate_hz: float | None
    channel_axis: int | None
    units: str | None
    confirmed: bool
    filtering_description: str | None = None
    field_statuses: Mapping[str, MetadataStatus] | None = None
    metadata_provenance: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.sampling_rate_hz is not None and (
            not math.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0
        ):
            raise ValueError("Sampling rate must be finite and positive, or blank.")
        if len(self.variable.shape) == 2 and self.channel_axis not in (0, 1):
            raise ValueError(f"Confirm channel orientation for {self.variable.name}.")
        if len(self.variable.shape) == 1 and self.channel_axis is not None:
            raise ValueError("A vector has one channel and no channel axis.")

    def status_for(self, field: str) -> MetadataStatus:
        """Return the evidence status of one configured metadata field."""
        value = getattr(self, field, None)
        if value is None:
            return MetadataStatus.UNKNOWN
        if self.field_statuses is not None and field in self.field_statuses:
            return MetadataStatus(self.field_statuses[field])
        return MetadataStatus.CONFIRMED if self.confirmed else MetadataStatus.INFERRED

    def provenance_for(self, field: str) -> str:
        """Return the stored origin or a conservative legacy description."""
        if self.metadata_provenance and field in self.metadata_provenance:
            return self.metadata_provenance[field]
        status = self.status_for(field)
        if status is MetadataStatus.UNKNOWN:
            return "unknown"
        return (
            "researcher-confirmed in dataset setup"
            if status is MetadataStatus.CONFIRMED
            else "inferred; original source not recorded"
        )


def variable_setup_from_profile(variable: MatVariable, profile) -> VariableSetup:
    """Build a setup while preserving per-field status and provenance."""
    field_names = (
        "signal_kind", "sampling_rate_hz", "units", "filtering_description"
    )
    statuses = {}
    for name in field_names:
        value = getattr(profile.metadata, name)
        statuses[name] = (
            MetadataStatus.CONFIRMED if name in profile.confirmed_fields
            else MetadataStatus.INFERRED if name in profile.inferred_fields
            else MetadataStatus.UNKNOWN if value is None or name in profile.unknown_fields
            else MetadataStatus.INFERRED
        )
    populated = [name for name in field_names if getattr(profile.metadata, name) is not None]
    return VariableSetup(
        variable=variable,
        signal_kind=profile.metadata.signal_kind,
        sampling_rate_hz=profile.metadata.sampling_rate_hz,
        channel_axis=profile.metadata.channel_axis,
        units=profile.metadata.units,
        confirmed=bool(populated) and all(
            statuses[name] is MetadataStatus.CONFIRMED for name in populated
        ),
        filtering_description=profile.metadata.filtering_description,
        field_statuses=statuses,
        metadata_provenance=dict(profile.metadata_provenance),
    )


def discover_mat_variables(path: str | Path) -> tuple[MatVariable, ...]:
    """Inspect supported variables without loading numeric array contents."""
    path = Path(path)
    if is_matlab_v73(path):
        return tuple(
            MatVariable(item.path, item.shape, item.dtype, item.attributes)
            for item in inspect_matlab_v73(path, include_unsupported_dimensions=True)
        )
    numeric_classes = {
        "double",
        "single",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
    }
    try:
        entries = whosmat(path)
    except (OSError, ValueError, NotImplementedError) as exc:
        raise DataLoadError(f"Could not inspect {path.name}: {exc}") from exc
    result = []
    for name, shape, matlab_class in entries:
        if matlab_class not in numeric_classes:
            continue
        logical = (
            (math.prod(shape),) if len(shape) == 2 and 1 in shape else tuple(shape)
        )
        result.append(MatVariable(name, logical, f"MATLAB {matlab_class}", {}))
    return tuple(result)


def suggested_kind(variable: MatVariable) -> str | None:
    """Return an editable suggestion. It carries no confirmation status."""
    explicit = variable.attributes.get("signal_kind")
    if isinstance(explicit, str) and explicit:
        return explicit
    name = variable.name.lower()
    for fragment, kind in (
        ("envelope", "acoustic_envelope"),
        ("spike_time", "spike_times"),
        ("mua", "mua"),
        ("lfp", "lfp"),
        ("eeg", "eeg"),
        ("ecg", "ecg"),
        ("audio", "audio"),
        ("behavior", "behavioral"),
        ("neural", "raw_voltage"),
    ):
        if fragment in name:
            return kind
    return None


def apply_variable_setup(prepared, setup: VariableSetup, existing_profile=None):
    """Attach reviewed metadata and a variable-specific identity to a prepared source."""
    from .dataset_loading import PreparedDataset
    from .exploration import DatasetExploration

    profile = existing_profile or prepared.profile
    metadata = DatasetMetadata.model_validate(
        {
            **profile.metadata.model_dump(),
            "channel_axis": prepared.profile.metadata.channel_axis,
            "time_axis": prepared.profile.metadata.time_axis,
            "signal_kind": setup.signal_kind,
            "sampling_rate_hz": setup.sampling_rate_hz,
            "units": setup.units,
            "filtering_description": setup.filtering_description,
        }
    )
    values = {
        "signal_kind": setup.signal_kind,
        "sampling_rate_hz": setup.sampling_rate_hz,
        "units": setup.units,
        "filtering_description": setup.filtering_description,
    }
    populated = [key for key, value in values.items() if value is not None]
    unchanged = existing_profile is not None and all(
        getattr(profile.metadata, key) == value for key, value in values.items()
    )
    if setup.field_statuses is not None:
        statuses = {
            key: (
                MetadataStatus.UNKNOWN if value is None
                else MetadataStatus(setup.field_statuses.get(
                    key,
                    MetadataStatus.CONFIRMED if setup.confirmed else MetadataStatus.INFERRED,
                ))
            )
            for key, value in values.items()
        }
    elif unchanged and existing_profile is not None:
        statuses = {
            key: (
                MetadataStatus.CONFIRMED if key in profile.confirmed_fields
                else MetadataStatus.INFERRED if key in profile.inferred_fields
                else MetadataStatus.UNKNOWN
            )
            for key in values
        }
    else:
        statuses = {
            key: (
                MetadataStatus.UNKNOWN if value is None
                else MetadataStatus.CONFIRMED if setup.confirmed
                else MetadataStatus.INFERRED
            )
            for key, value in values.items()
        }
    confirmed = [key for key in populated if statuses[key] is MetadataStatus.CONFIRMED]
    inferred = [key for key in populated if statuses[key] is MetadataStatus.INFERRED]
    unknown_values = [key for key in values if statuses[key] is MetadataStatus.UNKNOWN]
    axis_fields = ["channel_axis"] if setup.channel_axis is not None else []
    identity_text = str(prepared.path.resolve()) + "\0" + setup.variable.name
    if existing_profile is not None and profile.metadata.channel_axis != setup.channel_axis:
        identity_text += f"\0axis={setup.channel_axis}"
    identity = hashlib.sha256(identity_text.encode()).hexdigest()[:12]
    managed = set(values)
    origins = dict(profile.metadata_provenance)
    for key in values:
        if statuses[key] is MetadataStatus.UNKNOWN:
            origins.pop(key, None)
        elif setup.metadata_provenance and key in setup.metadata_provenance:
            origins[key] = setup.metadata_provenance[key]
        elif unchanged and existing_profile is not None:
            origins.setdefault(key, "stored project metadata; origin not recorded")
        elif statuses[key] is MetadataStatus.CONFIRMED:
            origins[key] = "researcher-confirmed in dataset setup"
        else:
            origins[key] = "inferred; original source not recorded"
    if setup.channel_axis is not None:
        origins["channel_axis"] = "researcher-selected in dataset setup"
    profile = profile.model_copy(
        update={
            "dataset_id": (
                profile.dataset_id if existing_profile is not None
                and profile.metadata.channel_axis == setup.channel_axis else identity
            ),
            "dataset_path": profile.dataset_path or setup.variable.name,
            "metadata": metadata,
            "confirmed_fields": [
                key for key in profile.confirmed_fields if key not in managed | {"channel_axis", "time_axis"}
            ]
            + axis_fields
            + confirmed,
            "inferred_fields": [
                key for key in profile.inferred_fields if key not in managed | {"channel_axis", "time_axis"}
            ]
            + inferred,
            "unknown_fields": [
                key for key in profile.unknown_fields if key not in managed | {"channel_axis", "time_axis"}
            ] + unknown_values,
            "metadata_provenance": origins,
            "created_at": (
                datetime.now(timezone.utc).isoformat()
                if existing_profile is not None and existing_profile.metadata.channel_axis != setup.channel_axis
                else profile.created_at
            ),
        }
    )
    return PreparedDataset(
        prepared.path,
        prepared.array,
        profile,
        DatasetExploration(prepared.array, profile),
    )
