"""MAT variable discovery and explicit setup for the single-array workspace."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from scipy.io import whosmat

from .data.hdf5_source import inspect_matlab_v73, is_matlab_v73
from .data.loaders import DataLoadError
from .domain import DatasetMetadata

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

    def __post_init__(self) -> None:
        if self.sampling_rate_hz is not None and (
            not math.isfinite(self.sampling_rate_hz) or self.sampling_rate_hz <= 0
        ):
            raise ValueError("Sampling rate must be finite and positive, or blank.")
        if len(self.variable.shape) == 2 and self.channel_axis not in (0, 1):
            raise ValueError(f"Confirm channel orientation for {self.variable.name}.")
        if len(self.variable.shape) == 1 and self.channel_axis is not None:
            raise ValueError("A vector has one channel and no channel axis.")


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
    unchanged = existing_profile is not None and all(
        getattr(profile.metadata, key) == value for key, value in values.items()
    )
    populated = [key for key, value in values.items() if value is not None]
    was_confirmed = bool(populated) and all(key in profile.confirmed_fields for key in populated)
    confirmed = [
        key for key, value in values.items() if value is not None and setup.confirmed
    ]
    inferred = [
        key
        for key, value in values.items()
        if value is not None and not setup.confirmed
    ]
    axis_fields = ["channel_axis"] if setup.channel_axis is not None else []
    identity_text = str(prepared.path.resolve()) + "\0" + setup.variable.name
    if existing_profile is not None and profile.metadata.channel_axis != setup.channel_axis:
        identity_text += f"\0axis={setup.channel_axis}"
    identity = hashlib.sha256(identity_text.encode()).hexdigest()[:12]
    managed = set(values)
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
            ],
            "created_at": (
                datetime.now(timezone.utc).isoformat()
                if existing_profile is not None and existing_profile.metadata.channel_axis != setup.channel_axis
                else profile.created_at
            ),
        }
    )
    if unchanged and setup.confirmed == was_confirmed:
        # Preserve individual evidence states when an unchanged, partly confirmed
        # configuration is reopened through the wizard.
        profile = profile.model_copy(update={
            "confirmed_fields": list(existing_profile.confirmed_fields),
            "inferred_fields": list(existing_profile.inferred_fields),
            "unknown_fields": list(existing_profile.unknown_fields),
        })
    return PreparedDataset(
        prepared.path,
        prepared.array,
        profile,
        DatasetExploration(prepared.array, profile),
    )
