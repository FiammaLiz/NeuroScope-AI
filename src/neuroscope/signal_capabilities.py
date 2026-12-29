"""Configured-modality capabilities for implemented scientific operations.

This catalog is deliberately separate from experimental context. It describes
what the application can currently display or execute for a configured signal
type; it does not infer modality from variable names or promise future tools.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .analysis.contracts import OperationDefinition
from .exploration import MetadataStatus


@dataclass(frozen=True, slots=True)
class OperationCapability:
    """A registered operation and the signal/artifact contracts it can consume."""

    definition: OperationDefinition
    source_modalities: tuple[str, ...]
    compatible_input_artifacts: tuple[str, ...]

    @property
    def required_metadata(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.definition.metadata_requirements)

    @property
    def prerequisites(self) -> tuple[str, ...]:
        required = _OPERATION_COMPATIBILITY.get(
            self.definition.operation_id, ((), (), ())
        )[2]
        return tuple(dict.fromkeys((*self.definition.prerequisites, *required)))


@dataclass(frozen=True, slots=True)
class SignalCapability:
    """Available representations and operations for one metadata state."""

    modality: str | None
    metadata_status: MetadataStatus
    display_representations: tuple[str, ...]
    operations: tuple[OperationCapability, ...]

    @property
    def modality_is_confirmed(self) -> bool:
        return self.modality is not None and self.metadata_status is MetadataStatus.CONFIRMED

    @property
    def confirmation_message(self) -> str | None:
        if self.modality_is_confirmed:
            return None
        if self.modality is None or self.metadata_status is MetadataStatus.UNKNOWN:
            return "Signal modality is unknown; only generic numeric trace display is available."
        return (
            f"Signal modality '{self.modality}' is inferred, not confirmed. "
            "Confirm it before using modality-specific scientific operations."
        )


_MODALITY_REPRESENTATIONS: dict[str | None, tuple[str, ...]] = {
    "raw_voltage": ("trace",),
    "lfp": ("trace",),
    "mua": ("trace",),
    "audio": ("trace", "oscillogram", "spectrogram", "envelope"),
    "acoustic_envelope": ("trace",),
    "behavioral": ("trace",),
    "spike_times": (),
    "other": ("trace",),
    None: ("trace",),
}

_OPERATION_COMPATIBILITY: dict[
    str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
] = {
    "neuroscope.spike.detect-negative": (
        ("raw_voltage",), ("continuous-signal",), ()
    ),
    "neuroscope.spike.detect-signed-peaks": (
        ("raw_voltage",), ("continuous-signal",), ()
    ),
    "neuroscope.spike.extract-waveforms": (
        ("raw_voltage",),
        ("continuous-signal", "detector-event-collection"),
        ("successful compatible detector event collection",),
    ),
    "neuroscope.spike.analyze-isi": (
        ("raw_voltage", "spike_times"),
        ("detector-event-collection",),
        ("successful compatible detector event collection",),
    ),
    "neuroscope.mua.calc-mua": (
        ("raw_voltage",), ("continuous-signal",), ()
    ),
    "neuroscope.mua.average-traces": (
        ("mua",),
        ("persistent-mua-trace-artifact",),
        ("two or more explicitly selected compatible MUAtrace artifacts",),
    ),
    "neuroscope.signal.filter": (
        (
            "raw_voltage", "lfp", "eeg", "ecg", "audio",
            "acoustic_envelope", "mua", "behavioral", "other",
        ),
        ("continuous-signal",),
        (),
    ),
}


class SignalCapabilityRegistry:
    """Resolve capabilities only from explicitly stored signal metadata.

    Unknown and inferred signal kinds remain distinguishable. The metadata
    status affects whether a modality-specific launcher may execute; it never
    changes or confirms the underlying scientific metadata.
    """

    def __init__(self, definitions: Iterable[OperationDefinition]) -> None:
        registered: dict[str, OperationDefinition] = {}
        for definition in definitions:
            if definition.operation_id in registered:
                raise ValueError(
                    f"duplicate operation definition: {definition.operation_id}"
                )
            registered[definition.operation_id] = definition
        self._operations: dict[str, OperationCapability] = {}
        for operation_id, (modalities, artifacts, _prerequisites) in _OPERATION_COMPATIBILITY.items():
            definition = registered.get(operation_id)
            if definition is not None:
                self._operations[operation_id] = OperationCapability(
                    definition, modalities, artifacts
                )

    def for_metadata(
        self, signal_kind: str | None, status: MetadataStatus
    ) -> SignalCapability:
        """Return display and registered-operation capabilities for metadata."""
        if not isinstance(status, MetadataStatus):
            raise TypeError("signal-kind status must be a MetadataStatus value.")
        modality = signal_kind if status is not MetadataStatus.UNKNOWN else None
        representations = _MODALITY_REPRESENTATIONS.get(
            modality, _MODALITY_REPRESENTATIONS[None]
        )
        operations = tuple(
            capability
            for capability in self._operations.values()
            if modality in capability.source_modalities
        )
        return SignalCapability(modality, status, representations, operations)

    def operation_for(self, operation_id: str) -> OperationCapability | None:
        """Return a capability only when its real operation is registered."""
        return self._operations.get(operation_id)
