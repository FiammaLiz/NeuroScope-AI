"""Session-scoped signal sources and lightweight time-series subplot state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from .audio_visualization import EnvelopeConfig, SpectrogramConfig
from .data_access import DatasetAccessError, DatasetRegistration, DatasetStore
from .dataset_loading import PreparedDataset
from .domain import DatasetProfile
from .exploration import SampleWindow


class SignalSourceError(ValueError):
    """A signal source or subplot selection is invalid or no longer available."""


@dataclass(frozen=True, slots=True)
class SignalSource:
    """One configured dataset variable retained for this application session.

    ``source_id`` is the existing profile dataset identity. The session-scoped
    registration separately protects controlled access from stale references.
    The prepared dataset retains an in-memory array or its active lazy source.
    """

    source_id: str
    prepared: PreparedDataset
    registration: DatasetRegistration
    sample_origin: int = 0
    source_channel_indices: tuple[int, ...] | None = None

    @property
    def label(self) -> str:
        """Return a concise name that distinguishes variables in one file."""
        variable = self.profile.dataset_path
        return (
            f"{self.prepared.path.name} · {variable}"
            if variable else self.prepared.profile.name
        )

    @property
    def profile(self) -> DatasetProfile:
        """Return the live profile, including metadata confirmed in-session."""
        return self.prepared.exploration.profile

    @property
    def dataset_id(self) -> str:
        """Return the stable dataset identity represented by this source."""
        return self.registration.dataset.dataset_id

    @property
    def variable_name(self) -> str | None:
        """Return the configured variable path when this source came from MAT."""
        return self.profile.dataset_path

    @property
    def channel_indices(self) -> tuple[int, ...]:
        """Return integer channel identities in confirmed orientation order."""
        return tuple(range(self.channel_count))

    def source_channel(self, channel_index: int) -> int:
        """Return the immediate source channel represented by this channel."""
        if not 0 <= channel_index < self.channel_count:
            raise SignalSourceError("channel index is outside this source.")
        if self.source_channel_indices is None:
            return channel_index
        return self.source_channel_indices[channel_index]

    @property
    def channel_count(self) -> int:
        return self.registration.channel_count

    @property
    def sample_count(self) -> int:
        return self.registration.sample_count


@dataclass(slots=True)
class SignalSubplot:
    """A single source/channel trace with its own sample-coordinate viewport."""

    source_id: str
    channel_index: int
    window: SampleWindow
    plot_id: str = field(default_factory=lambda: uuid4().hex)
    visible: bool = True
    representation: str = "trace"
    position: str = "bottom"
    config: SpectrogramConfig | EnvelopeConfig | None = None
    associated_source_id: str | None = None

    def __post_init__(self) -> None:
        if not self.source_id:
            raise SignalSourceError("subplot source_id must not be empty.")
        if (
            isinstance(self.channel_index, bool)
            or not isinstance(self.channel_index, int)
            or self.channel_index < 0
        ):
            raise SignalSourceError("subplot channel_index must be a non-negative integer.")
        if not isinstance(self.window, SampleWindow):
            raise TypeError("subplot window must be a SampleWindow.")
        if self.representation not in {
            "trace", "oscillogram", "spectrogram", "envelope", "imported_envelope"
        }:
            raise SignalSourceError("unsupported signal subplot representation.")
        if self.position not in {"top", "bottom"}:
            raise SignalSourceError("subplot position must be 'top' or 'bottom'.")
        if self.representation == "spectrogram" and not isinstance(
            self.config, SpectrogramConfig
        ):
            raise SignalSourceError("spectrogram plots require SpectrogramConfig.")
        if self.representation == "envelope" and not isinstance(
            self.config, EnvelopeConfig
        ):
            raise SignalSourceError("calculated envelopes require EnvelopeConfig.")
        if self.representation == "imported_envelope" and not self.associated_source_id:
            raise SignalSourceError(
                "an imported envelope must retain its explicitly associated audio source."
            )

    @classmethod
    def for_source(
        cls,
        source: SignalSource,
        channel_index: int = 0,
        *,
        representation: str = "trace",
        position: str = "bottom",
        config: SpectrogramConfig | EnvelopeConfig | None = None,
        associated_source_id: str | None = None,
    ) -> SignalSubplot:
        """Create a full-recording plot after validating its channel."""
        if not 0 <= channel_index < source.channel_count:
            raise SignalSourceError("subplot channel is outside the source.")
        return cls(
            source_id=source.source_id,
            channel_index=channel_index,
            window=SampleWindow(0, source.sample_count),
            representation=representation,
            position=position,
            config=config,
            associated_source_id=associated_source_id,
        )

    def select_channel(self, channel_index: int, source: SignalSource) -> None:
        """Change this subplot's channel without changing other source views."""
        if source.source_id != self.source_id:
            raise SignalSourceError("subplot source does not match the supplied source.")
        if (
            isinstance(channel_index, bool)
            or not isinstance(channel_index, int)
            or not 0 <= channel_index < source.channel_count
        ):
            raise SignalSourceError("subplot channel is outside the source.")
        self.channel_index = channel_index


class SignalSourceRegistry:
    """Own multiple prepared sources through the existing controlled data store.

    The registry owns active session registrations, not copies of signal arrays.
    Removing a subplot is intentionally separate from unregistering its source.
    """

    def __init__(self, data_store: DatasetStore) -> None:
        if not isinstance(data_store, DatasetStore):
            raise TypeError("data_store must be a DatasetStore.")
        self._data_store = data_store
        self._sources: dict[str, SignalSource] = {}

    def register(
        self,
        prepared: PreparedDataset,
        *,
        sample_origin: int = 0,
        source_channel_indices: tuple[int, ...] | None = None,
    ) -> SignalSource:
        """Register an additional prepared source without replacing other ones."""
        if not isinstance(prepared, PreparedDataset):
            raise TypeError("prepared must be a PreparedDataset.")
        if isinstance(sample_origin, bool) or not isinstance(sample_origin, int) or sample_origin < 0:
            raise ValueError("sample_origin must be a non-negative integer.")
        if source_channel_indices is not None and (
            len(source_channel_indices) != prepared.exploration.summary.channel_count
            or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in source_channel_indices)
        ):
            raise ValueError("source channel mapping must match the prepared channel count.")
        source_id = prepared.profile.dataset_id
        if source_id in self._sources:
            raise SignalSourceError(
                f"source {source_id!r} is already registered; reuse or replace it explicitly."
            )
        registration = self._data_store.register(prepared.exploration)
        source = SignalSource(
            source_id, prepared, registration, sample_origin, source_channel_indices
        )
        self._sources[source_id] = source
        return source

    def replace(self, source_id: str, prepared: PreparedDataset) -> SignalSource:
        """Replace one source registration while retaining its stable identity."""
        previous = self.get(source_id)
        if prepared.profile.dataset_id != source_id:
            raise SignalSourceError("replacement dataset identity must match the source.")
        registration = self._data_store.replace(
            previous.registration.session_handle, prepared.exploration
        )
        source = SignalSource(source_id, prepared, registration)
        self._sources[source_id] = source
        return source

    def get(self, source_id: str) -> SignalSource:
        try:
            return self._sources[source_id]
        except KeyError as exc:
            raise SignalSourceError(f"unknown or unloaded signal source: {source_id!r}.") from exc

    def find_mat_variable(
        self, path: str | Path, variable_name: str
    ) -> SignalSource | None:
        """Find a registered variable by its canonical file and MATLAB path."""
        resolved = str(Path(path).resolve())
        for source in self._sources.values():
            profile = source.profile
            if (
                str(Path(profile.source_path).resolve()) == resolved
                and profile.dataset_path == variable_name
            ):
                return source
        return None

    def values(self) -> tuple[SignalSource, ...]:
        return tuple(self._sources.values())

    def clear(self, *, keep: frozenset[str] = frozenset()) -> None:
        """Explicitly release all registrations except the listed source IDs."""
        for source_id in tuple(self._sources):
            if source_id in keep:
                continue
            source = self._sources.pop(source_id)
            try:
                self._data_store.unregister(source.registration.session_handle)
            except DatasetAccessError:
                source.prepared.close()
