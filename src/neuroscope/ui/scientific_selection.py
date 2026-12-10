"""Typed, GUI-independent selection shared by scientific workspaces."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from ..exploration import SampleWindow


@dataclass(frozen=True, slots=True)
class ScientificSelectionState:
    """Current researcher selection in original dataset coordinates.

    ``viewport`` describes navigation only. ``analysis_interval`` is an
    optional, explicitly selected half-open interval used by analyses.
    Neither field changes the underlying dataset or any saved result.
    """

    dataset_id: str | None = None
    channel_count: int | None = None
    sample_count: int | None = None
    active_detection_id: str | None = None
    active_channel_index: int | None = None
    selected_channel_indices: tuple[int, ...] = ()
    cursor_sample_index: int | None = None
    selected_event_id: str | None = None
    analysis_interval: SampleWindow | None = None
    viewport: SampleWindow | None = None

    def __post_init__(self) -> None:
        if self.dataset_id is None:
            if self.channel_count is not None or self.sample_count is not None or self.viewport is not None:
                raise ValueError("dataset dimensions require a dataset identity.")
            if any((self.active_channel_index is not None,
                    self.active_detection_id is not None,
                    self.cursor_sample_index is not None,
                    self.selected_event_id is not None,
                    self.analysis_interval is not None,
                    self.selected_channel_indices)):
                raise ValueError("selection values require a dataset identity.")
            return
        if self.channel_count is None or self.channel_count <= 0:
            raise ValueError("a selected dataset requires a positive channel count.")
        if self.sample_count is None or self.sample_count <= 0:
            raise ValueError("a selected dataset requires a positive sample count.")
        for name, value in (("channel_count", self.channel_count), ("sample_count", self.sample_count)):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be a positive integer.")
        if any(isinstance(index, bool) or not isinstance(index, Integral)
               for index in self.selected_channel_indices):
            raise TypeError("selected channel indices must be integers.")
        if len(set(self.selected_channel_indices)) != len(self.selected_channel_indices):
            raise ValueError("selected channel indices must be unique.")
        if any(not 0 <= index < self.channel_count for index in self.selected_channel_indices):
            raise ValueError("selected channel index is outside the dataset.")
        if self.active_channel_index is not None and (
            isinstance(self.active_channel_index, bool)
            or not isinstance(self.active_channel_index, Integral)
        ):
            raise TypeError("active channel index must be an integer.")
        if self.active_channel_index is not None and not 0 <= self.active_channel_index < self.channel_count:
            raise ValueError("active channel index is outside the dataset.")
        if self.cursor_sample_index is not None and (
            isinstance(self.cursor_sample_index, bool)
            or not isinstance(self.cursor_sample_index, Integral)
        ):
            raise TypeError("cursor sample index must be an integer.")
        if self.cursor_sample_index is not None and not 0 <= self.cursor_sample_index < self.sample_count:
            raise ValueError("cursor sample index is outside the dataset.")
        for name, interval in (("analysis interval", self.analysis_interval), ("viewport", self.viewport)):
            if interval is not None:
                if not isinstance(interval, SampleWindow):
                    raise TypeError(f"{name} must use SampleWindow sample coordinates.")
                if interval.stop > self.sample_count:
                    raise ValueError(f"{name} is outside the dataset.")
