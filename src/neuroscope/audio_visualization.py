"""Explicit display transformations for acoustic signal exploration.

These functions create visualization data only. They do not modify a source
recording, and their outputs are not scientific analysis artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.signal import get_window, hilbert


class SpectrogramConfig(BaseModel):
    """Validated short-time Fourier transform display parameters.

    The window length is interpreted in ``window_unit`` and rounded to the
    nearest sample with half-sample ties upward. Only complete frames are
    emitted; no implicit padding or boundary extension is used. Frame times
    identify window centers relative to the supplied recording sample zero.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_type: Literal["hann", "hamming", "blackman", "boxcar"] = "hann"
    window_unit: Literal["milliseconds", "samples"] = "milliseconds"
    window_size: float = Field(default=25.0, gt=0, allow_inf_nan=False)
    overlap_percent: float = Field(default=75.0, ge=0, lt=100, allow_inf_nan=False)
    fft_length: int | None = Field(default=None, gt=0)
    minimum_frequency_hz: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    maximum_frequency_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    quantity: Literal["magnitude", "power"] = "magnitude"
    scale: Literal["linear", "logarithmic"] = "linear"

    @model_validator(mode="after")
    def validate_frequency_range(self) -> SpectrogramConfig:
        if (
            self.maximum_frequency_hz is not None
            and self.maximum_frequency_hz <= self.minimum_frequency_hz
        ):
            raise ValueError("maximum frequency must exceed minimum frequency.")
        return self

    def resolved_window_samples(self, sampling_rate_hz: float, sample_count: int) -> int:
        """Resolve and validate window and FFT lengths for one source."""
        rate = _positive_rate(sampling_rate_hz)
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
            raise ValueError("sample_count must be a positive integer.")
        raw = (
            self.window_size * rate / 1000.0
            if self.window_unit == "milliseconds"
            else self.window_size
        )
        window_samples = math.floor(raw + 0.5)
        if window_samples < 2:
            raise ValueError("the selected window must contain at least two samples.")
        if window_samples > sample_count:
            raise ValueError("the selected window is longer than the signal interval.")
        if self.fft_length is not None and self.fft_length < window_samples:
            raise ValueError("FFT length must be at least the resolved window length.")
        nyquist = rate / 2.0
        maximum = nyquist if self.maximum_frequency_hz is None else self.maximum_frequency_hz
        if self.minimum_frequency_hz >= nyquist:
            raise ValueError("minimum frequency must be below the Nyquist frequency.")
        if maximum > nyquist:
            raise ValueError("maximum frequency must not exceed the Nyquist frequency.")
        if maximum <= self.minimum_frequency_hz:
            raise ValueError("frequency range contains no bins below Nyquist.")
        return window_samples

    def resolved_fft_length(self, window_samples: int) -> int:
        if self.fft_length is not None:
            return self.fft_length
        return 1 << (window_samples - 1).bit_length()


class EnvelopeConfig(BaseModel):
    """Parameters for an explicitly requested RMS or Hilbert envelope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["rms", "hilbert"] = "rms"
    window_unit: Literal["milliseconds", "samples"] = "milliseconds"
    window_size: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    smoothing_samples: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_method_parameters(self) -> EnvelopeConfig:
        if self.method == "rms" and self.smoothing_samples:
            raise ValueError("RMS already uses its explicit window; extra smoothing is unsupported.")
        return self

    def resolved_window_samples(
        self, sampling_rate_hz: float | None, sample_count: int
    ) -> int:
        if self.method == "hilbert":
            return 0
        if self.window_unit == "milliseconds":
            if sampling_rate_hz is None:
                raise ValueError(
                    "millisecond envelope windows require a confirmed sampling rate."
                )
            raw = self.window_size * _positive_rate(sampling_rate_hz) / 1000.0
        else:
            raw = self.window_size
        result = math.floor(raw + 0.5)
        if result < 1 or result > sample_count:
            raise ValueError("envelope window must fit within the signal interval.")
        if self.method == "rms" and result % 2 == 0:
            result += 1
        if result > sample_count:
            raise ValueError("rounded envelope window must fit within the signal interval.")
        return result


@dataclass(frozen=True, slots=True)
class SpectrogramResult:
    """Display grid and provenance for a one-sided STFT."""

    frequencies_hz: npt.NDArray[np.float64]
    times_s: npt.NDArray[np.float64]
    values: npt.NDArray[np.float64]
    quantity: str
    scale: str
    config: SpectrogramConfig
    sampling_rate_hz: float
    sample_start: int
    window_samples: int
    hop_samples: int
    implementation: str = "neuroscope.stft-display/1.0.0"


@dataclass(frozen=True, slots=True)
class EnvelopeResult:
    """A sample-aligned display envelope and its explicit method settings."""

    sample_indices: npt.NDArray[np.int64]
    values: npt.NDArray[np.float64]
    method: str
    config: EnvelopeConfig
    sampling_rate_hz: float | None
    sample_start: int
    boundary_convention: str
    implementation: str = "neuroscope.envelope-display/1.0.0"


def compute_spectrogram(
    signal: npt.ArrayLike,
    sampling_rate_hz: float,
    config: SpectrogramConfig,
    *,
    sample_start: int = 0,
    maximum_batch_frames: int = 256,
) -> SpectrogramResult:
    """Compute a batched one-sided STFT suitable for a spectrogram view.

    Magnitude is the absolute value of a window-sum-normalized one-sided STFT
    with interior positive-frequency bins doubled. Power is the window-sum-
    normalized squared FFT magnitude with interior positive-frequency bins
    doubled, the usual one-sided power convention.
    Logarithmic magnitude is ``20*log10(magnitude)`` and logarithmic power is
    ``10*log10(power)``, both relative to unit value; neither is sound-pressure
    level. Complete frames only are used, with timestamps at their centers.
    """
    values = _finite_real_1d(signal)
    if not isinstance(config, SpectrogramConfig):
        raise TypeError("config must be a SpectrogramConfig.")
    rate = _positive_rate(sampling_rate_hz)
    if isinstance(sample_start, bool) or not isinstance(sample_start, int) or sample_start < 0:
        raise ValueError("sample_start must be a non-negative integer.")
    if (
        isinstance(maximum_batch_frames, bool)
        or not isinstance(maximum_batch_frames, int)
        or maximum_batch_frames < 1
    ):
        raise ValueError("maximum_batch_frames must be a positive integer.")
    window_samples = config.resolved_window_samples(rate, int(values.size))
    fft_length = config.resolved_fft_length(window_samples)
    overlap_samples = math.floor(window_samples * config.overlap_percent / 100.0 + 0.5)
    if overlap_samples >= window_samples:
        raise ValueError(
            "overlap rounds to the full window; reduce overlap or increase window size."
        )
    hop_samples = window_samples - overlap_samples
    window = np.asarray(get_window(config.window_type, window_samples, fftbins=True), dtype=np.float64)
    frame_starts = np.arange(
        0, int(values.size) - window_samples + 1, hop_samples, dtype=np.int64
    )
    if frame_starts.size == 0:
        raise ValueError("the selected interval does not contain a complete STFT frame.")
    full_frequencies = np.fft.rfftfreq(fft_length, d=1.0 / rate)
    maximum = rate / 2.0 if config.maximum_frequency_hz is None else config.maximum_frequency_hz
    frequency_mask = (
        (full_frequencies >= config.minimum_frequency_hz)
        & (full_frequencies <= maximum)
    )
    frequencies = full_frequencies[frequency_mask].astype(np.float64, copy=True)
    if not frequencies.size:
        raise ValueError("the selected frequency range contains no FFT bins.")

    output = np.empty((int(frequency_mask.sum()), int(frame_starts.size)), dtype=np.float64)
    one_sided_scale = np.ones(full_frequencies.size, dtype=np.float64)
    one_sided_power_scale = np.ones(full_frequencies.size, dtype=np.float64)
    if fft_length % 2 == 0:
        one_sided_scale[1:-1] = 2.0
        one_sided_power_scale[1:-1] = 2.0
    elif one_sided_scale.size > 1:
        one_sided_scale[1:] = 2.0
        one_sided_power_scale[1:] = 2.0
    for batch_start in range(0, int(frame_starts.size), maximum_batch_frames):
        batch_stop = min(batch_start + maximum_batch_frames, int(frame_starts.size))
        offsets = frame_starts[batch_start:batch_stop]
        indices = offsets[:, None] + np.arange(window_samples, dtype=np.int64)[None, :]
        frames = values[indices] * window[None, :]
        spectrum = np.fft.rfft(frames, n=fft_length, axis=1)
        if config.quantity == "magnitude":
            quantity_values = (
                np.abs(spectrum) * one_sided_scale[None, :] / float(window.sum())
            )
        else:
            quantity_values = (
                np.abs(spectrum) ** 2
                * one_sided_power_scale[None, :]
                / float(window.sum()) ** 2
            )
        selected = quantity_values[:, frequency_mask]
        if config.scale == "logarithmic":
            factor = 10.0 if config.quantity == "power" else 20.0
            selected = factor * np.log10(np.maximum(selected, np.finfo(np.float64).tiny))
        output[:, batch_start:batch_stop] = selected.T

    times = (sample_start + frame_starts + window_samples / 2.0) / rate
    frequencies.setflags(write=False)
    times = np.asarray(times, dtype=np.float64)
    times.setflags(write=False)
    output.setflags(write=False)
    return SpectrogramResult(
        frequencies, times, output, config.quantity, config.scale, config,
        rate, sample_start, window_samples, hop_samples,
    )


def compute_envelope(
    signal: npt.ArrayLike,
    sampling_rate_hz: float | None,
    config: EnvelopeConfig,
    *,
    sample_start: int = 0,
) -> EnvelopeResult:
    """Compute a sample-aligned RMS or Hilbert-magnitude display envelope.

    RMS uses a centered odd-length window. Reflected samples provide the
    complete window at both interval boundaries, and output sample ``i`` is
    aligned to input sample ``i``. Hilbert magnitude uses SciPy's analytic
    signal over the selected interval; edge transients are retained and no
    padding is added. Optional Hilbert smoothing is a centered reflected moving
    average with the explicitly supplied sample width. RMS does not accept an
    additional smoothing step.
    """
    values = _finite_real_1d(signal)
    if not isinstance(config, EnvelopeConfig):
        raise TypeError("config must be an EnvelopeConfig.")
    rate = _positive_rate(sampling_rate_hz) if sampling_rate_hz is not None else None
    if isinstance(sample_start, bool) or not isinstance(sample_start, int) or sample_start < 0:
        raise ValueError("sample_start must be a non-negative integer.")
    if config.method == "rms":
        window_samples = config.resolved_window_samples(rate, int(values.size))
        radius = window_samples // 2
        padded = np.pad(values, (radius, radius), mode="reflect")
        squared = np.square(padded, dtype=np.float64)
        cumulative = np.empty(squared.size + 1, dtype=np.float64)
        cumulative[0] = 0.0
        np.cumsum(squared, out=cumulative[1:])
        sums = cumulative[window_samples:] - cumulative[:-window_samples]
        envelope = np.sqrt(sums / window_samples)
        boundary = "reflected samples; centered odd window; same-length output"
    else:
        envelope = np.abs(hilbert(values))
        if config.smoothing_samples:
            width = config.smoothing_samples
            if width % 2 == 0:
                raise ValueError("Hilbert smoothing_samples must be odd when nonzero.")
            radius = width // 2
            padded = np.pad(envelope, (radius, radius), mode="reflect")
            envelope = np.convolve(
                padded, np.full(width, 1.0 / width, dtype=np.float64), mode="valid"
            )
        boundary = "SciPy Hilbert transform on the selected interval; edge transients retained"
        if config.smoothing_samples:
            boundary += "; optional reflected moving-average smoothing"
    samples = np.arange(sample_start, sample_start + values.size, dtype=np.int64)
    envelope = np.asarray(envelope, dtype=np.float64)
    samples.setflags(write=False)
    envelope.setflags(write=False)
    return EnvelopeResult(
        samples, envelope, config.method, config, rate, sample_start, boundary
    )


def _finite_real_1d(signal: npt.ArrayLike) -> npt.NDArray[np.float64]:
    values = np.asarray(signal)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("signal must be a nonempty one-dimensional array.")
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        raise TypeError("signal must contain real numeric values.")
    if not np.isfinite(values).all():
        raise ValueError("signal must contain only finite values.")
    return np.asarray(values, dtype=np.float64)


def _positive_rate(sampling_rate_hz: float) -> float:
    if isinstance(sampling_rate_hz, bool):
        raise TypeError("sampling_rate_hz must be a finite positive number.")
    try:
        rate = float(sampling_rate_hz)
    except (TypeError, ValueError) as exc:
        raise TypeError("sampling_rate_hz must be a finite positive number.") from exc
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("sampling_rate_hz must be finite and positive.")
    return rate
