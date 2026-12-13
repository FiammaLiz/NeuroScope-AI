"""Bounded, non-persistent scientific previews for interactive GUI use."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..analysis.contracts import SampleInterval
from ..analysis.mua import calc_mua
from ..data_access import DatasetRegistration, DatasetStore
from ..exploration import SampleWindow


def waveform_preview(
    data_store: DatasetStore,
    registration: DatasetRegistration,
    *,
    channel_index: int,
    mode: str,
    centers: Sequence[tuple[int, str | None]],
    interval: SampleWindow | None,
    pre_samples: int,
    post_samples: int,
    max_display: int,
) -> dict[str, object]:
    """Read only complete, bounded snippets; return arrays for display only."""
    eligible_centers = [
        (sample, event_id)
        for sample, event_id in centers
        if interval is None or interval.start <= sample < interval.stop
    ]
    selected = eligible_centers if mode in {"overlay", "mean", "overlay_mean"} else eligible_centers[:1]
    waveform_length = pre_samples + post_samples + 1
    eligible: list[tuple[int, str | None]] = []
    excluded = 0
    for sample, event_id in selected:
        start = sample - pre_samples
        stop = sample + post_samples + 1
        if start < 0 or stop > registration.sample_count:
            excluded += 1
        else:
            eligible.append((sample, event_id))
    if mode in {"selected", "segment"}:
        if not selected:
            return {"message": "Select a detected event or place the signal cursor to preview a segment."}
        if excluded:
            return {
                "message": "The requested waveform crosses a recording boundary; no truncated preview was made.",
                "excluded_count": excluded,
            }
    if not eligible:
        return {
            "message": "No complete waveform windows are available for this selection.",
            "included_count": 0,
            "excluded_count": excluded,
        }

    offsets = np.arange(-pre_samples, post_samples + 1, dtype=np.int64)
    traces: list[np.ndarray] = []
    mean = np.zeros(waveform_length, dtype=np.float64)
    m2 = np.zeros(waveform_length, dtype=np.float64)
    count = 0
    if mode in {"overlay", "overlay_mean"} and len(eligible) > max_display:
        # A fixed seed makes the display subset reproducible when the same
        # detection and controls are selected again.
        displayed_indices = np.sort(
            np.random.default_rng(0).choice(len(eligible), size=max_display, replace=False)
        )
    else:
        displayed_indices = np.arange(min(len(eligible), max_display)) if mode == "overlay" else np.arange(len(eligible))
    displayed = {int(index) for index in displayed_indices}
    displayed_centers = tuple(
        eligible[index] for index in sorted(displayed)
    )
    for eligible_index, (sample, _event_id) in enumerate(eligible):
        start = sample - pre_samples
        stop = sample + post_samples + 1
        reference = registration.reference(
            (channel_index,), SampleInterval(start=start, stop=stop)
        )
        source = data_store.resolve(reference).channels[0].samples
        values = np.asarray(source, dtype=np.float64)
        if values.shape != (waveform_length,):
            raise ValueError("The bounded waveform read returned an unexpected shape.")
        if eligible_index in displayed and mode in {"overlay", "overlay_mean", "selected", "segment"}:
            traces.append(np.array(values, copy=True))
        count += 1
        delta = values - mean
        mean += delta / count
        m2 += delta * (values - mean)
    return {
        "mode": mode,
        "channel_index": channel_index,
        "offsets_samples": offsets,
        "traces": tuple(traces),
        "mean": mean if mode in {"mean", "overlay_mean"} else None,
        "standard_deviation": np.sqrt(m2 / count) if mode in {"mean", "overlay_mean"} else None,
        "included_count": len(eligible),
        "displayed_count": len(traces) if traces else len(eligible),
        "displayed_sample_indices": tuple(sample for sample, _event_id in displayed_centers),
        "displayed_event_ids": tuple(event_id for _sample, event_id in displayed_centers),
        "excluded_count": excluded,
        "first_event_id": displayed_centers[0][1],
        "first_sample_index": displayed_centers[0][0],
        "message": "",
    }


def isi_preview(
    events: Sequence[dict[str, object]],
    *,
    channel_index: int,
    interval: SampleWindow | None,
    polarity_mode: str,
) -> tuple[tuple[str, np.ndarray], ...]:
    """Compute display-only, within-channel ISIs without touching saved results."""
    if polarity_mode not in {"separate", "combine"}:
        raise ValueError("polarity_mode must be 'separate' or 'combine'.")
    groups: dict[str, list[int]] = {}
    for event in events:
        if int(event["channel_index"]) != channel_index:
            continue
        sample = int(event["original_sample_index"])
        if interval is not None and not interval.start <= sample < interval.stop:
            continue
        polarity = "combined" if polarity_mode == "combine" else str(event.get("polarity") or "unknown")
        groups.setdefault(polarity, []).append(sample)
    return tuple(
        (group, np.diff(np.sort(np.asarray(samples, dtype=np.int64))))
        for group, samples in sorted(groups.items())
    )


def mua_preview(
    data_store: DatasetStore,
    registration: DatasetRegistration,
    *,
    channels: tuple[int, ...],
    interval: SampleWindow,
    sampling_rate_hz: float,
    stdmin: float,
    bandwidth_s: float,
    mode: str,
    num_points: int,
    maximum_points: int = 1400,
) -> tuple[dict[str, object], ...]:
    """Run the existing calcMUA primitive independently on bounded channels."""
    results: list[dict[str, object]] = []
    for channel_index in channels:
        reference = registration.reference(
            (channel_index,),
            SampleInterval(start=interval.start, stop=interval.stop),
        )
        values = data_store.resolve(reference).channels[0].samples
        result = calc_mua(
            values,
            sampling_rate_hz=sampling_rate_hz,
            stdmin=stdmin,
            mua_window_s=bandwidth_s,
            mode=mode,
            num_points=num_points,
        )
        signal = np.asarray(values, dtype=np.float64)
        trace = np.asarray(result.mua[:, 0], dtype=np.float64)
        display_indices = _minmax_indices(signal, maximum_points)
        results.append({
            "channel_index": channel_index,
            "sample_indices": interval.start + display_indices,
            "source_values": np.array(signal[display_indices], copy=True),
            "mua_values": np.array(trace[display_indices], copy=True),
            "event_count": int(result.spike_sample_indices[0].size),
        })
    return tuple(results)


def _minmax_indices(values: np.ndarray, maximum_points: int) -> np.ndarray:
    """Choose deterministic display-only extrema without changing analysis data."""
    if maximum_points <= 0:
        raise ValueError("maximum_points must be positive.")
    if values.size <= maximum_points:
        return np.arange(values.size, dtype=np.int64)
    bucket_size = max(1, (values.size + maximum_points - 1) // maximum_points)
    indices: list[int] = []
    for start in range(0, values.size, bucket_size):
        block = values[start : start + bucket_size]
        candidates = sorted({int(np.argmin(block)), int(np.argmax(block))})
        indices.extend(start + candidate for candidate in candidates)
    return np.asarray(indices, dtype=np.int64)
