from pathlib import Path

import numpy as np
import pytest

from neuroscope.analysis.contracts import SampleInterval
from neuroscope.data_access import DatasetStore
from neuroscope.domain import DatasetProfile
from neuroscope.exploration import DatasetExploration, SampleWindow
from neuroscope.ui.interactive_preview import isi_preview, mua_preview, waveform_preview
from neuroscope.ui.scientific_selection import ScientificSelectionState


def _registered(values: np.ndarray, *, channel_axis: int | None = None):
    profile = DatasetProfile.from_array(Path("interactive.npy"), values, channel_axis=channel_axis)
    store = DatasetStore()
    registration = store.register(DatasetExploration(values, profile))
    return store, registration


def test_shared_selection_validates_original_channel_and_sample_coordinates():
    state = ScientificSelectionState(
        dataset_id="dataset:test",
        channel_count=2,
        sample_count=20,
        active_channel_index=1,
        selected_channel_indices=(0, 1),
        cursor_sample_index=19,
        analysis_interval=SampleWindow(4, 12),
        viewport=SampleWindow(10, 20),
    )

    assert state.analysis_interval == SampleWindow(4, 12)
    assert state.viewport == SampleWindow(10, 20)
    with pytest.raises(ValueError, match="channel index"):
        ScientificSelectionState(dataset_id="d", channel_count=2, sample_count=20,
                                 selected_channel_indices=(2,))
    with pytest.raises(ValueError, match="outside the dataset"):
        ScientificSelectionState(dataset_id="d", channel_count=2, sample_count=20,
                                 analysis_interval=SampleWindow(19, 21))


def test_waveform_preview_selected_event_returns_exact_read_only_source_samples():
    values = np.arange(30, dtype=np.float64)
    before = values.copy()
    store, registration = _registered(values)
    calls = []
    original_resolve = store.resolve

    def track(reference):
        calls.append(reference)
        return original_resolve(reference)

    store.resolve = track
    result = waveform_preview(
        store, registration, channel_index=0, mode="selected",
        centers=((10, "evt-10"),), interval=None,
        pre_samples=2, post_samples=3, max_display=10,
    )

    assert calls[0].sample_interval == SampleInterval(start=8, stop=14)
    assert result["first_event_id"] == "evt-10"
    assert result["displayed_count"] == 1
    np.testing.assert_array_equal(result["traces"][0], values[8:14])
    np.testing.assert_array_equal(values, before)


def test_waveform_preview_excludes_boundary_windows_without_padding_or_truncation():
    store, registration = _registered(np.arange(12, dtype=np.float64))
    result = waveform_preview(
        store, registration, channel_index=0, mode="overlay",
        centers=((1, "left"), (6, "inside"), (11, "right")), interval=None,
        pre_samples=2, post_samples=2, max_display=10,
    )

    assert result["included_count"] == 1
    assert result["excluded_count"] == 2
    assert result["traces"][0].shape == (5,)
    np.testing.assert_array_equal(result["offsets_samples"], [-2, -1, 0, 1, 2])


def test_isi_preview_groups_by_channel_and_polarity_and_keeps_duplicate_intervals():
    events = [
        {"channel_index": 0, "original_sample_index": 10, "polarity": "negative"},
        {"channel_index": 0, "original_sample_index": 10, "polarity": "negative"},
        {"channel_index": 0, "original_sample_index": 17, "polarity": "negative"},
        {"channel_index": 0, "original_sample_index": 12, "polarity": "positive"},
        {"channel_index": 1, "original_sample_index": 14, "polarity": "negative"},
    ]

    separate = dict(isi_preview(events, channel_index=0, interval=None, polarity_mode="separate"))
    combined = dict(isi_preview(events, channel_index=0, interval=None, polarity_mode="combine"))

    np.testing.assert_array_equal(separate["negative"], [0, 7])
    np.testing.assert_array_equal(separate["positive"], [])
    np.testing.assert_array_equal(combined["combined"], [0, 2, 5])
    with pytest.raises(ValueError, match="polarity_mode"):
        isi_preview(events, channel_index=0, interval=None, polarity_mode="implicit")


def test_mua_preview_matches_existing_calc_mua_on_only_the_selected_window():
    from neuroscope.analysis.mua import calc_mua

    values = np.random.default_rng(123).normal(0.0, 0.2, (2, 100))
    values[0, 20] = -3.0
    values[1, 42] = -5.0
    before = values.copy()
    store, registration = _registered(values, channel_axis=0)
    calls = []
    original_resolve = store.resolve

    def track(reference):
        calls.append(reference)
        return original_resolve(reference)

    store.resolve = track
    interval = SampleWindow(30, 60)
    results = mua_preview(
        store, registration, channels=(1,), interval=interval,
        sampling_rate_hz=1000.0, stdmin=-2.0, bandwidth_s=0.005,
        mode="rel", num_points=10, maximum_points=8,
    )

    expected = calc_mua(
        values[1, 30:60], sampling_rate_hz=1000.0, stdmin=-2.0,
        mua_window_s=0.005, mode="rel", num_points=10,
    )
    assert len(calls) == 1
    assert calls[0].channels == (1,)
    assert calls[0].sample_interval == SampleInterval(start=30, stop=60)
    assert results[0]["channel_index"] == 1
    display_offsets = results[0]["sample_indices"] - interval.start
    np.testing.assert_allclose(
        results[0]["mua_values"], expected.mua[display_offsets, 0], equal_nan=True
    )
    np.testing.assert_array_equal(
        results[0]["source_values"], values[1, results[0]["sample_indices"]]
    )
    np.testing.assert_array_equal(values, before)


def test_mua_preview_minmax_reduction_is_display_only_and_bounded():
    values = np.zeros((1, 500), dtype=np.float64)
    values[0, 223] = 10.0
    values[0, 227] = -9.0
    store, registration = _registered(values, channel_axis=0)
    result = mua_preview(
        store, registration, channels=(0,), interval=SampleWindow(200, 400),
        sampling_rate_hz=1000.0, stdmin=-2.0, bandwidth_s=0.01,
        mode="rel", num_points=50, maximum_points=20,
    )[0]

    assert len(result["sample_indices"]) <= 40
    assert 223 in result["sample_indices"]
    assert 227 in result["sample_indices"]
    assert result["sample_indices"].min() >= 200
    assert result["sample_indices"].max() < 400
