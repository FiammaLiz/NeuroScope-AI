import numpy as np
import pytest

from neuroscope.analysis.contracts import SampleInterval
from neuroscope.data_access import DatasetAccessError, DatasetStore
from neuroscope.dataset_loading import PreparedDataset, prepare_dataset
from neuroscope.exploration import DatasetExploration, SampleWindow
from neuroscope.signal_sources import (
    SignalSourceError,
    SignalSourceRegistry,
    SignalSubplot,
)


def _prepared_signal(tmp_path, name, values, *, kind, rate, units, channel_axis=None):
    path = tmp_path / f"{name}.npy"
    np.save(path, np.asarray(values))
    prepared = prepare_dataset(
        path, confirm_channel_axis=lambda _shape: channel_axis
    )
    assert prepared is not None
    profile = prepared.profile.model_copy(
        update={
            "dataset_path": name,
            "metadata": prepared.profile.metadata.model_copy(
                update={
                    "signal_kind": kind,
                    "sampling_rate_hz": rate,
                    "units": units,
                }
            ),
            "confirmed_fields": [
                *prepared.profile.confirmed_fields,
                "signal_kind",
                "sampling_rate_hz",
                "units",
            ],
            "unknown_fields": [],
        }
    )
    return PreparedDataset(
        prepared.path,
        prepared.array,
        profile,
        DatasetExploration(prepared.array, profile),
    )


def test_registry_retains_independent_sources_metadata_and_bounded_access(tmp_path):
    data_store = DatasetStore()
    registry = SignalSourceRegistry(data_store)
    neural = _prepared_signal(
        tmp_path,
        "neural",
        np.arange(40, dtype=np.float64).reshape(2, 20),
        kind="raw_voltage",
        rate=30_000,
        units="uV",
        channel_axis=0,
    )
    audio = _prepared_signal(
        tmp_path,
        "audio",
        np.arange(50, dtype=np.float64),
        kind="audio",
        rate=44_100,
        units="arbitrary",
    )

    neural_source = registry.register(neural)
    audio_source = registry.register(audio)
    assert neural_source.source_id != audio_source.source_id
    assert registry.values() == (neural_source, audio_source)
    assert neural_source.channel_count == 2
    assert neural_source.sample_count == 20
    assert audio_source.channel_count == 1
    assert audio_source.sample_count == 50
    assert (
        neural_source.prepared.exploration.summary.metadata["sampling_rate_hz"].value
        == 30_000
    )
    assert (
        audio_source.prepared.exploration.summary.metadata["sampling_rate_hz"].value
        == 44_100
    )
    assert neural_source.prepared.profile.metadata.units == "uV"
    assert audio_source.prepared.profile.metadata.units == "arbitrary"

    reference = neural_source.registration.reference(
        (1,), SampleInterval(start=4, stop=9)
    )
    resolved = data_store.resolve(reference)
    np.testing.assert_array_equal(resolved.channels[0].samples, np.arange(20, 40)[4:9])
    assert resolved.channels[0].channel_index == 1


def test_subplot_channels_and_visibility_are_independent_from_source_lifetime(tmp_path):
    data_store = DatasetStore()
    registry = SignalSourceRegistry(data_store)
    prepared = _prepared_signal(
        tmp_path,
        "multichannel",
        np.arange(60, dtype=np.float64).reshape(3, 20),
        kind="raw_voltage",
        rate=30_000,
        units="uV",
        channel_axis=0,
    )
    source = registry.register(prepared)
    first = SignalSubplot.for_source(source, channel_index=0)
    second = SignalSubplot.for_source(source, channel_index=2)
    second.visible = False

    assert first.plot_id != second.plot_id
    assert first.source_id == second.source_id == source.source_id
    assert first.window == second.window == SampleWindow(0, 20)
    assert first.visible and not second.visible
    first.select_channel(1, source)
    assert first.channel_index == 1
    assert second.channel_index == 2

    reference = source.registration.reference(
        (2,), SampleInterval(start=0, stop=20)
    )
    np.testing.assert_array_equal(data_store.resolve(reference).channels[0].samples, np.arange(60).reshape(3, 20)[2])


def test_registry_rejects_duplicate_source_id_and_clears_stale_references(tmp_path):
    data_store = DatasetStore()
    registry = SignalSourceRegistry(data_store)
    prepared = _prepared_signal(
        tmp_path,
        "source",
        np.arange(10),
        kind="audio",
        rate=10_000,
        units="arbitrary",
    )
    source = registry.register(prepared)
    with pytest.raises(SignalSourceError, match="already registered"):
        registry.register(prepared)

    reference = source.registration.reference(
        (0,), SampleInterval(start=0, stop=5)
    )
    registry.clear()
    assert registry.values() == ()
    with pytest.raises(DatasetAccessError, match="stale dataset handle"):
        data_store.resolve(reference)


def test_subplot_rejects_channel_from_another_source_and_out_of_range_channel(tmp_path):
    registry = SignalSourceRegistry(DatasetStore())
    first = registry.register(_prepared_signal(
        tmp_path, "first", np.zeros((2, 10)), kind="lfp", rate=1000,
        units="uV", channel_axis=0,
    ))
    second = registry.register(_prepared_signal(
        tmp_path, "second", np.zeros(10), kind="audio", rate=44100,
        units="arbitrary",
    ))
    subplot = SignalSubplot.for_source(first)
    with pytest.raises(SignalSourceError, match="does not match"):
        subplot.select_channel(0, second)
    with pytest.raises(SignalSourceError, match="outside the source"):
        subplot.select_channel(2, first)
