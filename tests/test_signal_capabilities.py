from neuroscope.analysis.isi_operation import register_isi_analysis
from neuroscope.analysis.mua_average_operation import register_mua_average
from neuroscope.analysis.mua_operation import register_calc_mua
from neuroscope.analysis.registry import OperationRegistry
from neuroscope.analysis.signed_peak_operation import register_signed_peak_detector
from neuroscope.analysis.spike_operation import register_negative_spike_detector
from neuroscope.analysis.waveform_operation import register_waveform_extraction
from neuroscope.exploration import MetadataStatus
from neuroscope.signal_capabilities import SignalCapabilityRegistry


def _registry():
    operations = OperationRegistry()
    register_negative_spike_detector(operations)
    register_signed_peak_detector(operations)
    register_waveform_extraction(operations)
    register_isi_analysis(operations)
    register_calc_mua(operations)
    register_mua_average(operations)
    return SignalCapabilityRegistry(operations.list_operations())


def test_capabilities_follow_confirmed_modality_and_registered_operations():
    registry = _registry()

    raw = registry.for_metadata("raw_voltage", MetadataStatus.CONFIRMED)
    assert raw.modality_is_confirmed
    assert raw.display_representations == ("trace",)
    assert {
        item.definition.operation_id for item in raw.operations
    } == {
        "neuroscope.spike.detect-negative",
        "neuroscope.spike.detect-signed-peaks",
        "neuroscope.spike.extract-waveforms",
        "neuroscope.spike.analyze-isi",
        "neuroscope.mua.calc-mua",
    }
    waveform = registry.operation_for("neuroscope.spike.extract-waveforms")
    assert waveform is not None
    assert waveform.source_modalities == ("raw_voltage",)
    assert waveform.compatible_input_artifacts == (
        "continuous-signal", "detector-event-collection"
    )


def test_inferred_and_unknown_modalities_are_not_treated_as_confirmed():
    registry = _registry()
    inferred = registry.for_metadata("raw_voltage", MetadataStatus.INFERRED)
    assert inferred.operations
    assert not inferred.modality_is_confirmed
    assert "inferred" in inferred.confirmation_message

    unknown = registry.for_metadata("raw_voltage", MetadataStatus.UNKNOWN)
    assert unknown.modality is None
    assert unknown.operations == ()
    assert unknown.display_representations == ("trace",)
    assert "unknown" in unknown.confirmation_message


def test_audio_and_lfp_expose_only_implemented_modality_specific_capabilities():
    registry = _registry()
    audio = registry.for_metadata("audio", MetadataStatus.CONFIRMED)
    assert audio.display_representations == (
        "trace", "oscillogram", "spectrogram", "envelope"
    )
    assert audio.operations == ()

    lfp = registry.for_metadata("lfp", MetadataStatus.CONFIRMED)
    assert lfp.display_representations == ("trace",)
    assert lfp.operations == ()


def test_operation_capability_is_absent_when_operation_is_not_registered():
    registry = SignalCapabilityRegistry(())
    raw = registry.for_metadata("raw_voltage", MetadataStatus.CONFIRMED)
    assert raw.display_representations == ("trace",)
    assert raw.operations == ()
    assert registry.operation_for("neuroscope.mua.calc-mua") is None


def test_operation_capability_preserves_metadata_and_event_prerequisites():
    registry = _registry()
    mua = registry.operation_for("neuroscope.mua.calc-mua")
    assert mua is not None
    assert "sampling_rate_hz" in mua.required_metadata
    assert "signal_kind" in mua.required_metadata

    isi = registry.operation_for("neuroscope.spike.analyze-isi")
    assert isi is not None
    assert "successful compatible detector event collection" in isi.prerequisites
    assert isi.compatible_input_artifacts == ("detector-event-collection",)

    average = registry.operation_for("neuroscope.mua.average-traces")
    assert average is not None
    assert average.source_modalities == ("mua",)
    assert average.compatible_input_artifacts == (
        "persistent-mua-trace-artifact",
    )
    assert "two or more explicitly selected compatible MUAtrace artifacts" in average.prerequisites
