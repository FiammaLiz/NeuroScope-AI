import numpy as np
import pytest

from neuroscope.audio_visualization import (
    EnvelopeConfig,
    SpectrogramConfig,
    compute_envelope,
    compute_spectrogram,
)


def test_spectrogram_finds_known_tone_and_keeps_sample_zero_relative_time():
    rate = 1_000.0
    samples = np.arange(1_500)
    signal = 2.0 * np.sin(2.0 * np.pi * 120.0 * samples / rate)
    config = SpectrogramConfig(
        window_unit="samples",
        window_size=250,
        overlap_percent=50,
        fft_length=1_000,
        maximum_frequency_hz=500,
    )

    result = compute_spectrogram(signal[200:1_200], rate, config, sample_start=200)

    peak_bin = int(np.argmax(result.values[:, 0]))
    assert result.frequencies_hz[peak_bin] == pytest.approx(120.0)
    assert result.values[peak_bin, 0] == pytest.approx(2.0, rel=0.02)
    assert result.times_s[0] == pytest.approx((200 + 125) / rate)
    assert result.window_samples == 250
    assert result.hop_samples == 125
    assert not result.values.flags.writeable


def test_spectrogram_validates_nyquist_and_fft_parameters():
    config = SpectrogramConfig(
        window_unit="samples", window_size=20, fft_length=64,
        minimum_frequency_hz=0, maximum_frequency_hz=500,
    )
    with pytest.raises(ValueError, match="Nyquist"):
        compute_spectrogram(np.ones(100), 800, config)
    with pytest.raises(ValueError, match="at least"):
        compute_spectrogram(
            np.ones(100), 1_000,
            SpectrogramConfig(window_unit="samples", window_size=20, fft_length=16),
        )
    with pytest.raises(ValueError, match="at least two samples"):
        compute_spectrogram(
            np.ones(10), 1_000,
            SpectrogramConfig(window_unit="samples", window_size=1),
        )


def test_power_representation_uses_one_sided_power_scaling():
    signal = np.sin(2 * np.pi * 120 * np.arange(1_000) / 1_000)
    common = {
        "window_unit": "samples",
        "window_size": 250,
        "overlap_percent": 0,
        "fft_length": 1_000,
        "minimum_frequency_hz": 119,
        "maximum_frequency_hz": 121,
    }
    magnitude = compute_spectrogram(signal, 1_000, SpectrogramConfig(**common))
    power = compute_spectrogram(
        signal, 1_000, SpectrogramConfig(**common, quantity="power")
    )
    peak_row = int(np.argmax(magnitude.values[:, 0]))
    assert power.values[peak_row, 0] == pytest.approx(
        magnitude.values[peak_row, 0] ** 2 / 2.0, rel=0.02
    )


def test_rms_envelope_is_centered_reflected_and_sample_aligned():
    result = compute_envelope(
        np.array([1.0, 2.0, 3.0]),
        1_000,
        EnvelopeConfig(method="rms", window_unit="samples", window_size=3),
        sample_start=50,
    )
    np.testing.assert_allclose(
        result.values,
        [np.sqrt(3), np.sqrt(14 / 3), np.sqrt(17 / 3)],
    )
    np.testing.assert_array_equal(result.sample_indices, [50, 51, 52])
    assert result.boundary_convention.startswith("reflected samples")


def test_envelope_allows_unknown_rate_for_sample_windows_only():
    result = compute_envelope(
        np.array([0.0, 1.0, 0.0, -1.0, 0.0]),
        None,
        EnvelopeConfig(method="rms", window_unit="samples", window_size=3),
    )
    assert result.sampling_rate_hz is None
    np.testing.assert_array_equal(result.sample_indices, np.arange(5))
    with pytest.raises(ValueError, match="confirmed sampling rate"):
        compute_envelope(
            np.ones(100), None,
            EnvelopeConfig(method="rms", window_unit="milliseconds", window_size=10),
        )


def test_hilbert_envelope_is_analytic_magnitude_and_does_not_smooth_implicitly():
    rate = 2_000.0
    time = np.arange(2_000) / rate
    signal = (1.0 + 0.25 * np.sin(2 * np.pi * 2 * time)) * np.sin(2 * np.pi * 100 * time)
    result = compute_envelope(
        signal, rate,
        EnvelopeConfig(method="hilbert", window_unit="samples", window_size=1),
    )
    np.testing.assert_allclose(result.values[200:-200], 1.0 + 0.25 * np.sin(2 * np.pi * 2 * time[200:-200]), atol=0.035)
    assert result.config.smoothing_samples == 0
    assert "edge transients retained" in result.boundary_convention


def test_spectrogram_rejects_invalid_signal_and_parameters():
    config = SpectrogramConfig()
    with pytest.raises(ValueError, match="one-dimensional"):
        compute_spectrogram(np.ones((4, 10)), 1_000, config)
    with pytest.raises(ValueError, match="finite"):
        compute_spectrogram(np.array([0.0, np.nan]), 1_000, config)
    with pytest.raises(ValueError, match="positive"):
        compute_spectrogram(np.array([0.0, 1.0]), float("inf"), config)
    with pytest.raises(ValueError):
        SpectrogramConfig(window_size=float("nan"))
