"""Compact explicit setup for acoustic display representations."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..audio_visualization import EnvelopeConfig, SpectrogramConfig
from ..exploration import MetadataStatus
from ..signal_sources import SignalSource
from .context_help import ContextHelpButton


@dataclass(frozen=True, slots=True)
class AudioPlotChoice:
    """One explicitly selected display representation and its configuration."""

    source_id: str
    channel_index: int
    representation: str
    position: str
    sample_start: int
    sample_stop: int
    config: SpectrogramConfig | EnvelopeConfig | None = None
    associated_source_id: str | None = None


class AudioPlotDialog(QDialog):
    """Collect representation, channel, ordering, and transform display settings."""

    def __init__(self, source: SignalSource, candidates: tuple[SignalSource, ...], parent=None):
        super().__init__(parent)
        self.source = source
        self.candidates = candidates
        self.setWindowTitle("Add acoustic representations")
        self.setMinimumWidth(440)
        screen = QApplication.primaryScreen()
        available_height = screen.availableGeometry().height() if screen is not None else 800
        self.setMaximumHeight(max(360, int(available_height * 0.9)))
        self.resize(560, min(720, max(360, int(available_height * 0.82))))
        summary = source.prepared.exploration.summary
        rate = summary.metadata["sampling_rate_hz"]
        self.sampling_rate_hz = (
            float(rate.value)
            if rate.status is MetadataStatus.CONFIRMED and rate.value is not None
            else None
        )
        layout = QVBoxLayout(self)
        rate_label = (
            f"{self.sampling_rate_hz:g} Hz (confirmed)"
            if self.sampling_rate_hz is not None
            else f"{rate.value!r} ({rate.status.value}); seconds and Hz are unavailable"
        )
        layout.addWidget(QLabel(f"Source: {source.label}\nSampling rate: {rate_label}"))
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_content = QWidget(scroll)
        content_layout = QVBoxLayout(scroll_content)
        form = QFormLayout()
        content_layout.addLayout(form)
        self.channel_box = QSpinBox()
        self.channel_box.setRange(0, max(0, source.channel_count - 1))
        form.addRow(self._help_label("Audio channel", "Select the channel explicitly. Channel indices use the configured source orientation."), self.channel_box)
        self.position_box = QComboBox()
        self.position_box.addItem("Above existing plots", "top")
        self.position_box.addItem("Below existing plots", "bottom")
        self.position_box.setCurrentIndex(0)
        form.addRow("Position", self.position_box)
        self.sample_start = QSpinBox()
        self.sample_start.setRange(0, source.sample_count - 1)
        self.sample_stop = QSpinBox()
        self.sample_stop.setRange(1, source.sample_count)
        default_stop = min(source.sample_count, int(self.sampling_rate_hz * 10) if self.sampling_rate_hz else 300_000)
        self.sample_stop.setValue(max(1, default_stop))
        form.addRow(self._help_label("First source sample", "Original source sample index. This display interval is independent of other sources' time origins."), self.sample_start)
        form.addRow(self._help_label("Stop sample (exclusive)", "Half-open sample interval [start, stop). The stop sample is not included."), self.sample_stop)
        form.addRow(
            "Interval",
            QLabel(
                "Explicit source samples; initially limited to 10 seconds (or 300,000 samples when rate is unknown)."
            ),
        )

        representations = QGroupBox("Representations to add")
        reps = QVBoxLayout(representations)
        self.oscillogram_check = QCheckBox("Oscillogram (original amplitude)")
        self.oscillogram_check.setToolTip("Displays the unnormalized source values. Any min/max reduction is display-only.")
        self.oscillogram_check.setChecked(True)
        self.spectrogram_check = QCheckBox("Spectrogram")
        self.spectrogram_check.setToolTip("A short-time Fourier transform display; it does not filter or alter the source recording.")
        self.spectrogram_check.setChecked(self.sampling_rate_hz is not None)
        self.spectrogram_check.setEnabled(self.sampling_rate_hz is not None)
        self.envelope_check = QCheckBox("Amplitude envelope")
        self.envelope_check.setToolTip("Choose an imported envelope explicitly, or calculate sliding RMS or Hilbert magnitude for display.")
        self.envelope_check.setChecked(True)
        reps.addWidget(self.oscillogram_check)
        reps.addWidget(self.spectrogram_check)
        reps.addWidget(self.envelope_check)
        content_layout.addWidget(representations)

        spectral = QGroupBox("Spectrogram")
        spectral_form = QFormLayout(spectral)
        self.window_type = QComboBox()
        for item in ("hann", "hamming", "blackman", "boxcar"):
            self.window_type.addItem(item.title(), item)
        self.window_unit = QComboBox()
        self.window_unit.addItem("Milliseconds", "milliseconds")
        self.window_unit.addItem("Samples", "samples")
        self.window_unit.setEnabled(self.sampling_rate_hz is not None)
        self.window_size = QDoubleSpinBox()
        self.window_size.setDecimals(3)
        self.window_size.setRange(0.001, 10_000_000)
        self.window_size.setValue(25.0 if self.sampling_rate_hz is not None else 512.0)
        self.window_overlap = QDoubleSpinBox()
        self.window_overlap.setRange(0.0, 99.9)
        self.window_overlap.setSuffix(" %")
        self.window_overlap.setValue(75.0)
        self.fft_length = QSpinBox()
        self.fft_length.setRange(0, 1_048_576)
        self.fft_length.setSpecialValueText("Automatic")
        self.frequency_min = QDoubleSpinBox()
        self.frequency_min.setRange(0.0, self.sampling_rate_hz / 2 if self.sampling_rate_hz else 1e9)
        self.frequency_max = QDoubleSpinBox()
        self.frequency_max.setRange(0.001, self.sampling_rate_hz / 2 if self.sampling_rate_hz else 1e9)
        self.frequency_max.setValue(self.sampling_rate_hz / 2 if self.sampling_rate_hz else 0.001)
        self.quantity = QComboBox()
        self.quantity.addItem("Magnitude", "magnitude")
        self.quantity.addItem("Power", "power")
        self.scale = QComboBox()
        self.scale.addItem("Linear", "linear")
        self.scale.addItem("Logarithmic, relative to unit value", "logarithmic")
        for label, widget, explanation in (
            ("Window", self.window_type, "The window weights each complete STFT frame. No frame padding is applied."),
            ("Duration", self.window_size, "Frame duration is rounded to the nearest sample, with half-sample ties upward."),
            ("Duration units", self.window_unit, "Milliseconds require a confirmed sampling rate. Samples preserve index-based settings."),
            ("Overlap", self.window_overlap, "Adjacent complete frames overlap by this percentage; at least one new sample is required per hop."),
            ("FFT length", self.fft_length, "Automatic uses the next power of two at least as long as the window. Explicit FFT length cannot be shorter than the window."),
            ("Minimum frequency (Hz)", self.frequency_min, "Lower displayed frequency. The interval must remain below or at Nyquist."),
            ("Maximum frequency (Hz)", self.frequency_max, "Upper displayed frequency; values above Nyquist are rejected."),
            ("Quantity", self.quantity, "Magnitude is one-sided amplitude; power is one-sided squared FFT magnitude. Neither is calibrated sound pressure level."),
            ("Scale", self.scale, "Log magnitude is 20 log10 and log power is 10 log10, both relative to a unit value."),
        ):
            spectral_form.addRow(self._help_label(label, explanation), widget)
        content_layout.addWidget(spectral)

        envelope = QGroupBox("Amplitude envelope")
        envelope_form = QFormLayout(envelope)
        self.envelope_method = QComboBox()
        self.envelope_method.addItem("Sliding RMS", "rms")
        self.envelope_method.addItem("Hilbert magnitude", "hilbert")
        self.imported_envelope_box = QComboBox()
        self.imported_envelopes = tuple(
            item
            for item in candidates
            if item.profile.metadata.signal_kind == "acoustic_envelope"
            and "signal_kind" in item.profile.confirmed_fields
        )
        self.imported_envelope_box.addItem("No imported envelope", None)
        for item in self.imported_envelopes:
            self.imported_envelope_box.addItem(item.label, item.source_id)
        if self.imported_envelopes:
            self.envelope_method.addItem("Imported envelope", "imported")
        self.imported_channel_box = QComboBox()
        self.imported_envelope_box.currentIndexChanged.connect(self._populate_imported_channels)
        self.envelope_window_unit = QComboBox()
        self.envelope_window_unit.addItem("Milliseconds", "milliseconds")
        self.envelope_window_unit.addItem("Samples", "samples")
        if self.sampling_rate_hz is None:
            self.envelope_window_unit.setCurrentIndex(1)
        self.envelope_window_size = QDoubleSpinBox()
        self.envelope_window_size.setRange(0.001, 10_000_000)
        self.envelope_window_size.setDecimals(3)
        self.envelope_window_size.setValue(10.0 if self.sampling_rate_hz is not None else 101.0)
        self.hilbert_smoothing = QSpinBox()
        self.hilbert_smoothing.setRange(0, 1_000_001)
        self.hilbert_smoothing.setValue(0)
        for label, widget, explanation in (
            ("Method", self.envelope_method, "RMS is a centered sliding root-mean-square envelope. Hilbert magnitude is the magnitude of the analytic signal; its interval edge effects are retained."),
            ("Imported envelope (explicit association)", self.imported_envelope_box, "Choose an existing acoustic-envelope source explicitly. It retains its own sampling rate, units, values, and time coordinates."),
            ("Imported envelope channel", self.imported_channel_box, "Select the imported source channel independently; channel correspondence is not inferred."),
            ("Window units", self.envelope_window_unit, "Milliseconds require confirmed audio sampling rate. Samples remain valid when the rate is unknown."),
            ("Window size", self.envelope_window_size, "RMS uses a centered odd sample window; an even resolved count is increased by one sample. Reflected samples handle its boundaries."),
            ("Hilbert smoothing (samples; odd or zero)", self.hilbert_smoothing, "Optional centered reflected moving-average smoothing for Hilbert magnitude. Zero means no smoothing."),
        ):
            envelope_form.addRow(self._help_label(label, explanation), widget)
        self.imported_envelope_box.setEnabled(bool(self.imported_envelopes))
        content_layout.addWidget(envelope)
        content_layout.addStretch(1)
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)

        self.envelope_method.currentIndexChanged.connect(self._update_envelope_controls)
        self.envelope_check.toggled.connect(self._update_envelope_controls)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._populate_imported_channels()
        self._update_envelope_controls()

    def _help_label(self, label: str, explanation: str) -> QWidget:
        container = QWidget(self)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label, container))
        layout.addWidget(ContextHelpButton(label, explanation, container))
        layout.addStretch(1)
        return container

    def _populate_imported_channels(self) -> None:
        source_id = self.imported_envelope_box.currentData()
        source = next((item for item in self.imported_envelopes if item.source_id == source_id), None)
        self.imported_channel_box.clear()
        if source is not None:
            for channel in range(source.channel_count):
                self.imported_channel_box.addItem(f"Channel {channel}", channel)

    def _update_envelope_controls(self) -> None:
        enabled = self.envelope_check.isChecked()
        imported = self.envelope_method.currentData() == "imported"
        self.imported_envelope_box.setVisible(imported)
        self.imported_channel_box.setVisible(imported)
        is_rms = self.envelope_method.currentData() == "rms"
        self.envelope_window_unit.setEnabled(enabled and not imported and is_rms)
        self.envelope_window_size.setEnabled(enabled and not imported and is_rms)
        self.hilbert_smoothing.setEnabled(
            enabled and not imported and self.envelope_method.currentData() == "hilbert"
        )

    def choices(self) -> tuple[AudioPlotChoice, ...]:
        position = str(self.position_box.currentData())
        channel = self.channel_box.value()
        start = self.sample_start.value()
        stop = self.sample_stop.value()
        if stop <= start:
            raise ValueError("The selected sample interval must be nonempty.")
        result: list[AudioPlotChoice] = []
        if self.oscillogram_check.isChecked():
            result.append(AudioPlotChoice(self.source.source_id, channel, "oscillogram", position, start, stop))
        if self.spectrogram_check.isChecked():
            fft_length = self.fft_length.value() or None
            config = SpectrogramConfig(
                window_type=self.window_type.currentData(),
                window_unit=self.window_unit.currentData(),
                window_size=self.window_size.value(),
                overlap_percent=self.window_overlap.value(),
                fft_length=fft_length,
                minimum_frequency_hz=self.frequency_min.value(),
                maximum_frequency_hz=self.frequency_max.value(),
                quantity=self.quantity.currentData(),
                scale=self.scale.currentData(),
            )
            result.append(AudioPlotChoice(self.source.source_id, channel, "spectrogram", position, start, stop, config))
        if self.envelope_check.isChecked():
            if self.envelope_method.currentData() == "imported":
                source_id = self.imported_envelope_box.currentData()
                if source_id is None:
                    raise ValueError(
                        "Select an imported envelope source, or choose a calculated envelope method."
                    )
                envelope_source = next(item for item in self.imported_envelopes if item.source_id == source_id)
                envelope_channel = self.imported_channel_box.currentData()
                if envelope_channel is None:
                    raise ValueError("Select a channel from the imported envelope source.")
                envelope_rate_entry = envelope_source.prepared.exploration.summary.metadata[
                    "sampling_rate_hz"
                ]
                envelope_rate = (
                    float(envelope_rate_entry.value)
                    if envelope_rate_entry.status is MetadataStatus.CONFIRMED
                    and envelope_rate_entry.value is not None
                    else None
                )
                envelope_stop = min(
                    envelope_source.sample_count,
                    int(envelope_rate * 10) if envelope_rate is not None else 300_000,
                )
                result.append(
                    AudioPlotChoice(
                        envelope_source.source_id,
                        int(envelope_channel),
                        "imported_envelope",
                        position,
                        0,
                        max(1, envelope_stop),
                        associated_source_id=self.source.source_id,
                    )
                )
            else:
                config = EnvelopeConfig(
                    method=self.envelope_method.currentData(),
                    window_unit=self.envelope_window_unit.currentData(),
                    window_size=self.envelope_window_size.value(),
                    smoothing_samples=self.hilbert_smoothing.value(),
                )
                result.append(AudioPlotChoice(self.source.source_id, channel, "envelope", position, start, stop, config))
        if not result:
            raise ValueError("Select at least one representation to add.")
        return tuple(result)
