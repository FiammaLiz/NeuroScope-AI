"""Compact, explicit configuration for a non-destructive signal filter."""

from __future__ import annotations

import math
from collections.abc import Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import sosfreqz

from ..analysis.filtering import (
    SignalFilterParameters,
    design_sos,
    scipy_default_sos_padlen,
)
from ..exploration import MetadataStatus, SampleWindow
from ..mat_setup import SIGNAL_TYPES
from ..signal_sources import SignalSource
from .channel_selection import ChannelSelectionWidget

MetadataUpdate = Callable[[str, object], None]
_DISCRETE_SIGNAL_KINDS = frozenset(
    {"spike_times", "event_ids", "events", "timestamps", "event_timestamps"}
)


class FilterConfigurationDialog(QDialog):
    """Gather filter settings and resolve only the metadata it actually needs."""

    def __init__(
        self,
        source: SignalSource,
        *,
        default_channels: tuple[int, ...] = (),
        default_interval: SampleWindow | None = None,
        metadata_update: MetadataUpdate | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self._metadata_update = metadata_update
        self._workspace_interval = default_interval
        self.setWindowTitle("Configure digital filter")
        self.resize(720, 760)
        self.setMinimumWidth(620)

        layout = QVBoxLayout(self)
        description = QLabel(
            "Filtering writes a separate derived signal. The source remains unchanged. "
            "No missing samples are repaired and no frequency or unit is inferred."
        )
        description.setWordWrap(True)
        layout.addWidget(description)

        metadata_group = QGroupBox("Required signal metadata")
        metadata_layout = QFormLayout(metadata_group)
        self.signal_kind_box = QComboBox()
        self.signal_kind_box.setEditable(True)
        self.signal_kind_box.addItem("Select or enter signal type…", None)
        for label, value in SIGNAL_TYPES.items():
            self.signal_kind_box.addItem(label, value or None)
        kind_value = source.profile.metadata.signal_kind
        matching_index = self.signal_kind_box.findData(kind_value)
        if matching_index >= 0 and kind_value is not None:
            self.signal_kind_box.setCurrentIndex(matching_index)
        elif kind_value:
            self.signal_kind_box.addItem(kind_value, kind_value)
            self.signal_kind_box.setCurrentIndex(self.signal_kind_box.count() - 1)
        self.confirm_signal_kind_button = QPushButton("Edit / confirm")
        kind_row = QHBoxLayout()
        kind_row.addWidget(self.signal_kind_box, 1)
        kind_row.addWidget(self.confirm_signal_kind_button)
        self.signal_kind_status = QLabel()
        self.signal_kind_status.setWordWrap(True)
        kind_container = QWidget()
        kind_layout = QVBoxLayout(kind_container)
        kind_layout.setContentsMargins(0, 0, 0, 0)
        kind_layout.addLayout(kind_row)
        kind_layout.addWidget(self.signal_kind_status)
        metadata_layout.addRow("Signal type", kind_container)

        self.sampling_rate_edit = QLineEdit()
        self.sampling_rate_edit.setPlaceholderText("Sampling rate in Hz")
        current_rate = source.profile.metadata.sampling_rate_hz
        if current_rate is not None:
            self.sampling_rate_edit.setText(f"{current_rate:g}")
        self.confirm_sampling_rate_button = QPushButton("Edit / confirm")
        rate_row = QHBoxLayout()
        rate_row.addWidget(self.sampling_rate_edit, 1)
        rate_row.addWidget(QLabel("Hz"))
        rate_row.addWidget(self.confirm_sampling_rate_button)
        self.sampling_rate_status = QLabel()
        self.sampling_rate_status.setWordWrap(True)
        rate_container = QWidget()
        rate_layout = QVBoxLayout(rate_container)
        rate_layout.setContentsMargins(0, 0, 0, 0)
        rate_layout.addLayout(rate_row)
        rate_layout.addWidget(self.sampling_rate_status)
        metadata_layout.addRow("Sampling rate", rate_container)
        self.metadata_status = QLabel()
        self.metadata_status.setWordWrap(True)
        metadata_layout.addRow(self.metadata_status)
        layout.addWidget(metadata_group)
        self.confirm_signal_kind_button.clicked.connect(self._confirm_signal_kind)
        self.confirm_sampling_rate_button.clicked.connect(self._confirm_sampling_rate)

        chosen_channels = default_channels or (0,)
        self.channel_selection = ChannelSelectionWidget(
            source.channel_count,
            selected_channels=chosen_channels,
            title="Channels to filter (zero-based original channel identifiers)",
            parent=self,
        )
        self.channel_list = self.channel_selection.list_widget
        layout.addWidget(self.channel_selection)

        interval_group = QGroupBox("Analysis interval")
        interval_layout = QVBoxLayout(interval_group)
        interval_mode_row = QHBoxLayout()
        interval_mode_row.addWidget(QLabel("Use"))
        self.interval_mode_box = QComboBox()
        self.interval_mode_box.addItem("Entire recording", "entire")
        self._current_interval_index: int | None = None
        if default_interval is not None:
            self._current_interval_index = self.interval_mode_box.count()
            self.interval_mode_box.addItem("Current workspace interval", "current")
            self.interval_mode_box.setCurrentIndex(self._current_interval_index)
        self.interval_mode_box.addItem("Custom interval", "custom")
        interval_mode_row.addWidget(self.interval_mode_box, 1)
        interval_layout.addLayout(interval_mode_row)

        custom_row = QHBoxLayout()
        self.interval_units_box = QComboBox()
        self.interval_units_box.addItem("Samples", "samples")
        self.interval_units_box.addItem("Seconds from source sample 0", "seconds")
        custom_row.addWidget(QLabel("Custom boundaries"))
        custom_row.addWidget(self.interval_units_box)
        self.start_edit = QLineEdit()
        self.stop_edit = QLineEdit()
        self.start_edit.setPlaceholderText("Start inclusive")
        self.stop_edit.setPlaceholderText("Stop exclusive")
        self.start_edit.setToolTip("Start boundary is included in the selected interval.")
        self.stop_edit.setToolTip("Stop boundary is excluded from the selected interval.")
        custom_row.addWidget(self.start_edit, 1)
        custom_row.addWidget(QLabel("to"))
        custom_row.addWidget(self.stop_edit, 1)
        interval_layout.addLayout(custom_row)
        self.interval_help = QLabel(
            "Sample intervals use [start, stop): start is included and stop is excluded. "
            "Selections are source-local; derived-source offsets remain in provenance."
        )
        self.interval_help.setWordWrap(True)
        interval_layout.addWidget(self.interval_help)
        layout.addWidget(interval_group)

        self.sampling_summary = QLabel()
        self.sampling_summary.setWordWrap(True)
        layout.addWidget(self.sampling_summary)

        form = QFormLayout()
        self.form = form
        self.filter_type_box = QComboBox()
        self.filter_type_box.addItem("Select filter type…", None)
        for label, value in (
            ("High-pass", "highpass"),
            ("Low-pass", "lowpass"),
            ("Band-pass", "bandpass"),
            ("Notch", "notch"),
        ):
            self.filter_type_box.addItem(label, value)
        form.addRow("Filter type", self.filter_type_box)

        self.cutoff_edit = QLineEdit()
        self.cutoff_edit.setPlaceholderText("Required cutoff in Hz")
        form.addRow("Cutoff (Hz)", self.cutoff_edit)
        self.low_cutoff_edit = QLineEdit()
        self.low_cutoff_edit.setPlaceholderText("Required low cutoff in Hz")
        form.addRow("Low cutoff (Hz)", self.low_cutoff_edit)
        self.high_cutoff_edit = QLineEdit()
        self.high_cutoff_edit.setPlaceholderText("Required high cutoff in Hz")
        form.addRow("High cutoff (Hz)", self.high_cutoff_edit)
        self.order_edit = QLineEdit()
        self.order_edit.setPlaceholderText("Required integer, 1–20")
        form.addRow("Butterworth order", self.order_edit)
        self.notch_frequency_edit = QLineEdit()
        self.notch_frequency_edit.setPlaceholderText("Required frequency in Hz")
        form.addRow("Notch frequency (Hz)", self.notch_frequency_edit)
        self.quality_edit = QLineEdit()
        self.quality_edit.setPlaceholderText("Required Q factor")
        form.addRow("Notch quality factor", self.quality_edit)

        self.mode_box = QComboBox()
        self.mode_box.addItem("Select execution mode…", None)
        self.mode_box.addItem("Causal (one pass)", "causal")
        self.mode_box.addItem("Zero-phase (forward + backward)", "zero_phase")
        form.addRow("Mode", self.mode_box)
        layout.addLayout(form)

        self.help_label = QLabel(
            "High-pass, low-pass and band-pass filters use SciPy Butterworth SOS. "
            "Notch uses SciPy iirnotch. Zero-phase mode uses odd padding and requires "
            "a signal longer than SciPy's default pad length."
        )
        self.help_label.setWordWrap(True)
        layout.addWidget(self.help_label)
        self.preview_check = QCheckBox("Show frequency-response preview")
        self.preview_check.toggled.connect(self._update_response_preview)
        layout.addWidget(self.preview_check)
        self.response_figure = Figure(figsize=(5, 1.8))
        self.response_canvas = FigureCanvasQTAgg(self.response_figure)
        self.response_canvas.setVisible(False)
        layout.addWidget(self.response_canvas)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.run_button = self.buttons.addButton("Run filter", QDialogButtonBox.AcceptRole)
        self.run_button.clicked.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.interval_mode_box.currentIndexChanged.connect(self._refresh_interval_controls)
        self._last_interval_unit = self.interval_units_box.currentData()
        self.interval_units_box.currentIndexChanged.connect(self._on_interval_units_changed)
        self.filter_type_box.currentIndexChanged.connect(self._update_frequency_fields)
        self.channel_list.itemChanged.connect(self._refresh_run_state)
        for edit in (
            self.start_edit,
            self.stop_edit,
            self.cutoff_edit,
            self.low_cutoff_edit,
            self.high_cutoff_edit,
            self.order_edit,
            self.notch_frequency_edit,
            self.quality_edit,
        ):
            edit.textChanged.connect(self._refresh_run_state)
            edit.textChanged.connect(self._preview_parameters_changed)
        self.mode_box.currentIndexChanged.connect(self._refresh_run_state)
        self._refresh_metadata_state()
        self._refresh_interval_controls()
        self._update_frequency_fields()

    @property
    def sampling_rate_hz(self) -> float | None:
        entry = self.source.profile.metadata.sampling_rate_hz
        if (
            entry is not None
            and "sampling_rate_hz" in self.source.profile.confirmed_fields
        ):
            return float(entry)
        return None

    @property
    def signal_kind(self) -> str | None:
        return self.source.profile.metadata.signal_kind

    @property
    def signal_kind_confirmed(self) -> bool:
        return "signal_kind" in self.source.profile.confirmed_fields

    def _origin_text(self, field: str, status: MetadataStatus) -> str:
        return self.source.profile.metadata_provenance.get(
            field,
            "researcher-confirmed value" if status is MetadataStatus.CONFIRMED
            else "inferred; origin not recorded" if status is MetadataStatus.INFERRED
            else "no value recorded",
        )

    def _refresh_metadata_state(self) -> None:
        profile = self.source.profile
        kind = profile.metadata.signal_kind
        kind_status = (
            MetadataStatus.CONFIRMED if "signal_kind" in profile.confirmed_fields
            else MetadataStatus.INFERRED if "signal_kind" in profile.inferred_fields
            else MetadataStatus.UNKNOWN
        )
        rate = profile.metadata.sampling_rate_hz
        rate_status = (
            MetadataStatus.CONFIRMED if "sampling_rate_hz" in profile.confirmed_fields
            else MetadataStatus.INFERRED if "sampling_rate_hz" in profile.inferred_fields
            else MetadataStatus.UNKNOWN
        )
        self.signal_kind_status.setText(
            f"Current value: {kind or 'unknown'} [{kind_status.value}; "
            f"{self._origin_text('signal_kind', kind_status)}]"
        )
        self.sampling_rate_status.setText(
            f"Current value: {rate:g} Hz [{rate_status.value}; "
            f"{self._origin_text('sampling_rate_hz', rate_status)}]"
            if rate is not None
            else f"Current value: unknown [{rate_status.value}]"
        )
        if kind_status is not MetadataStatus.CONFIRMED or not kind:
            kind_message = "Signal type must be confirmed for continuous digital filtering."
        elif self._is_discrete_kind(kind):
            kind_message = f"{kind!r} is a discrete event representation and cannot be filtered as a continuous signal."
        else:
            kind_message = f"Confirmed signal type: {kind}."
        if rate_status is not MetadataStatus.CONFIRMED or rate is None:
            rate_message = "A confirmed, finite sampling rate in Hz is required."
        else:
            rate_message = f"Confirmed sampling rate: {rate:g} Hz."
        self.metadata_status.setText(f"{kind_message} {rate_message}")
        self.metadata_status.setStyleSheet(
            "color: #a34b00;"
            if kind_status is not MetadataStatus.CONFIRMED
            or rate_status is not MetadataStatus.CONFIRMED
            or not kind
            or self._is_discrete_kind(kind)
            else ""
        )
        rate_value = self.sampling_rate_hz
        self.sampling_summary.setText(
            f"Source sampling rate: {rate_value:g} Hz · Nyquist: {rate_value / 2:g} Hz · "
            f"source-local samples: {self.source.sample_count}"
            if rate_value is not None
            else "Sampling rate is not confirmed. Custom intervals remain in samples; frequency validation is unavailable."
        )
        seconds_index = self.interval_units_box.findData("seconds")
        if seconds_index >= 0:
            self.interval_units_box.model().item(seconds_index).setEnabled(rate_value is not None)
            if rate_value is None and self.interval_units_box.currentData() == "seconds":
                self.interval_units_box.setCurrentIndex(self.interval_units_box.findData("samples"))
        self._refresh_run_state()

    @staticmethod
    def _is_discrete_kind(kind: str) -> bool:
        normalized = kind.casefold().replace("-", "_").replace(" ", "_")
        return normalized in _DISCRETE_SIGNAL_KINDS or "timestamp" in normalized or normalized.endswith("_events")

    def _persist_metadata(self, field: str, value: object) -> None:
        if self._metadata_update is not None:
            self._metadata_update(field, value)
            return
        profile = self.source.profile
        metadata = profile.metadata.model_copy(update={field: value})
        confirmed = list(dict.fromkeys([*profile.confirmed_fields, field]))
        inferred = [name for name in profile.inferred_fields if name != field]
        unknown = [name for name in profile.unknown_fields if name != field]
        provenance = dict(profile.metadata_provenance)
        provenance[field] = "researcher-entered or explicitly confirmed in filter configuration"
        self.source.prepared.exploration.update_profile(
            profile.model_copy(
                update={
                    "metadata": metadata,
                    "confirmed_fields": confirmed,
                    "inferred_fields": inferred,
                    "unknown_fields": unknown,
                    "metadata_provenance": provenance,
                }
            )
        )

    def _confirm_signal_kind(self) -> None:
        label = self.signal_kind_box.currentText().strip()
        selected = self.signal_kind_box.currentData()
        value = selected if selected is not None else SIGNAL_TYPES.get(label, label)
        if not isinstance(value, str) or not value.strip():
            self.status_label.setText("Select or enter a non-empty signal type.")
            return
        try:
            self._persist_metadata("signal_kind", value.strip())
        except (OSError, TypeError, ValueError) as exc:
            self.status_label.setText(f"Signal type was not saved: {exc}")
            return
        self._refresh_metadata_state()

    def _confirm_sampling_rate(self) -> None:
        try:
            value = float(self.sampling_rate_edit.text().strip())
            if not math.isfinite(value) or value <= 0:
                raise ValueError
        except (TypeError, ValueError):
            self.status_label.setText("Enter a finite sampling rate greater than zero Hz.")
            return
        try:
            self._persist_metadata("sampling_rate_hz", value)
        except (OSError, TypeError, ValueError) as exc:
            self.status_label.setText(f"Sampling rate was not saved: {exc}")
            return
        self._refresh_metadata_state()

    def selected_channels(self) -> tuple[int, ...]:
        return self.channel_selection.selected_channels()

    def selected_interval(self) -> SampleWindow:
        mode = self.interval_mode_box.currentData()
        if mode == "entire":
            return SampleWindow(0, self.source.sample_count)
        if mode == "current":
            if self._workspace_interval is None:
                raise ValueError("The current workspace interval is unavailable.")
            return self._workspace_interval
        try:
            start_value = float(self.start_edit.text().strip())
            stop_value = float(self.stop_edit.text().strip())
        except ValueError as exc:
            raise ValueError("Enter numeric custom interval boundaries.") from exc
        if not math.isfinite(start_value) or not math.isfinite(stop_value):
            raise ValueError("Custom interval boundaries must be finite.")
        if self.interval_units_box.currentData() == "seconds":
            rate = self.sampling_rate_hz
            if rate is None:
                raise ValueError("Custom intervals in seconds require a confirmed sampling rate.")
            if start_value < 0 or stop_value <= start_value:
                raise ValueError("Enter a non-empty non-negative half-open time interval.")
            duration = self.source.sample_count / rate
            tolerance = max(1.0, duration) * 1e-12
            if stop_value > duration + tolerance:
                raise ValueError("The custom interval exceeds the source duration.")
            start = math.floor(start_value * rate)
            stop = min(self.source.sample_count, math.ceil(stop_value * rate))
        else:
            if not start_value.is_integer() or not stop_value.is_integer():
                raise ValueError("Sample boundaries must be integer values.")
            start, stop = int(start_value), int(stop_value)
        window = SampleWindow(start, stop)
        if window.stop > self.source.sample_count:
            raise ValueError("The selected sample interval exceeds the source length.")
        return window

    def parameters(self) -> SignalFilterParameters:
        filter_type = self.filter_type_box.currentData()
        mode = self.mode_box.currentData()
        if filter_type is None or mode is None:
            raise ValueError("Select a filter type and causal or zero-phase mode.")

        def optional_float(edit: QLineEdit) -> float | None:
            return float(edit.text()) if edit.text().strip() else None

        order = int(self.order_edit.text()) if self.order_edit.text().strip() else None
        if filter_type in {"highpass", "lowpass"}:
            return SignalFilterParameters(
                filter_type=filter_type,
                mode=mode,
                cutoff_hz=optional_float(self.cutoff_edit),
                order=order,
            )
        if filter_type == "bandpass":
            return SignalFilterParameters(
                filter_type=filter_type,
                mode=mode,
                low_cutoff_hz=optional_float(self.low_cutoff_edit),
                high_cutoff_hz=optional_float(self.high_cutoff_edit),
                order=order,
            )
        return SignalFilterParameters(
            filter_type=filter_type,
            mode=mode,
            notch_frequency_hz=optional_float(self.notch_frequency_edit),
            quality_factor=optional_float(self.quality_edit),
        )

    def _refresh_interval_controls(self, *_args) -> None:
        custom = self.interval_mode_box.currentData() == "custom"
        self.interval_units_box.setEnabled(custom)
        self.start_edit.setReadOnly(not custom)
        self.stop_edit.setReadOnly(not custom)
        if not custom:
            try:
                selected = self.selected_interval()
                self.start_edit.setText(str(selected.start))
                self.stop_edit.setText(str(selected.stop))
            except ValueError:
                pass
        elif not self.start_edit.text() and not self.stop_edit.text():
            self.start_edit.setText("0")
            self.stop_edit.setText(str(self.source.sample_count))
        self._refresh_run_state()

    def _on_interval_units_changed(self, *_args) -> None:
        current_unit = self.interval_units_box.currentData()
        if (
            self.interval_mode_box.currentData() == "custom"
            and current_unit != self._last_interval_unit
        ):
            try:
                start = float(self.start_edit.text().strip())
                stop = float(self.stop_edit.text().strip())
                rate = self.sampling_rate_hz
                if rate is not None and math.isfinite(start) and math.isfinite(stop):
                    if self._last_interval_unit == "samples" and current_unit == "seconds":
                        start, stop = start / rate, stop / rate
                        self.start_edit.setText(f"{start:.12g}")
                        self.stop_edit.setText(f"{stop:.12g}")
                    elif self._last_interval_unit == "seconds" and current_unit == "samples":
                        start = math.floor(start * rate)
                        stop = math.ceil(stop * rate)
                        self.start_edit.setText(str(start))
                        self.stop_edit.setText(str(stop))
            except ValueError:
                pass
        self._last_interval_unit = current_unit
        self._refresh_interval_controls()

    def _refresh_run_state(self, *_args) -> None:
        if not self.signal_kind_confirmed or not self.signal_kind:
            self.run_button.setEnabled(False)
            self.status_label.setText("Confirm a signal type to enable filtering.")
            return
        if self._is_discrete_kind(self.signal_kind):
            self.run_button.setEnabled(False)
            self.status_label.setText(
                "Discrete event data cannot be filtered as continuous signal samples. Correct the signal type only if the source is actually continuous."
            )
            return
        if self.sampling_rate_hz is None:
            self.run_button.setEnabled(False)
            self.status_label.setText("Confirm a finite sampling rate in Hz to enable filtering.")
            return
        try:
            if not self.selected_channels():
                raise ValueError("Select at least one channel.")
            interval = self.selected_interval()
            parameters = self.parameters()
            sos = design_sos(parameters, self.sampling_rate_hz)
            if parameters.mode == "zero_phase":
                padlen = scipy_default_sos_padlen(sos)
                count = interval.stop - interval.start
                if count <= padlen:
                    raise ValueError(
                        f"Zero-phase filtering requires more than {padlen} samples; "
                        f"the selected interval contains {count}."
                    )
        except (TypeError, ValueError, OverflowError) as exc:
            self.run_button.setEnabled(False)
            self.status_label.setText(str(exc))
            return
        self.run_button.setEnabled(True)
        self.status_label.setText("Ready: validated settings will run directly on the selected source interval.")

    def accept(self) -> None:
        self._refresh_run_state()
        if not self.run_button.isEnabled():
            return
        super().accept()

    def _update_frequency_fields(self, *_args) -> None:
        kind = self.filter_type_box.currentData()
        self.form.setRowVisible(self.cutoff_edit, kind in {"highpass", "lowpass"})
        self.form.setRowVisible(self.low_cutoff_edit, kind == "bandpass")
        self.form.setRowVisible(self.high_cutoff_edit, kind == "bandpass")
        self.form.setRowVisible(self.order_edit, kind in {"highpass", "lowpass", "bandpass"})
        self.form.setRowVisible(self.notch_frequency_edit, kind == "notch")
        self.form.setRowVisible(self.quality_edit, kind == "notch")
        self._refresh_run_state()
        if self.preview_check.isChecked():
            self._update_response_preview(True)

    def _preview_parameters_changed(self, *_args) -> None:
        if self.preview_check.isChecked():
            self._update_response_preview(True)

    def _update_response_preview(self, visible: bool) -> None:
        self.response_canvas.setVisible(visible)
        if not visible or self.sampling_rate_hz is None:
            return
        try:
            sos = design_sos(self.parameters(), self.sampling_rate_hz)
        except (TypeError, ValueError, OverflowError):
            self.response_figure.clear()
            axis = self.response_figure.add_subplot(111)
            axis.text(
                0.5,
                0.5,
                "Enter valid filter parameters to preview response.",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            self.response_canvas.draw_idle()
            return
        frequencies, response = sosfreqz(sos, worN=512, fs=self.sampling_rate_hz)
        self.response_figure.clear()
        axis = self.response_figure.add_subplot(111)
        axis.plot(frequencies, 20 * np_log_magnitude(response), linewidth=0.9)
        axis.set_xlim(0, self.sampling_rate_hz / 2)
        axis.set_xlabel("Frequency (Hz)")
        axis.set_ylabel("Magnitude (dB)")
        axis.grid(True, alpha=0.25)
        self.response_figure.tight_layout()
        self.response_canvas.draw_idle()


def np_log_magnitude(response):
    """Stable dB conversion for the optional display-only response preview."""
    import numpy as np

    return np.log10(np.maximum(np.abs(response), np.finfo(float).tiny))
