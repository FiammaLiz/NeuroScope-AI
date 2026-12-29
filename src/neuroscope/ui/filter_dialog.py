"""Compact, explicit configuration for a non-destructive signal filter."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import sosfreqz

from ..analysis.filtering import SignalFilterParameters, design_sos
from ..exploration import MetadataStatus, SampleWindow
from ..signal_sources import SignalSource


class FilterConfigurationDialog(QDialog):
    """Gather filter parameters and channels without modifying source data."""

    def __init__(
        self,
        source: SignalSource,
        *,
        default_channels: tuple[int, ...] = (),
        default_interval: SampleWindow | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self.setWindowTitle("Configure digital filter")
        self.setMinimumWidth(540)
        summary = source.prepared.exploration.summary
        rate = summary.metadata["sampling_rate_hz"]
        self.sampling_rate_hz = (
            float(rate.value)
            if rate.status is MetadataStatus.CONFIRMED and rate.value is not None
            else None
        )
        kind = summary.metadata["signal_kind"]
        self.signal_kind_confirmed = (
            kind.status is MetadataStatus.CONFIRMED and isinstance(kind.value, str)
        )
        self.signal_kind = str(kind.value) if kind.value is not None else None

        layout = QVBoxLayout(self)
        description = QLabel(
            "Filtering writes a separate derived signal. The source remains unchanged. "
            "No missing samples are repaired and no frequency or unit is inferred."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        if self.sampling_rate_hz is None:
            self.metadata_status = QLabel(
                "A confirmed sampling rate is required. Confirm it in Dataset metadata before filtering."
            )
            self.metadata_status.setStyleSheet("color: #a34b00;")
        elif not self.signal_kind_confirmed:
            self.metadata_status = QLabel(
                "A confirmed continuous signal type is required before filtering."
            )
            self.metadata_status.setStyleSheet("color: #a34b00;")
        else:
            self.metadata_status = QLabel(
                f"Confirmed sampling rate: {self.sampling_rate_hz:g} Hz · "
                f"signal type: {self.signal_kind}"
            )
        self.metadata_status.setWordWrap(True)
        layout.addWidget(self.metadata_status)

        self.channel_list = QListWidget()
        self.channel_list.setMaximumHeight(140)
        for channel in range(source.channel_count):
            item = QListWidgetItem(f"Channel {channel}")
            item.setData(Qt.UserRole, channel)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if channel in default_channels else Qt.Unchecked)
            self.channel_list.addItem(item)
        layout.addWidget(QLabel("Channels to filter (zero-based)"))
        layout.addWidget(self.channel_list)

        interval = default_interval or SampleWindow(0, source.sample_count)
        self.start_edit = QLineEdit(str(interval.start))
        self.stop_edit = QLineEdit(str(interval.stop))
        self.start_edit.setValidator(None)
        self.stop_edit.setValidator(None)
        self.start_edit.setToolTip("Inclusive source-relative start sample.")
        self.stop_edit.setToolTip("Exclusive source-relative stop sample.")
        interval_layout = QHBoxLayout()
        interval_layout.addWidget(QLabel("Start ["))
        interval_layout.addWidget(self.start_edit)
        interval_layout.addWidget(QLabel(", stop)"))
        interval_layout.addWidget(self.stop_edit)
        interval_layout.addWidget(QLabel(f"samples; source has {source.sample_count}"))
        layout.addLayout(interval_layout)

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
        self.filter_type_box.currentIndexChanged.connect(self._update_frequency_fields)
        form.addRow("Filter type", self.filter_type_box)

        self.cutoff_edit = QLineEdit()
        self.cutoff_edit.setPlaceholderText("Required cutoff in Hz")
        form.addRow("Cutoff", self.cutoff_edit)
        self.low_cutoff_edit = QLineEdit()
        self.low_cutoff_edit.setPlaceholderText("Required low cutoff in Hz")
        form.addRow("Low cutoff", self.low_cutoff_edit)
        self.high_cutoff_edit = QLineEdit()
        self.high_cutoff_edit.setPlaceholderText("Required high cutoff in Hz")
        form.addRow("High cutoff", self.high_cutoff_edit)
        self.order_edit = QLineEdit()
        self.order_edit.setPlaceholderText("Required integer, 1–20")
        form.addRow("Butterworth order", self.order_edit)
        self.notch_frequency_edit = QLineEdit()
        self.notch_frequency_edit.setPlaceholderText("Required frequency in Hz")
        form.addRow("Notch frequency", self.notch_frequency_edit)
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
        self.run_button.setEnabled(self.sampling_rate_hz is not None and self.signal_kind_confirmed)
        self._update_frequency_fields()

    def selected_channels(self) -> tuple[int, ...]:
        return tuple(
            int(self.channel_list.item(index).data(Qt.UserRole))
            for index in range(self.channel_list.count())
            if self.channel_list.item(index).checkState() == Qt.Checked
        )

    def selected_interval(self) -> SampleWindow:
        try:
            start = int(self.start_edit.text())
            stop = int(self.stop_edit.text())
        except ValueError as exc:
            raise ValueError("Enter integer half-open sample boundaries.") from exc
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
        return SignalFilterParameters(
            filter_type=filter_type,
            mode=mode,
            cutoff_hz=optional_float(self.cutoff_edit),
            low_cutoff_hz=optional_float(self.low_cutoff_edit),
            high_cutoff_hz=optional_float(self.high_cutoff_edit),
            order=order,
            notch_frequency_hz=optional_float(self.notch_frequency_edit),
            quality_factor=optional_float(self.quality_edit),
        )

    def accept(self) -> None:
        try:
            if not self.selected_channels():
                raise ValueError("Select at least one channel.")
            self.selected_interval()
            self.parameters()
        except (TypeError, ValueError) as exc:
            self.status_label.setText(str(exc))
            QMessageBox.warning(self, "Filter configuration incomplete", str(exc))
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
        if self.preview_check.isChecked():
            self._update_response_preview(True)

    def _update_response_preview(self, visible: bool) -> None:
        self.response_canvas.setVisible(visible)
        if not visible or self.sampling_rate_hz is None:
            return
        try:
            sos = design_sos(self.parameters(), self.sampling_rate_hz)
        except (TypeError, ValueError):
            self.response_figure.clear()
            self.response_figure.add_subplot(111).text(
                0.5, 0.5, "Enter valid filter parameters to preview response.",
                ha="center", va="center", transform=self.response_figure.axes[0].transAxes
                if self.response_figure.axes else None,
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
