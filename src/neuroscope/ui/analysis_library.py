"""Discoverable catalogue of implemented and planned scientific capabilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..analysis.registry import OperationRegistry
from ..exploration import MetadataStatus
from ..signal_capabilities import SignalCapabilityRegistry


class LibraryStatus(str, Enum):
    """Implementation state shown to researchers."""

    AVAILABLE = "Available"
    NEXT = "Next milestone"
    PLANNED = "Planned"


@dataclass(frozen=True, slots=True)
class AnalysisLibraryEntry:
    """One real operation, implemented workflow, or informational roadmap item."""

    entry_id: str
    title: str
    category: str
    status: LibraryStatus
    purpose: str
    compatible_data: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    action_key: str | None = None


CATEGORY_ORDER = (
    "Multimodal scientific exploration",
    "Acoustic and behavioral analysis",
    "Electrophysiology",
    "Signal processing",
    "Sorted neural units",
    "Epoch collections and event-based analysis",
    "Time-series relationships",
    "Population dynamics",
    "Deep learning and neural networks",
    "Custom pipelines and AI",
    "Video and multimodal behavior",
)


_OPERATION_ACTIONS = {
    "neuroscope.spike.detect-negative": "detections",
    "neuroscope.spike.detect-signed-peaks": "detections",
    "neuroscope.spike.extract-waveforms": "waveforms",
    "neuroscope.spike.analyze-isi": "isi",
    "neuroscope.mua.calc-mua": "mua",
    "neuroscope.mua.average-traces": "mua",
    "neuroscope.signal.filter": "filter",
}


_OPERATION_CATEGORIES = {
    "neuroscope.spike.detect-negative": "Electrophysiology",
    "neuroscope.spike.detect-signed-peaks": "Electrophysiology",
    "neuroscope.spike.extract-waveforms": "Electrophysiology",
    "neuroscope.spike.analyze-isi": "Electrophysiology",
    "neuroscope.mua.calc-mua": "Electrophysiology",
    "neuroscope.mua.average-traces": "Electrophysiology",
    "neuroscope.signal.filter": "Signal processing",
}


_PLANNED_ENTRIES = (
    AnalysisLibraryEntry(
        "signal.filtering",
        "Explicit digital filtering",
        "Acoustic and behavioral analysis",
        LibraryStatus.NEXT,
        "Add separately parameterized high-pass, low-pass, band-pass, and notch operations.",
        ("continuous signals with a confirmed usable sampling rate",),
        ("filter family, cutoff or band, order, phase and boundary policy",),
        ("scientific review of parameters and filter effects",),
        ("filtered signal with complete transformation provenance",),
        ("No general filtering operation is currently registered." ,),
    ),
    AnalysisLibraryEntry(
        "acoustic.features",
        "Acoustic event and feature analysis",
        "Acoustic and behavioral analysis",
        LibraryStatus.NEXT,
        "Develop validated onset/offset, periodicity, segmentation, fundamental-frequency, harmonic, spectral-entropy and PSD tools.",
        ("audio and compatible behavioral signals",),
        ("explicit source timebase and method-specific parameters",),
        ("synthetic and appropriately licensed public validation data",),
        ("typed events, features and source-relative coordinates",),
        ("These methods are not currently implemented as scientific operations." ,),
    ),
    AnalysisLibraryEntry(
        "behavior.features",
        "Configurable behavioral feature extraction",
        "Acoustic and behavioral analysis",
        LibraryStatus.PLANNED,
        "Add reusable feature operations for explicitly configured behavioral signals.",
        ("continuous or discrete behavioral data",),
        ("typed behavior events or source windows",),
        ("researcher-defined event and unit semantics",),
        ("typed feature tables with provenance",),
        ("No behavioral feature extraction operation is currently registered." ,),
    ),
    AnalysisLibraryEntry(
        "sorted.external-import",
        "External spike-sorting interoperability",
        "Sorted neural units",
        LibraryStatus.PLANNED,
        "Investigate imports from Kilosort, Phy, SpikeInterface and NWB, including curated unit annotations.",
        ("sorted event and unit tables linked to source recordings",),
        ("sorting output, source identity and channel mapping",),
        ("explicit validation of sampling rate, channel map and timestamp coordinates",),
        ("unit-specific events and supported quality metrics",),
        ("No spike sorter is implemented; imported identity must not be inferred." ,),
    ),
    AnalysisLibraryEntry(
        "epochs.collections",
        "Epoch collections and event alignment",
        "Epoch collections and event-based analysis",
        LibraryStatus.PLANNED,
        "Represent named segments, trials and event-aligned windows without discarding source coordinates.",
        ("continuous signals, event tables and explicit trial definitions",),
        ("event references, interval policy and alignment convention",),
        ("explicit missing-data and exposure semantics",),
        ("reusable epoch collections with source references",),
        ("No epoch-collection operation is currently available." ,),
    ),
    AnalysisLibraryEntry(
        "epochs.psth",
        "Raster and PSTH",
        "Epoch collections and event-based analysis",
        LibraryStatus.PLANNED,
        "Add trial-aware raster and peri-stimulus time histogram analyses.",
        ("detected or imported events plus explicit trial/alignment data",),
        ("time origin, bin edges, valid trials and normalization",),
        ("a defined event/trial schema and empty-trial policy",),
        ("trial-aware event counts or rates with provenance",),
        ("No PSTH implementation exists; missing observations must not be treated as zero activity." ,),
    ),
    AnalysisLibraryEntry(
        "relationships.timeseries",
        "Time-series relationships",
        "Time-series relationships",
        LibraryStatus.PLANNED,
        "Evaluate correlation, autocorrelation, lag estimation, DTW, coherence, phase, information and surrogate methods.",
        ("compatible neural, behavioral and stimulus time series",),
        ("window, lag, normalization, alignment and missing-data policy",),
        ("explicit timebases; no causal interpretation from correlation alone",),
        ("typed relationships and calibrated statistical evidence where supported",),
        ("No relationship analysis is included here. Excluded research code is not reused." ,),
    ),
    AnalysisLibraryEntry(
        "population.dynamics",
        "Population dynamics and latent spaces",
        "Population dynamics",
        LibraryStatus.PLANNED,
        "Explore population matrices, PCA/SVD/ICA, factor models, trajectories, decoding, UMAP and t-SNE.",
        ("explicitly selected, compatible multi-unit or population data",),
        ("preprocessing, scaling, features and model settings",),
        ("data partitioning and leakage controls for predictive evaluation",),
        ("exploratory embeddings or explicitly evaluated predictions",),
        ("No advanced population analysis is currently implemented." ,),
    ),
    AnalysisLibraryEntry(
        "learning.networks",
        "Neural networks and autoencoders",
        "Deep learning and neural networks",
        LibraryStatus.PLANNED,
        "Evaluate CPU-manageable autoencoders, Siamese/CNN/recurrent models and latent-space diagnostics.",
        ("researcher-selected data with explicit splits",),
        ("architecture, preprocessing, seed, training and validation configuration",),
        ("documented leakage prevention and computational-resource review",),
        ("model, weights, diagnostics and reproducible metrics",),
        ("No model-training or network-builder workflow is implemented." ,),
    ),
    AnalysisLibraryEntry(
        "ai.generated-analyses",
        "Researcher-reviewed generated analyses",
        "Custom pipelines and AI",
        LibraryStatus.PLANNED,
        "Long-term proposal and validation flow for new analyses, with code review and isolated execution.",
        ("researcher-selected data and typed metadata",),
        ("reviewable method assumptions, code and dependencies",),
        ("isolated execution, resource limits, explicit approval and synthetic validation",),
        ("versioned reusable operation and audit trail",),
        ("Generated scientific code and autonomous execution are not implemented." ,),
    ),
    AnalysisLibraryEntry(
        "multimodal.behavior-video",
        "Video, pose and multimodal behavior",
        "Video and multimodal behavior",
        LibraryStatus.PLANNED,
        "Investigate frame alignment, DeepLabCut/SLEAP tracks, trajectories and sensor/event annotation.",
        ("video, pose, behavior, neural and stimulus data",),
        ("explicit per-source timebase, frame and event mapping",),
        ("validated temporal correspondence; duration equality is insufficient",),
        ("typed tracking/behavior events and source-linked views",),
        ("No video synchronization or pose-analysis workflow is implemented." ,),
    ),
)


def _display_library_entries(
    capability_registry: SignalCapabilityRegistry,
) -> tuple[AnalysisLibraryEntry, ...]:
    """Expose only display modes declared by the live signal capability catalog."""
    entries: list[AnalysisLibraryEntry] = []
    generic = capability_registry.for_metadata(None, MetadataStatus.UNKNOWN)
    if "trace" in generic.display_representations:
        entries.append(
            AnalysisLibraryEntry(
                entry_id="exploration.trace",
                title="Configured signal trace exploration",
                category="Multimodal scientific exploration",
                status=LibraryStatus.AVAILABLE,
                purpose="Inspect configured numeric signals with source-specific channels and sample coordinates.",
                compatible_data=("configured numeric time series",),
                inputs=("selected dataset or signal source",),
                prerequisites=("numeric data must pass loader validation",),
                outputs=("interactive trace view and original-sample readouts",),
                limitations=(
                    "Each source uses its own sample zero; this does not establish acquisition synchronization.",
                ),
                action_key="signal-exploration",
            )
        )

    audio = capability_registry.for_metadata("audio", MetadataStatus.CONFIRMED)
    display_details = {
        "oscillogram": (
            "Audio oscillogram",
            "Display a configured audio signal as an oscillogram.",
            "audio-oscillogram",
        ),
        "spectrogram": (
            "Audio spectrogram",
            "Display a configured audio signal's short-time spectrum with explicit transform settings.",
            "spectrogram",
        ),
        "envelope": (
            "Audio envelope",
            "Display a configured RMS or Hilbert-magnitude envelope, or an explicitly imported envelope.",
            "envelope",
        ),
    }
    for representation in audio.display_representations:
        if representation not in display_details:
            continue
        title, purpose, action_key = display_details[representation]
        entries.append(
            AnalysisLibraryEntry(
                entry_id=f"audio.{representation}",
                title=title,
                category="Acoustic and behavioral analysis",
                status=LibraryStatus.AVAILABLE,
                purpose=purpose,
                compatible_data=("configured audio time series",),
                inputs=("selected audio source and channel",),
                prerequisites=("audio signal kind must be configured",),
                outputs=("bounded visualization; no scientific result artifact",),
                limitations=(
                    "The display is not calibrated sound pressure and does not establish an acquisition-time origin.",
                ),
                action_key=action_key,
            )
        )
    return tuple(entries)


def _model_fields(model: type) -> tuple[str, ...]:
    fields = getattr(model, "model_fields", {})
    return tuple(fields)


def operation_library_entries(
    operation_registry: OperationRegistry,
    capability_registry: SignalCapabilityRegistry,
) -> tuple[AnalysisLibraryEntry, ...]:
    """Build available entries from the actual registered operation contracts."""
    entries: list[AnalysisLibraryEntry] = []
    for definition in operation_registry.list_operations():
        capability = capability_registry.operation_for(definition.operation_id)
        modalities = capability.source_modalities if capability else ()
        artifacts = capability.compatible_input_artifacts if capability else ()
        prerequisites = (
            capability.prerequisites if capability else definition.prerequisites
        )
        required_metadata = tuple(
            f"{item.name} (confirmed required)"
            if item.require_confirmed
            else f"{item.name} (required)"
            for item in definition.metadata_requirements
            if item.required
        )
        compatible_data = (*modalities, *artifacts)
        if not compatible_data:
            compatible_data = ("See the registered typed input schema.",)
        inputs = _model_fields(definition.input_model)
        outputs = _model_fields(definition.output_model)
        entries.append(
            AnalysisLibraryEntry(
                entry_id=definition.operation_id,
                title=definition.name,
                category=_OPERATION_CATEGORIES.get(
                    definition.operation_id, "Custom pipelines and AI"
                ),
                status=LibraryStatus.AVAILABLE,
                purpose=definition.description,
                compatible_data=tuple(compatible_data),
                inputs=inputs,
                prerequisites=(*required_metadata, *prerequisites),
                outputs=outputs,
                limitations=(*definition.warnings, *definition.limitations),
                action_key=_OPERATION_ACTIONS.get(
                    definition.operation_id, "pipelines"
                ),
            )
        )
    return tuple(entries)


def analysis_library_entries(
    operation_registry: OperationRegistry,
    capability_registry: SignalCapabilityRegistry,
    workflows: tuple[AnalysisLibraryEntry, ...] = (),
) -> tuple[AnalysisLibraryEntry, ...]:
    """Combine implementation-derived entries with informational future items."""
    registered_ids = {
        definition.operation_id for definition in operation_registry.list_operations()
    }
    planned = tuple(
        item for item in _PLANNED_ENTRIES
        if not (item.entry_id == "signal.filtering" and "neuroscope.signal.filter" in registered_ids)
    )
    entries = [
        *_display_library_entries(capability_registry),
        *operation_library_entries(operation_registry, capability_registry),
        *planned,
    ]
    entries.extend(workflows)
    identifiers = [entry.entry_id for entry in entries]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("analysis library entry IDs must be unique.")
    return tuple(entries)


class AnalysisLibraryDialog(QDialog):
    """Expandable searchable catalogue that routes only implemented entries."""

    def __init__(
        self,
        entries: tuple[AnalysisLibraryEntry, ...],
        on_open: Callable[[AnalysisLibraryEntry], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Scientific Analysis Library")
        self.setObjectName("analysisLibraryDialog")
        self.setSizeGripEnabled(True)
        self.setMinimumSize(720, 500)
        self.resize(900, 640)
        self.entries = entries
        self._on_open = on_open
        self._entry_items: dict[str, QTreeWidgetItem] = {}

        layout = QVBoxLayout(self)
        intro = QLabel(
            "Browse implemented tools and future research directions. Available marks "
            "implementation status; source compatibility and metadata prerequisites are "
            "checked when a workflow opens. Planned entries are informational only."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        filters = QHBoxLayout()
        self.search_box = QLineEdit(self)
        self.search_box.setObjectName("analysisLibrarySearch")
        self.search_box.setPlaceholderText("Search methods, data types, or outputs")
        self.status_filter = QComboBox(self)
        self.status_filter.setObjectName("analysisLibraryStatusFilter")
        self.status_filter.addItem("All statuses", None)
        for status in LibraryStatus:
            self.status_filter.addItem(status.value, status.value)
        filters.addWidget(QLabel("Find"))
        filters.addWidget(self.search_box, 1)
        filters.addWidget(QLabel("Status"))
        filters.addWidget(self.status_filter)
        layout.addLayout(filters)

        content = QHBoxLayout()
        self.tree = QTreeWidget(self)
        self.tree.setObjectName("analysisLibraryTree")
        self.tree.setHeaderLabels(
            ("Analysis / category", "Implementation status", "Compatible data")
        )
        self.tree.setColumnWidth(0, 260)
        self.tree.setColumnWidth(1, 120)
        self.tree.currentItemChanged.connect(self._show_selection)
        content.addWidget(self.tree, 1)

        self.details = QPlainTextEdit(self)
        self.details.setObjectName("analysisLibraryDetails")
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Select an entry to inspect its contract.")
        content.addWidget(self.details, 1)
        layout.addLayout(content, 1)

        actions = QHBoxLayout()
        actions.addStretch(1)
        self.open_button = QPushButton("Open in workspace", self)
        self.open_button.setObjectName("analysisLibraryOpen")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open_selected)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.hide)
        actions.addWidget(self.open_button)
        actions.addWidget(self.close_button)
        layout.addLayout(actions)

        self.search_box.textChanged.connect(self._rebuild_tree)
        self.status_filter.currentIndexChanged.connect(self._rebuild_tree)
        self._rebuild_tree()

    def set_entries(self, entries: tuple[AnalysisLibraryEntry, ...]) -> None:
        """Refresh the view from current registries without duplicating a dialog."""
        identifiers = [entry.entry_id for entry in entries]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("analysis library entry IDs must be unique.")
        self.entries = entries
        self._rebuild_tree()

    def _matches_filters(self, entry: AnalysisLibraryEntry) -> bool:
        status = self.status_filter.currentData()
        if status is not None and entry.status.value != status:
            return False
        query = self.search_box.text().strip().casefold()
        if not query:
            return True
        return query in " ".join(
            (
                entry.title,
                entry.category,
                entry.purpose,
                *entry.compatible_data,
                *entry.inputs,
                *entry.prerequisites,
                *entry.outputs,
                *entry.limitations,
            )
        ).casefold()

    def _rebuild_tree(self, *_args) -> None:
        selected_id = self._selected_entry_id()
        self.tree.clear()
        self._entry_items.clear()
        category_items: dict[str, QTreeWidgetItem] = {}
        ordered_categories = (*CATEGORY_ORDER,)
        for category in ordered_categories:
            matches = [
                entry for entry in self.entries
                if entry.category == category and self._matches_filters(entry)
            ]
            if not matches:
                continue
            category_item = QTreeWidgetItem((category, "", ""))
            category_item.setData(0, Qt.UserRole, None)
            self.tree.addTopLevelItem(category_item)
            category_items[category] = category_item
            for entry in matches:
                data_label = ", ".join(entry.compatible_data)
                item = QTreeWidgetItem(
                    (entry.title, entry.status.value, data_label)
                )
                item.setData(0, Qt.UserRole, entry.entry_id)
                category_item.addChild(item)
                self._entry_items[entry.entry_id] = item
            category_item.setExpanded(True)
        if selected_id in self._entry_items:
            self.tree.setCurrentItem(self._entry_items[selected_id])
        elif self._entry_items:
            self.tree.setCurrentItem(next(iter(self._entry_items.values())))
        else:
            self.details.clear()
            self.open_button.setEnabled(False)

    def _selected_entry_id(self) -> str | None:
        current = self.tree.currentItem()
        return current.data(0, Qt.UserRole) if current is not None else None

    def _selected_entry(self) -> AnalysisLibraryEntry | None:
        entry_id = self._selected_entry_id()
        return next(
            (entry for entry in self.entries if entry.entry_id == entry_id), None
        )

    def _show_selection(self, _current, _previous) -> None:
        entry = self._selected_entry()
        if entry is None:
            self.details.clear()
            self.open_button.setEnabled(False)
            return
        sections = [
            f"{entry.title}\nStatus: {entry.status.value}\n",
            f"Purpose\n{entry.purpose}\n",
            "Compatible data\n" + ("\n".join(entry.compatible_data) or "Not mapped") + "\n",
            "Inputs\n" + ("\n".join(entry.inputs) or "None declared") + "\n",
            "Required metadata and prerequisites\n"
            + ("\n".join(entry.prerequisites) or "None declared") + "\n",
            "Outputs\n" + ("\n".join(entry.outputs) or "None declared") + "\n",
            "Limitations and warnings\n"
            + ("\n".join(entry.limitations) or "None declared"),
        ]
        if entry.status is not LibraryStatus.AVAILABLE:
            sections.append("\nThis entry is informational. It cannot be executed from this library.")
        self.details.setPlainText("\n".join(sections))
        self.open_button.setEnabled(
            entry.status is LibraryStatus.AVAILABLE and entry.action_key is not None
        )

    def _open_selected(self) -> None:
        entry = self._selected_entry()
        if (
            entry is None
            or entry.status is not LibraryStatus.AVAILABLE
            or entry.action_key is None
        ):
            return
        self.hide()
        self._on_open(entry)
