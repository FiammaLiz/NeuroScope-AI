"""MAT variable setup dialog. Suggestions remain unconfirmed until reviewed."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..domain import DatasetProfile
from ..mat_setup import SIGNAL_TYPES, MatVariable, VariableSetup, suggested_kind
from .context_help import ContextHelpButton


class DatasetSetupWizard(QDialog):
    def __init__(self, variables: tuple[MatVariable, ...], parent=None, *, profiles=None):
        super().__init__(parent)
        self.setWindowTitle("Dataset Setup Wizard")
        self.resize(1050, 460)
        self.variables = variables
        profiles = profiles or {}
        self.profiles = profiles
        self.configurations: tuple[VariableSetup, ...] = ()
        self.open_name: str | None = None
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Select variables to configure. The workspace opens one at a time. "
                "Other selected variables remain available in this session."
            )
        )
        guidance = QHBoxLayout()
        guidance.addWidget(
            QLabel(
                "Names may suggest a signal type. Confirm metadata only after checking "
                "the recording documentation. Leave unknown rates and units blank."
            ),
            1,
        )
        guidance.addWidget(
            ContextHelpButton(
                "Metadata confirmation",
                "Confirmation records your review of populated metadata fields. It does not fill blank values: an empty sampling rate or unit remains unknown. Existing unchanged confirmations are reused; editing a field clears that row's confirmation.",
                self,
            )
        )
        self.confirm_all_button = QPushButton("Confirm all selected")
        self.confirm_all_button.setToolTip(
            "Mark populated metadata on selected variables as researcher-reviewed. Blank values remain unknown."
        )
        self.confirm_all_button.clicked.connect(self._confirm_all_selected)
        guidance.addWidget(self.confirm_all_button)
        layout.addLayout(guidance)
        self.table = QTableWidget(len(variables), 8)
        self.table.setHorizontalHeaderLabels(
            [
                "Import",
                "Variable",
                "Shape",
                "Data type",
                "Signal type",
                "Rate (Hz)",
                "Channel axis",
                "Units",
            ]
        )
        self.confirmations: list[QCheckBox] = []
        # A separate confirmation column keeps suggestions visibly provisional.
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderItem(8, QTableWidgetItem("Confirm metadata"))
        self.table.setHorizontalHeaderItem(9, QTableWidgetItem("Filtering description"))
        header_help = {
            0: "Include this numeric variable in the session's configured variable list.",
            1: "MATLAB variable path/name as stored in the source file.",
            2: "Original numeric array dimensions; arrays are not flattened except supported row/column vectors.",
            3: "Numeric storage type reported by the loader.",
            4: "A suggested signal type is editable and remains inferred until reviewed and confirmed.",
            5: "Sampling rate is never inferred. Leave blank when it is not established by recording documentation.",
            6: "For two-dimensional data, explicitly select the axis containing channels. One-dimensional data have no channel axis.",
            7: "Physical units are never assumed. Leave blank when unknown.",
            8: "Confirmation applies only to populated metadata; blank values remain unknown.",
            9: "Record filtering only when established by available documentation or researcher review.",
        }
        for column, explanation in header_help.items():
            header_item = self.table.horizontalHeaderItem(column)
            if header_item is not None:
                header_item.setToolTip(explanation)
        self.import_items: list[QTableWidgetItem] = []
        first_supported = next(
            (i for i, item in enumerate(variables) if item.supported), None
        )
        preferred_raw = next(
            (
                i for i, variable in enumerate(variables)
                if variable.supported
                and (
                    profiles[variable.name].metadata.signal_kind
                    if variable.name in profiles else suggested_kind(variable)
                ) == "raw_voltage"
            ),
            None,
        )
        if preferred_raw is not None:
            first_supported = preferred_raw
        for row, variable in enumerate(variables):
            profile: DatasetProfile | None = profiles.get(variable.name)
            metadata = profile.metadata if profile else None
            item = QTableWidgetItem()
            if variable.supported:
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.Checked if profile or row == first_supported else Qt.Unchecked
                )
            else:
                item.setText("Unsupported")
                item.setFlags(Qt.ItemIsEnabled)
                item.setToolTip(
                    "The current workspace supports nonempty 1D and 2D arrays."
                )
            self.table.setItem(row, 0, item)
            self.import_items.append(item)
            for column, value in (
                (1, variable.name),
                (2, str(variable.shape)),
                (3, variable.dtype),
            ):
                cell = QTableWidgetItem(value)
                cell.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, column, cell)
            kind = QComboBox()
            kind.setEditable(True)
            for label, value in SIGNAL_TYPES.items():
                kind.addItem(label, value)
            suggestion = suggested_kind(variable)
            label = next(
                (label for label, value in SIGNAL_TYPES.items() if value == suggestion),
                None,
            )
            if metadata is not None:
                suggestion = metadata.signal_kind
                label = next((k for k, v in SIGNAL_TYPES.items() if v == suggestion), None)
            kind.setCurrentText(label or suggestion or "Other / Unclassified")
            self.table.setCellWidget(row, 4, kind)
            rate = QLineEdit()
            rate.setPlaceholderText("Unknown")
            rate_value = metadata.sampling_rate_hz if metadata else variable.attributes.get("sampling_rate_hz")
            if rate_value is not None:
                rate.setText(str(rate_value))
            self.table.setCellWidget(row, 5, rate)
            axis = QComboBox()
            if not variable.supported:
                axis.addItem("Unsupported shape", None)
                axis.setEnabled(False)
                kind.setEnabled(False)
                rate.setEnabled(False)
            elif len(variable.shape) == 1:
                axis.addItem("Single channel", None)
                axis.setEnabled(False)
            else:
                axis.addItem("Confirm axis…", None)
                axis.addItem("Axis 0 (rows)", 0)
                axis.addItem("Axis 1 (columns)", 1)
                if metadata is not None and metadata.channel_axis in (0, 1):
                    axis.setCurrentIndex(axis.findData(metadata.channel_axis))
            self.table.setCellWidget(row, 6, axis)
            units = QLineEdit(str((metadata.units if metadata else variable.attributes.get("units")) or ""))
            units.setPlaceholderText("Unknown")
            units.setEnabled(variable.supported)
            self.table.setCellWidget(row, 7, units)
            confirm = QCheckBox()
            if profile is not None:
                populated = [name for name in ("signal_kind", "sampling_rate_hz", "units", "filtering_description")
                             if getattr(metadata, name) is not None]
                confirm.setChecked(bool(populated) and all(name in profile.confirmed_fields for name in populated))
            confirm.setEnabled(variable.supported)
            confirm.setToolTip(
                "Confirm the entered signal type, rate and units for this variable."
            )
            self.confirmations.append(confirm)
            self.table.setCellWidget(row, 8, confirm)
            filtering = QLineEdit(metadata.filtering_description or "" if metadata else "")
            filtering.setPlaceholderText("Unknown")
            self.table.setCellWidget(row, 9, filtering)
            kind.currentTextChanged.connect(lambda _v, c=confirm: c.setChecked(False))
            rate.textChanged.connect(lambda _v, c=confirm: c.setChecked(False))
            units.textChanged.connect(lambda _v, c=confirm: c.setChecked(False))
            filtering.textChanged.connect(lambda _v, c=confirm: c.setChecked(False))
            axis.currentIndexChanged.connect(lambda _v, c=confirm: c.setChecked(False))
        self.table.resizeColumnsToContents()
        layout.addWidget(self.table, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Open now"))
        self.open_box = QComboBox()
        row.addWidget(self.open_box, 1)
        layout.addLayout(row)
        self.table.itemChanged.connect(self._refresh_open_choices)
        self._refresh_open_choices()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _confirm_all_selected(self) -> None:
        for row, item in enumerate(self.import_items):
            if item.checkState() == Qt.Checked and item.flags() & Qt.ItemIsUserCheckable:
                self.confirmations[row].setChecked(True)

    def _refresh_open_choices(self, *_args):
        previous = self.open_box.currentData()
        self.open_box.clear()
        for variable, item in zip(self.variables, self.import_items, strict=True):
            if item.checkState() == Qt.Checked:
                self.open_box.addItem(variable.name, variable.name)
        index = self.open_box.findData(previous)
        if index >= 0:
            self.open_box.setCurrentIndex(index)
        else:
            preferred = None
            for variable in self.variables:
                profile = self.profiles.get(variable.name)
                signal_kind = (
                    profile.metadata.signal_kind if profile is not None
                    else suggested_kind(variable)
                )
                if variable.supported and signal_kind == "raw_voltage":
                    preferred = variable.name
                    break
            if preferred is not None:
                self.open_box.setCurrentIndex(self.open_box.findData(preferred))

    def accept(self):
        try:
            configs = []
            for row, variable in enumerate(self.variables):
                if self.import_items[row].checkState() != Qt.Checked:
                    continue
                kind = self.table.cellWidget(row, 4)
                label = kind.currentText().strip()
                signal_kind = SIGNAL_TYPES.get(label, label) or None
                rate_text = self.table.cellWidget(row, 5).text().strip()
                try:
                    rate = float(rate_text) if rate_text else None
                except ValueError as exc:
                    raise ValueError(
                        f"Enter a valid sampling rate for {variable.name}."
                    ) from exc
                configs.append(
                    VariableSetup(
                        variable,
                        signal_kind,
                        rate,
                        self.table.cellWidget(row, 6).currentData(),
                        self.table.cellWidget(row, 7).text().strip() or None,
                        self.confirmations[row].isChecked(),
                        self.table.cellWidget(row, 9).text().strip() or None,
                    )
                )
            if not configs or self.open_box.currentData() is None:
                raise ValueError("Select at least one variable to import.")
        except ValueError as exc:
            QMessageBox.warning(self, "Check dataset settings", str(exc))
            return
        self.configurations = tuple(configs)
        self.open_name = self.open_box.currentData()
        super().accept()
