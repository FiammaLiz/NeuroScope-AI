"""Compact, reusable zero-based multichannel selection controls."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ChannelSelectionWidget(QWidget):
    """Wrap a compact checked channel grid with Select all and Clear actions."""

    def __init__(
        self,
        channel_count: int,
        *,
        selected_channels: tuple[int, ...] = (),
        title: str = "Channels (zero-based original indices)",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if isinstance(channel_count, bool) or not isinstance(channel_count, int) or channel_count < 1:
            raise ValueError("channel_count must be a positive integer.")
        if any(
            isinstance(channel, bool)
            or not isinstance(channel, int)
            or not 0 <= channel < channel_count
            for channel in selected_channels
        ):
            raise ValueError("selected channel is outside the available channel range.")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(title, self))
        self.list_widget = QListWidget(self)
        self.list_widget.setObjectName("channelSelectionList")
        self.list_widget.setViewMode(QListView.IconMode)
        self.list_widget.setFlow(QListView.LeftToRight)
        self.list_widget.setWrapping(True)
        self.list_widget.setGridSize(QSize(112, 28))
        self.list_widget.setResizeMode(QListView.Adjust)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_widget.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.list_widget.setMaximumHeight(92)
        for channel in range(channel_count):
            item = QListWidgetItem(f"Channel {channel}")
            item.setData(Qt.UserRole, channel)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(
                Qt.Checked if channel in selected_channels else Qt.Unchecked
            )
            self.list_widget.addItem(item)
        layout.addWidget(self.list_widget)

        actions = QHBoxLayout()
        self.select_all_button = QPushButton("Select all", self)
        self.clear_button = QPushButton("Clear", self)
        self.select_all_button.clicked.connect(lambda: self.set_all(True))
        self.clear_button.clicked.connect(lambda: self.set_all(False))
        actions.addWidget(self.select_all_button)
        actions.addWidget(self.clear_button)
        actions.addStretch(1)
        layout.addLayout(actions)

    def selected_channels(self) -> tuple[int, ...]:
        return tuple(
            int(self.list_widget.item(index).data(Qt.UserRole))
            for index in range(self.list_widget.count())
            if self.list_widget.item(index).checkState() == Qt.Checked
        )

    def set_all(self, selected: bool) -> None:
        self.list_widget.blockSignals(True)
        for index in range(self.list_widget.count()):
            self.list_widget.item(index).setCheckState(
                Qt.Checked if selected else Qt.Unchecked
            )
        self.list_widget.blockSignals(False)
        if self.list_widget.count():
            self.list_widget.itemChanged.emit(self.list_widget.item(0))
