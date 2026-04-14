from __future__ import annotations

from typing import Dict, Iterable

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.core.constants import LOWER_ARCH_LABELS, UPPER_ARCH_LABELS, get_color_by_label


def _rgb_to_css(color: tuple[int, int, int]) -> str:
    return f"rgb({color[0]}, {color[1]}, {color[2]})"


class ToothCell(QWidget):
    label_clicked = pyqtSignal(int)
    visibility_changed = pyqtSignal(int, bool)

    def __init__(self, label_value: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label_value = int(label_value)
        self.is_selected = False
        self.is_existing = False
        self.is_visible = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        self.label_button = QToolButton(self)
        self.label_button.setText(str(self.label_value))
        self.label_button.clicked.connect(self._emit_label_clicked)
        self.label_button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.label_button.setMinimumHeight(38)

        self.eye_button = QToolButton(self)
        self.eye_button.setText("👁")
        self.eye_button.setCheckable(True)
        self.eye_button.setChecked(True)
        self.eye_button.clicked.connect(self._on_visibility_clicked)
        self.eye_button.setMinimumHeight(24)

        layout.addWidget(self.label_button)
        layout.addWidget(self.eye_button)
        self.refresh_style()

    def _emit_label_clicked(self) -> None:
        self.label_clicked.emit(self.label_value)

    def _on_visibility_clicked(self) -> None:
        self.is_visible = self.eye_button.isChecked()
        self.eye_button.setText("👁" if self.is_visible else "🚫")
        self.visibility_changed.emit(self.label_value, self.is_visible)
        self.refresh_style()

    def set_selected(self, selected: bool) -> None:
        self.is_selected = bool(selected)
        self.refresh_style()

    def set_existing(self, existing: bool) -> None:
        self.is_existing = bool(existing)
        self.refresh_style()

    def set_visible_state(self, visible: bool) -> None:
        self.is_visible = bool(visible)
        self.eye_button.setChecked(self.is_visible)
        self.eye_button.setText("👁" if self.is_visible else "🚫")
        self.refresh_style()

    def refresh_style(self) -> None:
        base_color = get_color_by_label(self.label_value)
        background = _rgb_to_css(base_color)
        border = "#ffffff" if self.is_selected else "#444444"
        text_color = "#000000"
        opacity = "1.0" if self.is_existing else "0.38"
        eye_background = "#2a2a2a" if self.is_visible else "#5a1e1e"

        self.label_button.setStyleSheet(
            f"""
            QToolButton {{
                background: {background};
                color: {text_color};
                border: 3px solid {border};
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
                opacity: {opacity};
            }}
            """
        )
        self.eye_button.setStyleSheet(
            f"""
            QToolButton {{
                background: {eye_background};
                color: white;
                border: 1px solid #666666;
                border-radius: 6px;
                font-size: 12px;
            }}
            """
        )


class FdiPanel(QFrame):
    current_label_changed = pyqtSignal(int)
    visibility_changed = pyqtSignal(int, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cells: Dict[int, ToothCell] = {}
        self.current_label: int | None = None

        self.setFrameShape(QFrame.StyledPanel)
        self.setObjectName("fdiPanel")

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        header_row = QWidget(self)
        header_layout = QHBoxLayout(header_row)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        title_container = QWidget(header_row)
        title_layout = QVBoxLayout(title_container)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(2)

        title = QLabel("FDI 牙位面板")
        title.setStyleSheet("font-size: 15px; font-weight: bold;")
        hint = QLabel("灰显牙位表示当前病例未出现，但仍可点选补标；下方 👁 控制显隐。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666666; font-size: 12px;")
        title_layout.addWidget(title)
        title_layout.addWidget(hint)

        gingiva_container = QWidget(header_row)
        gingiva_layout = QVBoxLayout(gingiva_container)
        gingiva_layout.setContentsMargins(0, 0, 0, 0)
        gingiva_layout.setSpacing(2)

        gingiva_caption = QLabel("牙龈 0")
        gingiva_caption.setStyleSheet("font-weight: bold; color: #444444;")
        self.gingiva_cell = ToothCell(0, gingiva_container)
        self.gingiva_cell.label_clicked.connect(self._handle_label_clicked)
        self.gingiva_cell.visibility_changed.connect(self.visibility_changed.emit)
        self.gingiva_cell.set_existing(True)
        self.gingiva_cell.setToolTip("牙龈 0：可用于把误标区域快速改回牙龈")
        self.gingiva_cell.label_button.setToolTip("牙龈 0：可用于把误标区域快速改回牙龈")
        self.gingiva_cell.eye_button.setToolTip("控制牙龈 0 的显示与隐藏")
        self.cells[0] = self.gingiva_cell
        gingiva_layout.addWidget(gingiva_caption)
        gingiva_layout.addWidget(self.gingiva_cell)

        header_layout.addWidget(title_container, stretch=1)
        header_layout.addWidget(gingiva_container, stretch=0)

        root_layout.addWidget(header_row)
        root_layout.addWidget(self._build_arch_row("上颌", UPPER_ARCH_LABELS))
        root_layout.addWidget(self._build_arch_row("下颌", LOWER_ARCH_LABELS))
        root_layout.addStretch(1)

    def _build_arch_row(self, arch_title: str, labels: list[int]) -> QWidget:
        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        title = QLabel(arch_title)
        title.setStyleSheet("font-weight: bold; color: #444444;")
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)

        for column, label_value in enumerate(labels):
            cell = ToothCell(label_value, container)
            cell.label_clicked.connect(self._handle_label_clicked)
            cell.visibility_changed.connect(self.visibility_changed.emit)
            self.cells[label_value] = cell
            grid.addWidget(cell, 0, column)

        layout.addLayout(grid)
        return container

    def _handle_label_clicked(self, label_value: int) -> None:
        self.set_current_label(label_value)
        self.current_label_changed.emit(label_value)

    def set_current_label(self, label_value: int | None) -> None:
        self.current_label = None if label_value is None else int(label_value)
        for current_label, cell in self.cells.items():
            cell.set_selected(current_label == self.current_label)

    def set_existing_labels(self, existing_labels: Iterable[int]) -> None:
        existing_set = {int(value) for value in existing_labels}
        for label_value, cell in self.cells.items():
            cell.set_existing(label_value == 0 or label_value in existing_set)

    def set_visibility_map(self, visibility_map: Dict[int, bool]) -> None:
        for label_value, cell in self.cells.items():
            cell.set_visible_state(bool(visibility_map.get(label_value, True)))

    def get_visibility_map(self) -> Dict[int, bool]:
        return {label_value: cell.is_visible for label_value, cell in self.cells.items()}

    def show_all_labels(self) -> None:
        for cell in self.cells.values():
            cell.set_visible_state(True)

    def isolate_label(self, label_value: int) -> None:
        target = int(label_value)
        for current_label, cell in self.cells.items():
            cell.set_visible_state(current_label == target)

    def hide_label(self, label_value: int) -> None:
        cell = self.cells.get(int(label_value))
        if cell is not None:
            cell.set_visible_state(False)

    def show_label(self, label_value: int) -> None:
        cell = self.cells.get(int(label_value))
        if cell is not None:
            cell.set_visible_state(True)
