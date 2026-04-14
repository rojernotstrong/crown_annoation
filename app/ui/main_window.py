from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.constants import APP_NAME, DEFAULT_BRUSH_LABEL, DEFAULT_BRUSH_RADIUS, get_color_by_label
from app.models.case_repository import CaseEntry, CaseRepository
from app.models.dental_case import DentalCase
from app.models.history import EditHistory, LabelEditAction
from app.rendering.vtk_scene import DentalVTKScene
from app.services.annotation_ops import (
    LoopFillSession,
    MagicWandSelection,
    add_loop_fill_control_vertex,
    close_loop_fill_session,
    despeckle_small_components,
    preview_loop_fill_region,
    replace_vertices_label,
    select_magic_wand_component,
    smooth_boundary_majority_vote,
)
from app.services.io_service import (
    create_json_backup,
    load_annotation_json,
    load_obj_mesh,
    save_annotation_json,
)
from app.services.mesh_index import MeshIndex
from app.ui.fdi_panel import FdiPanel


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.case_repository = CaseRepository()
        self.scene = DentalVTKScene(self)
        self.fdi_panel = FdiPanel(self)

        self.current_case_entry: Optional[CaseEntry] = None
        self.current_case_row: int = -1
        self.current_case: Optional[DentalCase] = None
        self.current_mesh_index: Optional[MeshIndex] = None
        self.current_history = EditHistory()
        self.current_brush_label: int = DEFAULT_BRUSH_LABEL
        self.current_brush_radius: float = DEFAULT_BRUSH_RADIUS
        self.is_brush_stroking: bool = False
        self.stroke_original_labels: dict[int, int] = {}
        self.brush_lock_mode: bool = False
        self.local_smooth_mode: bool = False
        self.magic_wand_mode: bool = False
        self.magic_wand_selection: Optional[MagicWandSelection] = None
        self.loop_fill_mode: bool = False
        self.loop_fill_session = LoopFillSession()
        self._last_hover_state: tuple[Optional[int], str, float] | None = None

        self.setWindowTitle(APP_NAME)
        self.resize(1600, 980)

        self._build_ui()
        self._bind_events()
        self._init_shortcuts()
        self._f2_right_drag_rotating = False
        self._sync_mode_buttons()
        self._sync_brush_ui()
        self._update_status_bar()

    def _build_ui(self) -> None:
        central_widget = QWidget(self)
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(8, 8, 8, 8)
        central_layout.setSpacing(8)

        toolbar_widget = QWidget(self)
        toolbar_layout = QHBoxLayout(toolbar_widget)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_layout.setSpacing(8)

        self.btn_open_folder = QPushButton("选择数据目录")
        self.btn_prev_case = QPushButton("上一个(↑)")
        self.btn_next_case = QPushButton("下一个(↓)")
        self.btn_save = QPushButton("保存(Ctrl+S)")
        self.btn_save.setEnabled(False)
        self.btn_undo = QPushButton("撤销(Ctrl+Z)")
        self.btn_redo = QPushButton("重做(Ctrl+Y)")
        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)
        self.btn_view_occlusal = QPushButton("咬合面(1)")
        self.btn_view_buccal = QPushButton("颊侧(2)")
        self.btn_view_lingual = QPushButton("舌侧(3)")
        self.btn_show_all = QPushButton("全部显示(A)")
        self.btn_help = QPushButton("使用说明")
        self.btn_brush_lock = QPushButton("")
        self.btn_magic_wand = QPushButton("")
        self.btn_loop_fill_mode = QPushButton("")
        self.btn_loop_fill_close = QPushButton("闭合线框(Enter)")
        self.btn_loop_fill_apply = QPushButton("填充当前悬浮点(Space)")
        self.btn_loop_fill_undo = QPushButton("撤销线框点(Backspace)")
        self.btn_loop_fill_reset = QPushButton("重置线框(Esc)")
        self.btn_smooth = QPushButton("边缘平滑(S)")
        self.btn_local_smooth = QPushButton("")
        self.btn_despeckle = QPushButton("孤岛清理")
        self.btn_hide_hovered = QPushButton("隐藏悬浮牙(H)")
        self.btn_isolate_hovered = QPushButton("孤立悬浮牙(Shift+H)")

        self.btn_open_folder.setToolTip("选择包含 .obj 和 .json 成对病例的目录")
        self.btn_prev_case.setToolTip("切换到上一个病例（快捷键 ↑）")
        self.btn_next_case.setToolTip("切换到下一个病例（快捷键 ↓）")
        self.btn_save.setToolTip("保存当前病例 JSON，并重建 instances（快捷键 Ctrl+S）")
        self.btn_undo.setToolTip("撤销上一步修改（快捷键 Ctrl+Z）")
        self.btn_redo.setToolTip("恢复刚撤销的修改（快捷键 Ctrl+Y）")
        self.btn_view_occlusal.setToolTip("切换到咬合面视图（快捷键 1）")
        self.btn_view_buccal.setToolTip("切换到颊侧视图（快捷键 2）")
        self.btn_view_lingual.setToolTip("切换到舌侧视图（快捷键 3）")
        self.btn_show_all.setToolTip("恢复全部牙位显示（快捷键 A）")
        self.btn_help.setToolTip("打开软件使用说明、按钮说明和全部快捷键说明")
        self.btn_loop_fill_close.setToolTip("在线框模式下，至少放置 3 个点后闭合边界（快捷键 Enter）")
        self.btn_loop_fill_apply.setToolTip("线框闭合后，把当前鼠标悬浮到内部区域，再点击此按钮或按 Space 执行填充")
        self.btn_loop_fill_undo.setToolTip("撤销最近一次线框点点操作（快捷键 Backspace）")
        self.btn_loop_fill_reset.setToolTip("清空当前线框路径并重新开始（快捷键 Esc）")
        self.btn_smooth.setToolTip("对当前魔棒选区或当前悬浮连通域执行一次边缘平滑（快捷键 S）")
        self.btn_local_smooth.setToolTip("开启后，像涂抹一样只对刷到的区域执行局部平滑")
        self.btn_despeckle.setToolTip("扫描并清理小型孤岛斑块，自动合并到邻接主标签")
        self.btn_hide_hovered.setToolTip("隐藏当前鼠标悬浮牙位（快捷键 H）")
        self.btn_isolate_hovered.setToolTip("孤立显示当前鼠标悬浮牙位（快捷键 Shift+H）")

        self.lbl_brush_color = QLabel("  ")
        self.lbl_brush_color.setFixedWidth(28)
        self.lbl_brush_color.setMinimumHeight(28)
        self.lbl_brush_color.setStyleSheet("border: 1px solid #666666; border-radius: 4px;")

        self.slider_brush_radius = QSlider(Qt.Horizontal)
        self.slider_brush_radius.setMinimum(1)
        self.slider_brush_radius.setMaximum(100)
        self.slider_brush_radius.setValue(self._radius_to_slider_value(self.current_brush_radius))
        self.slider_brush_radius.setFixedWidth(140)
        self.slider_brush_radius.setToolTip("拖动调节笔刷大小")

        self.lbl_brush_radius_value = QLabel("")
        self.lbl_brush_info = QLabel("")
        self.lbl_folder = QLabel("未选择目录")
        self.lbl_folder.setTextInteractionFlags(Qt.TextSelectableByMouse)

        toolbar_layout.addWidget(self.btn_open_folder)
        toolbar_layout.addWidget(self.btn_prev_case)
        toolbar_layout.addWidget(self.btn_next_case)
        toolbar_layout.addWidget(self.btn_save)
        toolbar_layout.addWidget(self.btn_undo)
        toolbar_layout.addWidget(self.btn_redo)
        toolbar_layout.addWidget(self.btn_help)
        toolbar_layout.addWidget(QLabel("当前画笔:"))
        toolbar_layout.addWidget(self.lbl_brush_color)
        toolbar_layout.addWidget(QLabel("笔刷大小:"))
        toolbar_layout.addWidget(self.slider_brush_radius)
        toolbar_layout.addWidget(self.lbl_brush_radius_value)
        toolbar_layout.addWidget(self.lbl_brush_info)
        toolbar_layout.addWidget(self.lbl_folder, stretch=1)

        self.main_splitter = QSplitter(Qt.Horizontal, self)

        left_panel = QWidget(self)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        self.lbl_case_count = QLabel("病例数: 0")
        self.list_widget = QListWidget(self)
        self.list_widget.setAlternatingRowColors(True)

        self.info_display = QTextEdit(self)
        self.info_display.setReadOnly(True)
        self.info_display.setPlaceholderText("这里会显示当前病例信息、操作状态和后续日志。")
        self.info_display.setMinimumHeight(180)

        self.tools_panel = QWidget(self)
        tools_layout = QVBoxLayout(self.tools_panel)
        tools_layout.setContentsMargins(8, 8, 8, 8)
        tools_layout.setSpacing(6)

        tools_title = QLabel("工具区（按钮可替代快捷键）")
        tools_title.setStyleSheet("font-weight: bold;")
        tools_hint = QLabel("顶部只保留常用基础操作，精修与视图工具集中放在这里。")
        tools_hint.setWordWrap(True)
        tools_hint.setStyleSheet("color: #666666; font-size: 12px;")

        tools_grid = QGridLayout()
        tools_grid.setContentsMargins(0, 0, 0, 0)
        tools_grid.setHorizontalSpacing(6)
        tools_grid.setVerticalSpacing(6)

        tool_buttons = [
            self.btn_view_occlusal,
            self.btn_view_buccal,
            self.btn_view_lingual,
            self.btn_show_all,
            self.btn_hide_hovered,
            self.btn_isolate_hovered,
            self.btn_brush_lock,
            self.btn_magic_wand,
            self.btn_loop_fill_mode,
            self.btn_loop_fill_close,
            self.btn_loop_fill_apply,
            self.btn_loop_fill_undo,
            self.btn_loop_fill_reset,
            self.btn_smooth,
            self.btn_local_smooth,
            self.btn_despeckle,
        ]
        for index, button in enumerate(tool_buttons):
            row = index // 2
            column = index % 2
            tools_grid.addWidget(button, row, column)

        tools_layout.addWidget(tools_title)
        tools_layout.addWidget(tools_hint)
        tools_layout.addLayout(tools_grid)
        tools_layout.addStretch(1)

        left_layout.addWidget(self.lbl_case_count)
        left_layout.addWidget(self.list_widget, stretch=2)
        left_layout.addWidget(self.fdi_panel)
        left_layout.addWidget(self.tools_panel, stretch=1)
        left_layout.addWidget(self.info_display, stretch=1)

        right_panel = QWidget(self)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self.scene.widget)

        self.main_splitter.addWidget(left_panel)
        self.main_splitter.addWidget(right_panel)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 4)

        central_layout.addWidget(toolbar_widget)
        central_layout.addWidget(self.main_splitter, stretch=1)
        self.setCentralWidget(central_widget)

        self.status_label = QLabel(self)
        self.statusBar().addWidget(self.status_label, 1)

    def _bind_events(self) -> None:
        self.btn_open_folder.clicked.connect(self.select_data_folder)
        self.btn_prev_case.clicked.connect(self.select_previous_case)
        self.btn_next_case.clicked.connect(self.select_next_case)
        self.list_widget.currentRowChanged.connect(self.on_case_selected)
        self.fdi_panel.current_label_changed.connect(self.on_fdi_label_selected)
        self.fdi_panel.visibility_changed.connect(self.on_visibility_changed)
        self.btn_save.clicked.connect(self.save_current_case)
        self.btn_undo.clicked.connect(self.handle_undo_shortcut)
        self.btn_redo.clicked.connect(self.redo_last_action)
        self.btn_view_occlusal.clicked.connect(lambda: self.set_orthographic_view("occlusal"))
        self.btn_view_buccal.clicked.connect(lambda: self.set_orthographic_view("buccal"))
        self.btn_view_lingual.clicked.connect(lambda: self.set_orthographic_view("lingual"))
        self.btn_show_all.clicked.connect(self.show_all_labels)
        self.btn_help.clicked.connect(self.show_help_dialog)
        self.btn_brush_lock.clicked.connect(self.toggle_brush_lock_mode)
        self.btn_magic_wand.clicked.connect(self.toggle_magic_wand_mode)
        self.btn_loop_fill_mode.clicked.connect(self.toggle_loop_fill_mode)
        self.btn_loop_fill_close.clicked.connect(self.close_current_loop_fill)
        self.btn_loop_fill_apply.clicked.connect(self.apply_loop_fill_from_hovered)
        self.btn_loop_fill_undo.clicked.connect(self.undo_last_loop_fill_point)
        self.btn_loop_fill_reset.clicked.connect(self.reset_loop_fill_session)
        self.btn_smooth.clicked.connect(self.smooth_current_selection)
        self.btn_local_smooth.clicked.connect(self.toggle_local_smooth_mode)
        self.btn_despeckle.clicked.connect(self.run_despeckle)
        self.btn_hide_hovered.clicked.connect(self.hide_hovered_label)
        self.btn_isolate_hovered.clicked.connect(self.isolate_hovered_label)
        self.slider_brush_radius.valueChanged.connect(self.on_brush_radius_slider_changed)
        self.scene.widget.installEventFilter(self)

    def _init_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Up), self).activated.connect(self.select_previous_case)
        QShortcut(QKeySequence(Qt.Key_Down), self).activated.connect(self.select_next_case)
        QShortcut(QKeySequence(Qt.Key_1), self).activated.connect(lambda: self.set_orthographic_view("occlusal"))
        QShortcut(QKeySequence(Qt.Key_2), self).activated.connect(lambda: self.set_orthographic_view("buccal"))
        QShortcut(QKeySequence(Qt.Key_3), self).activated.connect(lambda: self.set_orthographic_view("lingual"))
        QShortcut(QKeySequence(Qt.Key_H), self).activated.connect(self.hide_hovered_label)
        QShortcut(QKeySequence("Shift+H"), self).activated.connect(self.isolate_hovered_label)
        QShortcut(QKeySequence(Qt.Key_A), self).activated.connect(self.show_all_labels)
        QShortcut(QKeySequence(Qt.Key_C), self).activated.connect(self.toggle_brush_lock_mode)
        QShortcut(QKeySequence(Qt.Key_M), self).activated.connect(self.toggle_magic_wand_mode)
        QShortcut(QKeySequence(Qt.Key_F2), self).activated.connect(self.toggle_loop_fill_mode)
        QShortcut(QKeySequence(Qt.Key_Return), self).activated.connect(self.close_current_loop_fill)
        QShortcut(QKeySequence(Qt.Key_Enter), self).activated.connect(self.close_current_loop_fill)
        QShortcut(QKeySequence(Qt.Key_Space), self).activated.connect(self.apply_loop_fill_from_hovered)
        QShortcut(QKeySequence(Qt.Key_Backspace), self).activated.connect(self.undo_last_loop_fill_point)
        QShortcut(QKeySequence(Qt.Key_Escape), self).activated.connect(self.reset_loop_fill_session)
        QShortcut(QKeySequence(Qt.Key_S), self).activated.connect(self.smooth_current_selection)
        QShortcut(QKeySequence("Shift+S"), self).activated.connect(self.toggle_local_smooth_mode)
        QShortcut(QKeySequence.Undo, self).activated.connect(self.handle_undo_shortcut)
        QShortcut(QKeySequence.Redo, self).activated.connect(self.redo_last_action)
        QShortcut(QKeySequence.Save, self).activated.connect(self.save_current_case)

    def eventFilter(self, watched: object, event: QEvent) -> bool:
        if watched is self.scene.widget:
            interactor = self.scene.widget.GetRenderWindow().GetInteractor()
            if event.type() == QEvent.MouseMove:
                if self.is_brush_stroking:
                    self._apply_brush_at_event(event)
                    return True
                self._handle_scene_mouse_move(event)
                if self._f2_right_drag_rotating:
                    interactor.SetEventInformationFlipY(int(event.pos().x()), int(event.pos().y()), 0, 0, "0", 0, None)
                    interactor.InvokeEvent("MouseMoveEvent")
                    return True
            elif event.type() == QEvent.Leave:
                if self.is_brush_stroking:
                    self._finish_brush_stroke()
                if self._f2_right_drag_rotating:
                    interactor.SetEventInformationFlipY(0, 0, 0, 0, "0", 0, None)
                    interactor.InvokeEvent("LeftButtonReleaseEvent")
                    self._f2_right_drag_rotating = False
                self.scene.update_brush_cursor((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.current_brush_radius, visible=False)
                self.scene.render()
            elif event.type() == QEvent.Wheel:
                if self._handle_brush_radius_wheel(event):
                    return True
            elif event.type() == QEvent.MouseButtonPress:
                if self.loop_fill_mode and event.button() == Qt.RightButton:
                    interactor.SetEventInformationFlipY(int(event.pos().x()), int(event.pos().y()), 0, 0, "0", 0, None)
                    interactor.InvokeEvent("LeftButtonPressEvent")
                    self._f2_right_drag_rotating = True
                    return True
                if event.button() == Qt.LeftButton and (event.modifiers() & Qt.AltModifier):
                    if self._handle_eyedropper_pick(event):
                        return True
                if event.button() == Qt.LeftButton and self.loop_fill_mode and not (event.modifiers() & (Qt.AltModifier | Qt.ShiftModifier | Qt.ControlModifier)):
                    if self._handle_loop_fill_click(event):
                        return True
                if event.button() == Qt.LeftButton and (((event.modifiers() & Qt.ShiftModifier) or self.brush_lock_mode or self.local_smooth_mode) and not self.magic_wand_mode and not self.loop_fill_mode):
                    self._start_brush_stroke()
                    self._handle_scene_mouse_move(event)
                    self._apply_brush_at_event(event)
                    return True
                if event.button() == Qt.LeftButton and self.magic_wand_mode:
                    if self._handle_magic_wand_pick(event):
                        return True
            elif event.type() == QEvent.MouseButtonRelease:
                if self.loop_fill_mode and event.button() == Qt.RightButton and self._f2_right_drag_rotating:
                    interactor.SetEventInformationFlipY(int(event.pos().x()), int(event.pos().y()), 0, 0, "0", 0, None)
                    interactor.InvokeEvent("LeftButtonReleaseEvent")
                    self._f2_right_drag_rotating = False
                    return True
                if event.button() == Qt.LeftButton and self.is_brush_stroking:
                    self._finish_brush_stroke()
                    return True
        return super().eventFilter(watched, event)

    def _handle_scene_mouse_move(self, event: QEvent) -> None:
        if self.current_case is None or self.current_mesh_index is None:
            if self._last_hover_state is not None:
                self.scene.update_brush_cursor((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.current_brush_radius, visible=False)
                self.scene.render()
                self._last_hover_state = None
            return

        if event.buttons() and not self.is_brush_stroking:
            return

        display_x = int(event.pos().x())
        display_y = int(self.scene.widget.height() - event.pos().y())
        vertex_id = self.scene.pick_vertex(display_x, display_y)
        self.current_case.set_hovered_vertex(vertex_id)

        is_eyedropper_hover = bool(event.modifiers() & Qt.AltModifier)
        cursor_mode = "eyedropper" if is_eyedropper_hover else "brush"
        hover_state = (
            None if vertex_id is None else int(vertex_id),
            cursor_mode,
            round(float(self.current_brush_radius), 4),
        )
        if self._last_hover_state == hover_state:
            return

        self._last_hover_state = hover_state

        if vertex_id is None:
            self.scene.update_brush_cursor((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.current_brush_radius, visible=False)
            self._update_status_bar()
            self.scene.render()
            return

        center = self.current_mesh_index.points[vertex_id]
        normal = self.current_mesh_index.vertex_normals[vertex_id]
        self.scene.update_brush_cursor(center, normal, self.current_brush_radius, visible=True, mode=cursor_mode)

        if is_eyedropper_hover:
            self._update_status_bar(
                f"吸管模式 | 悬浮顶点: {vertex_id} | 将提取标签: {self.current_case.hovered_label}"
            )
        else:
            self._update_status_bar(
                f"悬浮顶点: {vertex_id} | 悬浮标签: {self.current_case.hovered_label} | 当前画笔: {self.current_brush_label}"
            )
        self.scene.render()

    def _handle_eyedropper_pick(self, event: QEvent) -> bool:
        if self.current_case is None:
            return False

        display_x = int(event.pos().x())
        display_y = int(self.scene.widget.height() - event.pos().y())
        vertex_id = self.scene.pick_vertex(display_x, display_y)
        if vertex_id is None:
            return False

        self.current_case.set_hovered_vertex(vertex_id)
        picked_label = int(self.current_case.hovered_label)
        self.current_brush_label = picked_label
        self.current_case.set_brush_label(picked_label)

        if picked_label == 0:
            self.fdi_panel.set_current_label(None)
        else:
            self.fdi_panel.set_current_label(picked_label)

        self._sync_brush_ui()
        self._append_info(f"吸管取色成功：顶点 {vertex_id} -> 标签 {picked_label}")
        self._update_status_bar(f"吸管已切换当前画笔为标签 {picked_label}")
        return True

    def toggle_brush_lock_mode(self) -> None:
        self.brush_lock_mode = not self.brush_lock_mode
        if self.brush_lock_mode:
            self.local_smooth_mode = False
            self.magic_wand_mode = False
            self.magic_wand_selection = None
            self.loop_fill_mode = False
            self.reset_loop_fill_session()
        self._sync_mode_buttons()
        self._sync_brush_ui()
        state = "开启" if self.brush_lock_mode else "关闭"
        self._append_info(f"涂抹模式已{state}")
        self._update_status_bar(f"涂抹模式已{state}")

    def toggle_local_smooth_mode(self) -> None:
        self.local_smooth_mode = not self.local_smooth_mode
        if self.local_smooth_mode:
            self.brush_lock_mode = False
            self.magic_wand_mode = False
            self.magic_wand_selection = None
            self.loop_fill_mode = False
            self.reset_loop_fill_session()
        self._sync_mode_buttons()
        self._sync_brush_ui()
        state = "开启" if self.local_smooth_mode else "关闭"
        self._append_info(f"局部平滑模式已{state}")
        self._update_status_bar(f"局部平滑模式已{state}")

    def toggle_magic_wand_mode(self) -> None:
        self.magic_wand_mode = not self.magic_wand_mode
        if self.magic_wand_mode:
            self.brush_lock_mode = False
            self.loop_fill_mode = False
            self.reset_loop_fill_session()
        else:
            self.magic_wand_selection = None
            if hasattr(self.scene, "clear_selection_overlay"):
                self.scene.clear_selection_overlay()
        self._sync_mode_buttons()
        self._sync_brush_ui()
        state = "开启" if self.magic_wand_mode else "关闭"
        self._append_info(f"魔棒模式已{state}")
        self._update_status_bar(f"魔棒模式已{state}")

    def toggle_loop_fill_mode(self) -> None:
        self.loop_fill_mode = not self.loop_fill_mode
        if self.loop_fill_mode:
            self.brush_lock_mode = False
            self.magic_wand_mode = False
            self.magic_wand_selection = None
            self.loop_fill_session = LoopFillSession()
        else:
            self.reset_loop_fill_session()
        self._sync_mode_buttons()
        self._sync_brush_ui()
        state = "开启" if self.loop_fill_mode else "关闭"
        self._append_info(f"线框闭合填充模式已{state}")
        self._update_status_bar(f"线框闭合填充模式已{state}")

    def reset_loop_fill_session(self) -> None:
        self.loop_fill_session = LoopFillSession()
        if hasattr(self.scene, "clear_loop_fill_overlay"):
            self.scene.clear_loop_fill_overlay()
        self._sync_mode_buttons()
        self._update_status_bar("已重置线框路径")

    def _build_front_editable_mask(self, seed_vertex: int) -> np.ndarray:
        if self.current_mesh_index is None:
            return np.empty(0, dtype=bool)

        total_vertices = len(self.current_mesh_index.points)
        if total_vertices == 0:
            return np.empty(0, dtype=bool)

        mask = np.zeros(total_vertices, dtype=bool)
        if seed_vertex < 0 or seed_vertex >= total_vertices:
            return mask

        camera_position = np.asarray(self.scene.renderer.GetActiveCamera().GetPosition(), dtype=np.float64)
        candidate_vertices = np.arange(total_vertices, dtype=np.int32)
        visible_candidates = self.current_mesh_index.filter_by_view_direction(
            candidate_vertices,
            camera_position=camera_position,
            min_view_dot=0.18,
        )
        if visible_candidates.size == 0:
            mask[int(seed_vertex)] = True
            return mask

        front_candidates = self.current_mesh_index.filter_by_normal_angle(
            visible_candidates,
            reference_vertex=int(seed_vertex),
            max_angle_degrees=85.0,
        )
        if front_candidates.size == 0:
            front_candidates = np.asarray([int(seed_vertex)], dtype=np.int32)

        seed_point = self.current_mesh_index.points[int(seed_vertex)]
        view_vector = camera_position - seed_point
        view_length = float(np.linalg.norm(view_vector))
        if view_length <= 1e-12:
            view_vector = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            view_vector = view_vector / view_length

        seed_neighbors = self.current_mesh_index.vertex_neighbors[int(seed_vertex)]
        if len(seed_neighbors) == 0:
            seed_scale = 1.0
        else:
            neighbor_points = self.current_mesh_index.points[np.asarray(seed_neighbors, dtype=np.int32)]
            neighbor_distances = np.linalg.norm(neighbor_points - seed_point[None, :], axis=1)
            valid_distances = neighbor_distances[neighbor_distances > 1e-9]
            if valid_distances.size == 0:
                seed_scale = 1.0
            else:
                seed_scale = float(np.median(valid_distances))

        candidate_points = self.current_mesh_index.points[front_candidates]
        depth_delta = np.abs(np.einsum("ij,j->i", candidate_points - seed_point[None, :], view_vector))
        depth_band = max(seed_scale * 12.0, float(self.current_brush_radius) * 4.0, 4.0)
        front_candidates = front_candidates[depth_delta <= depth_band]
        if front_candidates.size == 0:
            front_candidates = np.asarray([int(seed_vertex)], dtype=np.int32)

        candidate_mask = np.zeros(total_vertices, dtype=bool)
        candidate_mask[front_candidates] = True
        candidate_mask[int(seed_vertex)] = True

        stack = [int(seed_vertex)]
        while stack:
            current_vertex = stack.pop()
            if mask[current_vertex]:
                continue
            mask[current_vertex] = True
            for neighbor in self.current_mesh_index.vertex_neighbors[current_vertex]:
                neighbor = int(neighbor)
                if not candidate_mask[neighbor] or mask[neighbor]:
                    continue
                stack.append(neighbor)

        if not np.any(mask):
            mask[int(seed_vertex)] = True

        editable_mask = np.zeros(total_vertices, dtype=bool)
        editable_vertices = self._filter_editable_vertices(np.flatnonzero(mask))
        if editable_vertices.size > 0:
            editable_mask[editable_vertices] = True
        editable_mask[int(seed_vertex)] = True
        return editable_mask

    def undo_last_loop_fill_point(self) -> None:
        if self.current_mesh_index is None:
            return
        if not self.loop_fill_session.control_vertices:
            self._update_status_bar("没有可撤销的线框点")
            return

        remaining_vertices = [int(v) for v in self.loop_fill_session.control_vertices[:-1]]
        new_session = LoopFillSession()
        for vertex_id in remaining_vertices:
            allowed_mask = self._build_front_editable_mask(int(vertex_id))
            new_session = add_loop_fill_control_vertex(
                new_session,
                vertex_id,
                self.current_mesh_index,
                allowed_mask=allowed_mask,
            )
        self.loop_fill_session = new_session
        self._update_loop_fill_visualization()
        self._sync_mode_buttons()
        self._update_status_bar(f"已撤销一个线框点，剩余 {len(self.loop_fill_session.control_vertices)} 个")

    def close_current_loop_fill(self) -> None:
        if not self.loop_fill_mode:
            self._update_status_bar("请先开启线框闭合填充模式")
            return
        if len(self.loop_fill_session.control_vertices) < 3:
            self._update_status_bar("至少需要 3 个点才能闭合线框")
            return
        close_seed = int(self.loop_fill_session.control_vertices[-1])
        allowed_mask = self._build_front_editable_mask(close_seed)
        self.loop_fill_session = close_loop_fill_session(
            self.loop_fill_session,
            self.current_mesh_index,
            allowed_mask=allowed_mask,
        )
        self._update_loop_fill_visualization()
        self._sync_mode_buttons()
        self._append_info("线框已闭合，请点击内部区域或使用“填充当前悬浮点”完成填充")
        self._update_status_bar("线框已闭合，请指定内部种子点")

    def apply_loop_fill_from_hovered(self) -> None:
        if self.current_case is None or self.current_case.hovered_vertex_id is None:
            self._update_status_bar("请先把鼠标悬浮到线框内部区域")
            return
        hovered_vertex = int(self.current_case.hovered_vertex_id)
        if self._filter_editable_vertices(np.asarray([hovered_vertex], dtype=np.int32)).size == 0:
            self._update_status_bar("当前悬浮点已隐藏或不可编辑，请先显示后再填充")
            return
        self._apply_loop_fill_from_seed(hovered_vertex)

    def _handle_loop_fill_click(self, event: QEvent) -> bool:
        if self.current_case is None or self.current_mesh_index is None:
            return False

        display_x = int(event.pos().x())
        display_y = int(self.scene.widget.height() - event.pos().y())
        vertex_id = self.scene.pick_vertex(display_x, display_y)
        if vertex_id is None:
            return False

        if not self.loop_fill_session.closed:
            allowed_mask = self._build_front_editable_mask(int(vertex_id))
            self.loop_fill_session = add_loop_fill_control_vertex(
                self.loop_fill_session,
                int(vertex_id),
                self.current_mesh_index,
                allowed_mask=allowed_mask,
            )
            self._update_loop_fill_visualization()
            self._sync_mode_buttons()
            self._update_status_bar(f"线框已添加点 {len(self.loop_fill_session.control_vertices)} / 至少 3 个")
            return True

        return self._apply_loop_fill_from_seed(int(vertex_id))

    def _apply_loop_fill_from_seed(self, seed_vertex: int) -> bool:
        if self.current_case is None or self.current_mesh_index is None:
            return False
        if not self.loop_fill_session.closed:
            self._update_status_bar("请先闭合线框，再指定内部种子点")
            return False
        if not self._is_target_label_editable(self.current_brush_label):
            self._update_status_bar(f"当前目标牙位 {self.current_brush_label} 已隐藏，请先显示后再填充")
            return False

        allowed_mask = self._build_front_editable_mask(int(seed_vertex))
        preview = preview_loop_fill_region(
            self.current_mesh_index,
            self.current_case.labels,
            self.loop_fill_session,
            int(seed_vertex),
            allowed_mask=allowed_mask,
        )
        fill_vertices = self._filter_editable_vertices(preview.suggested_fill_vertices)
        if fill_vertices.size == 0:
            self._update_status_bar("线框填充失败：未找到可填充区域")
            return False

        result = replace_vertices_label(
            self.current_case.labels,
            fill_vertices,
            self.current_brush_label,
        )
        if result.is_empty():
            self._update_status_bar("线框填充：区域标签已经是当前目标标签")
            self.reset_loop_fill_session()
            return False

        self.current_case.dirty = True
        self.current_history.push(
            LabelEditAction.create(
                vertex_indices=result.vertex_indices,
                before_labels=result.before_labels,
                after_labels=result.after_labels,
                description="线框闭合填充",
            )
        )
        self.scene.apply_partial_label_colors(self.current_case.labels, result.vertex_indices)
        self.scene.refresh_label_actors()
        self.scene.render()
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self._refresh_case_summary()
        self.btn_save.setEnabled(True)
        self._sync_history_buttons()
        self._append_info(f"线框填充完成：修改 {len(result.vertex_indices)} 个顶点")
        self._update_status_bar(f"线框填充完成：修改 {len(result.vertex_indices)} 个顶点")
        self.reset_loop_fill_session()
        return True

    def _update_loop_fill_visualization(self) -> None:
        if self.current_mesh_index is None or not self.loop_fill_session.path_vertices:
            if hasattr(self.scene, "clear_loop_fill_overlay"):
                self.scene.clear_loop_fill_overlay()
            return

        path_indices = np.asarray(self.loop_fill_session.path_vertices, dtype=np.int32)
        path_points = self.current_mesh_index.points[path_indices]
        if hasattr(self.scene, "update_loop_fill_overlay"):
            self.scene.update_loop_fill_overlay(path_points)

    def _handle_magic_wand_pick(self, event: QEvent) -> bool:
        if self.current_case is None or self.current_mesh_index is None:
            return False

        display_x = int(event.pos().x())
        display_y = int(self.scene.widget.height() - event.pos().y())
        vertex_id = self.scene.pick_vertex(display_x, display_y)
        if vertex_id is None:
            return False

        selection = select_magic_wand_component(self.current_mesh_index, self.current_case.labels, vertex_id)
        filtered_indices = self._filter_editable_vertices(selection.vertex_indices)
        if filtered_indices.size == 0:
            self.magic_wand_selection = None
            self._update_status_bar("魔棒未选中有效非牙龈连通域")
            return False

        selection.vertex_indices = filtered_indices
        self.magic_wand_selection = selection
        if hasattr(self.scene, "update_selection_overlay"):
            self.scene.update_selection_overlay(selection.vertex_indices)
        self._append_info(
            f"魔棒选中：标签 {selection.label}，连通域顶点数 {len(selection.vertex_indices)}，请点击目标牙位执行替换"
        )
        self._update_status_bar(
            f"魔棒已选中标签 {selection.label} 的连通域，共 {len(selection.vertex_indices)} 个顶点"
        )
        return True

    def _apply_magic_wand_replace(self, target_label: int) -> bool:
        if self.current_case is None or self.magic_wand_selection is None:
            return False
        if not self._is_target_label_editable(target_label):
            self._update_status_bar(f"目标牙位 {target_label} 已隐藏，请先显示后再替换")
            self.magic_wand_selection = None
            return False

        editable_indices = self._filter_editable_vertices(self.magic_wand_selection.vertex_indices)
        if editable_indices.size == 0:
            self.magic_wand_selection = None
            self._update_status_bar("魔棒替换失败：当前选区都已隐藏")
            return False

        result = replace_vertices_label(
            self.current_case.labels,
            editable_indices,
            target_label,
        )
        if result.is_empty():
            self.magic_wand_selection = None
            return False

        self.current_case.dirty = True
        self.current_history.push(
            LabelEditAction.create(
                vertex_indices=result.vertex_indices,
                before_labels=result.before_labels,
                after_labels=result.after_labels,
                description="魔棒替换",
            )
        )
        self.scene.apply_partial_label_colors(self.current_case.labels, result.vertex_indices)
        self.scene.refresh_label_actors()
        self.scene.render()
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self._refresh_case_summary()
        self.btn_save.setEnabled(True)
        self._append_info(
            f"魔棒替换完成：{len(result.vertex_indices)} 个顶点 -> 标签 {target_label}"
        )
        self._update_status_bar(
            f"魔棒替换完成：{len(result.vertex_indices)} 个顶点 -> 标签 {target_label}"
        )
        self.magic_wand_selection = None
        if hasattr(self.scene, "clear_selection_overlay"):
            self.scene.clear_selection_overlay()
        return True

    def _start_brush_stroke(self) -> None:
        self.is_brush_stroking = True
        self.stroke_original_labels = {}

    def _finish_brush_stroke(self) -> None:
        if not self.is_brush_stroking:
            return

        self.is_brush_stroking = False
        if self.current_case is None or not self.stroke_original_labels:
            self.stroke_original_labels = {}
            return

        vertex_indices = np.asarray(sorted(self.stroke_original_labels.keys()), dtype=np.int32)
        before_labels = np.asarray(
            [self.stroke_original_labels[int(index)] for index in vertex_indices],
            dtype=np.int32,
        )
        after_labels = self.current_case.labels[vertex_indices].copy()

        action = LabelEditAction.create(
            vertex_indices=vertex_indices,
            before_labels=before_labels,
            after_labels=after_labels,
            description="笔刷涂抹",
        )
        self.current_history.push(action)
        self.btn_save.setEnabled(True)
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self.scene.refresh_label_actors()
        self.scene.render()
        self._refresh_case_summary()
        self._append_info(f"笔刷完成：修改 {len(vertex_indices)} 个顶点")
        self._update_status_bar(f"笔刷完成：修改 {len(vertex_indices)} 个顶点")
        self.stroke_original_labels = {}

    def _apply_brush_at_event(self, event: QEvent) -> bool:
        if self.current_case is None or self.current_mesh_index is None:
            return False
        if not self.local_smooth_mode and not self._is_target_label_editable(self.current_brush_label):
            self._update_status_bar(f"当前目标牙位 {self.current_brush_label} 已隐藏，请先显示后再涂抹")
            return False

        display_x = int(event.pos().x())
        display_y = int(self.scene.widget.height() - event.pos().y())
        vertex_id = self.scene.pick_vertex(display_x, display_y)
        if vertex_id is None:
            return False

        self.current_case.set_hovered_vertex(vertex_id)
        brush_vertices = self._collect_brush_vertices(vertex_id)
        if brush_vertices.size == 0:
            return False

        center = self.current_mesh_index.points[vertex_id]
        normal = self.current_mesh_index.vertex_normals[vertex_id]
        self.scene.update_brush_cursor(center, normal, self.current_brush_radius, visible=True, mode="brush")

        if self.local_smooth_mode:
            return self._apply_local_smooth_vertices(brush_vertices)

        before_labels = self.current_case.labels[brush_vertices].copy()
        changed_mask = before_labels != self.current_brush_label
        if not np.any(changed_mask):
            return False

        changed_indices = brush_vertices[changed_mask]
        changed_before_labels = before_labels[changed_mask]
        for vertex_index, before_label in zip(changed_indices.tolist(), changed_before_labels.tolist()):
            if int(vertex_index) not in self.stroke_original_labels:
                self.stroke_original_labels[int(vertex_index)] = int(before_label)

        self.current_case.apply_label_to_vertices(changed_indices, self.current_brush_label)
        self.scene.apply_partial_label_colors(self.current_case.labels, changed_indices)
        self.btn_save.setEnabled(True)
        self.scene.render()
        return True

    def _apply_local_smooth_vertices(self, focus_vertices: np.ndarray) -> bool:
        if self.current_case is None or self.current_mesh_index is None:
            return False

        result = smooth_boundary_majority_vote(
            self.current_mesh_index,
            self.current_case.labels,
            focus_vertices,
            locked_label=None,
            iterations=1,
        )
        filtered_indices, filtered_before, filtered_after = self._filter_result_hidden_targets(
            result.vertex_indices,
            result.before_labels,
            result.after_labels,
        )
        if filtered_indices.size == 0:
            return False

        result.vertex_indices = filtered_indices
        result.before_labels = filtered_before
        result.after_labels = filtered_after

        for vertex_index, before_label in zip(result.vertex_indices.tolist(), result.before_labels.tolist()):
            if int(vertex_index) not in self.stroke_original_labels:
                self.stroke_original_labels[int(vertex_index)] = int(before_label)

        self.current_case.dirty = True
        self.scene.apply_partial_label_colors(self.current_case.labels, result.vertex_indices)
        self.btn_save.setEnabled(True)
        self.scene.render()
        return True

    def _collect_brush_vertices(self, seed_vertex: int) -> np.ndarray:
        if self.current_mesh_index is None:
            return np.empty(0, dtype=np.int32)

        center = self.current_mesh_index.points[int(seed_vertex)]
        candidates = self.current_mesh_index.query_radius(center, self.current_brush_radius)
        if candidates.size == 0:
            return candidates

        candidates = self.current_mesh_index.filter_by_normal_angle(candidates, seed_vertex, max_angle_degrees=65.0)
        if candidates.size == 0:
            return candidates

        if self.scene.render_polydata is not None:
            camera_position = np.asarray(self.scene.renderer.GetActiveCamera().GetPosition(), dtype=np.float64)
            candidates = self.current_mesh_index.filter_by_view_direction(
                candidates,
                camera_position=camera_position,
                min_view_dot=0.18,
            )
            if candidates.size == 0:
                return candidates

        candidate_set = {int(index) for index in candidates.tolist()}
        pending = [int(seed_vertex)]
        visited = set()
        connected = []

        while pending:
            current = pending.pop()
            if current in visited or current not in candidate_set:
                continue
            visited.add(current)
            connected.append(current)

            for neighbor in self.current_mesh_index.vertex_neighbors[current]:
                neighbor = int(neighbor)
                if neighbor in visited or neighbor not in candidate_set:
                    continue
                pending.append(neighbor)

        connected_indices = np.asarray(connected, dtype=np.int32)
        return self._filter_editable_vertices(connected_indices)

    def _filter_editable_vertices(self, vertex_indices: np.ndarray) -> np.ndarray:
        if self.current_case is None:
            return np.empty(0, dtype=np.int32)

        indices = np.asarray(vertex_indices, dtype=np.int32)
        if indices.size == 0:
            return indices

        current_labels = self.current_case.labels[indices]
        if not self.current_case.visible_labels:
            return np.empty(0, dtype=np.int32)

        visible_array = np.asarray(sorted(self.current_case.visible_labels), dtype=np.int32)
        keep_mask = np.isin(current_labels, visible_array)
        return indices[keep_mask]

    def _is_target_label_editable(self, label: int) -> bool:
        if self.current_case is None:
            return False
        label = int(label)
        return label in self.current_case.visible_labels

    def _filter_result_hidden_targets(self, vertex_indices: np.ndarray, before_labels: np.ndarray, after_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.current_case is None:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )

        indices = np.asarray(vertex_indices, dtype=np.int32)
        before = np.asarray(before_labels, dtype=np.int32)
        after = np.asarray(after_labels, dtype=np.int32)
        if indices.size == 0:
            return indices, before, after

        if not self.current_case.visible_labels:
            self.current_case.labels[indices] = before
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )

        visible_array = np.asarray(sorted(self.current_case.visible_labels), dtype=np.int32)
        keep_mask = np.isin(after, visible_array)
        blocked_mask = ~keep_mask
        if np.any(blocked_mask):
            self.current_case.labels[indices[blocked_mask]] = before[blocked_mask]
        return indices[keep_mask], before[keep_mask], after[keep_mask]

    def select_data_folder(self) -> None:
        if not self._ensure_safe_to_leave_current_case():
            return

        directory = QFileDialog.getExistingDirectory(self, "选择包含 OBJ/JSON 的主目录")
        if not directory:
            return

        try:
            cases = self.case_repository.scan(directory)
        except Exception as exc:
            QMessageBox.critical(self, "扫描失败", str(exc))
            return

        self.lbl_folder.setText(directory)
        self._populate_case_list(cases)
        self.scene.clear()
        self.current_case_entry = None

        if cases:
            self.list_widget.setCurrentRow(0)
            self._append_info(f"已扫描目录，共发现 {len(cases)} 个有效病例。")
        else:
            self.info_display.setPlainText("未找到成对的 .obj 和 .json 文件。")
            self._update_status_bar("未找到可用病例")

    def _populate_case_list(self, cases: list[CaseEntry]) -> None:
        self.list_widget.clear()
        for case_entry in cases:
            self.list_widget.addItem(case_entry.relative_path)
        self.lbl_case_count.setText(f"病例数: {len(cases)}")

    def on_case_selected(self, row: int) -> None:
        if row < 0 or row >= self.case_repository.count():
            self.current_case_entry = None
            self.current_case_row = -1
            self.current_case = None
            self.current_mesh_index = None
            self._update_status_bar()
            return

        previous_index = self.case_repository.current_index
        if previous_index != -1 and row != previous_index:
            if not self._ensure_safe_to_leave_current_case():
                self.list_widget.blockSignals(True)
                self.list_widget.setCurrentRow(previous_index)
                self.list_widget.blockSignals(False)
                return

        case_entry = self.case_repository.set_current_index(row)
        self.current_case_entry = case_entry
        self.current_case_row = row

        try:
            mesh_data = load_obj_mesh(case_entry.obj_path)
            annotation_data = load_annotation_json(case_entry.json_path, len(mesh_data.points))
            dental_case = DentalCase.from_loaded_data(
                relative_path=case_entry.relative_path,
                mesh_data=mesh_data,
                annotation_data=annotation_data,
            )
            dental_case.set_brush_label(self.current_brush_label)
            dental_case.set_brush_radius(self.current_brush_radius)

            self.current_case = dental_case
            self.current_mesh_index = MeshIndex.build(dental_case.points, dental_case.faces)
            self.current_history.clear()
            self.loop_fill_session = LoopFillSession()

            self.scene.set_case(dental_case)
            self.fdi_panel.set_existing_labels(dental_case.get_existing_labels())
            self.fdi_panel.set_current_label(self.current_brush_label)
            self.fdi_panel.set_visibility_map({label: True for label in dental_case.visible_labels})
            self.btn_save.setEnabled(True)
            self._sync_brush_ui()

            self._show_case_summary(case_entry, row, dental_case)
            self._update_status_bar(f"当前病例: {case_entry.relative_path}")
        except Exception as exc:
            self.current_case = None
            self.current_mesh_index = None
            self.btn_save.setEnabled(False)
            self.scene.clear()
            self.info_display.setPlainText(f"加载失败:\n{exc}")
            QMessageBox.critical(self, "加载失败", str(exc))

    def _show_case_summary(self, case_entry: CaseEntry, row: int, dental_case: DentalCase) -> None:
        existing_labels = sorted(dental_case.get_existing_labels())
        summary = (
            f"进度: {row + 1} / {self.case_repository.count()}\n"
            f"{'-' * 32}\n"
            f"OBJ: {case_entry.obj_path}\n"
            f"JSON: {case_entry.json_path}\n"
            f"显示名: {case_entry.relative_path}\n"
            f"患者: {dental_case.patient_id}\n"
            f"上下颌: {dental_case.jaw}\n"
            f"顶点数: {dental_case.vertex_count}\n"
            f"面片数: {dental_case.face_count}\n"
            f"检出牙位: {existing_labels}\n"
            f"当前画笔: {self.current_brush_label}\n"
            f"画笔半径: {self.current_brush_radius:.2f}\n"
            f"状态: 已接通基础加载链路，可显示 OBJ + JSON 标注颜色。"
        )
        self.info_display.setPlainText(summary)

    def select_previous_case(self) -> None:
        current_row = self.list_widget.currentRow()
        if current_row > 0:
            self.list_widget.setCurrentRow(current_row - 1)

    def select_next_case(self) -> None:
        current_row = self.list_widget.currentRow()
        if current_row < self.list_widget.count() - 1:
            self.list_widget.setCurrentRow(current_row + 1)

    def set_orthographic_view(self, view_key: str) -> None:
        self.scene.set_orthographic_view(view_key)
        view_name = {
            "occlusal": "咬合面",
            "buccal": "颊侧",
            "lingual": "舌侧",
        }.get(view_key, view_key)
        self._update_status_bar(f"切换到 {view_name} 视图")

    def show_help_dialog(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("软件使用说明")
        dialog.resize(920, 720)

        layout = QVBoxLayout(dialog)
        help_view = QTextEdit(dialog)
        help_view.setReadOnly(True)
        help_view.setPlainText(self._build_help_text())

        close_button = QPushButton("关闭")
        close_button.clicked.connect(dialog.accept)

        layout.addWidget(help_view)
        layout.addWidget(close_button)
        dialog.exec_()

    def _build_help_text(self) -> str:
        return (
            "3D 牙齿二次标注与精修软件 - 使用说明\n"
            "=" * 56 + "\n\n"
            "一、软件作用\n"
            "1. 读取同名配对的 .obj 与 .json。\n"
            "2. 在 3D 视图中查看当前逐顶点 labels 与牙位颜色。\n"
            "3. 修改 labels 后，保存时自动按真实网格拓扑重建 instances。\n"
            "4. 支持笔刷、吸管、魔棒、边缘平滑、局部平滑、孤岛清理、隐藏/孤立显示、线框闭合填充等精修流程。\n\n"
            "二、推荐上手流程（新手版）\n"
            "1. 点击【选择数据目录】导入包含 .obj + .json 的主目录。\n"
            "2. 在左侧病例列表中选择一个病例。\n"
            "3. 在左侧 FDI 面板点击牙位，设置当前画笔标签。\n"
            "4. 先观察右侧 3D 模型颜色与牙位文字是否正确。\n"
            "5. 用【笔刷大小】滑条调节大小；或者在 3D 区按住 Ctrl + 鼠标滚轮调节。当前范围已经压缩到 0.1–2.5，细分仍保留 100 级。\n"
            "6. 按住 Shift + 左键拖拽临时涂抹；或者点击【涂抹模式:开(C)】后直接左键涂抹。\n"
            "7. 笔刷当前会优先限制在当前正面表面邻域，尽量避免穿透去处理对侧。\n"
            "8. 用 Alt + 左键做吸管取色，快速切换当前画笔标签。\n"
            "9. 需要整块替换时，点击【魔棒模式:开(M)】后点模型，再点 FDI 面板目标牙位；当前会同时显示高亮选区。\n"
            "10. 需要清理边缘时，点击【边缘平滑(S)】。\n"
            "11. 需要像涂抹一样只对刷到的局部区域做平滑时，点击【局部平滑:开(Shift+S)】。\n"
            "12. 需要清理碎片孤岛时，点击【孤岛清理】。\n"
            "13. 如果想把误标整块快速改回牙龈，可点 FDI 面板右上角的【牙龈 0】。\n"
            "14. 需要做线框闭合填充时，点击【线框填充:开(F2)】开始点点、闭合，再填充。\n"
            "15. 修改完成后点击【保存(Ctrl+S)】。\n"
            "16. 如果误操作，可点击【撤销(Ctrl+Z)】或【重做(Ctrl+Y)】。\n\n"
            "三、鼠标操作\n"
            "1. 左键拖拽：旋转视角。\n"
            "2. 中键拖拽：平移视角。\n"
            "3. 滚轮滚动：缩放视角。\n"
            "4. Shift + 左键拖拽：临时笔刷涂抹。\n"
            "5. Alt + 左键：吸管，提取当前点标签作为画笔。\n"
            "6. Alt 按住悬浮时，光标会变成更小、更亮的黄色吸管提示圈。\n"
            "7. Ctrl + 鼠标滚轮：调节笔刷大小。\n"
            "8. 开启【涂抹模式】后：左键直接涂抹。\n"
            "9. 开启【魔棒模式】后：左键点击选中同标签物理连通域。\n"
            "10. 开启【线框填充模式】后：左键依次点击添加线框点。\n"
            "11. 开启【线框填充模式】后：右键拖拽用于旋转视角。\n\n"
            "四、顶部按钮说明\n"
            "1. 选择数据目录：扫描包含 .obj + .json 的目录。\n"
            "2. 上一个(↑) / 下一个(↓)：切换病例。\n"
            "3. 保存(Ctrl+S)：保存当前病例 JSON，并重建 instances。\n"
            "4. 撤销(Ctrl+Z)：撤销上一步操作。\n"
            "5. 重做(Ctrl+Y)：恢复刚撤销的操作。\n"
            "6. 咬合面(1) / 颊侧(2) / 舌侧(3)：切换正交视图。\n"
            "7. 全部显示(A)：恢复所有牙位显示。\n"
            "8. 隐藏悬浮牙(H)：隐藏当前鼠标悬浮到的牙位。\n"
            "9. 孤立悬浮牙(Shift+H)：仅显示当前鼠标悬浮牙位。\n"
            "10. 涂抹模式:开/关(C)：切换锁定涂抹模式。\n"
            "11. 魔棒模式:开/关(M)：切换整块连通域选择模式，并高亮显示当前选区。\n"
            "12. 线框填充:开/关(F2)：切换线框闭合填充模式。\n"
            "13. 闭合线框(Enter)：当已经点了至少 3 个点后，闭合当前线框边界。\n"
            "14. 填充当前悬浮点(Space)：闭合线框后，用当前鼠标悬浮点作为内部种子执行填充。\n"
            "15. 撤销线框点(Backspace)：撤销最近一次点点操作。\n"
            "16. 重置线框(Esc)：清空当前线框路径，重新开始。\n"
            "17. 边缘平滑(S)：对当前魔棒选区或悬浮连通域执行一次平滑。\n"
            "18. 局部平滑:开/关(Shift+S)：像涂抹一样只对刷过区域执行平滑。\n"
            "19. 孤岛清理：扫描并清理小型孤岛斑块，自动并入周围主标签。\n"
            "20. 使用说明：打开本帮助窗口。\n"
            "21. 笔刷大小滑条：拖动调节画笔半径（当前范围 0.1–2.5）。\n\n"
            "五、左侧 FDI 面板说明\n"
            "1. 点击牙位按钮：把当前画笔切换到该牙位。\n"
            "2. 右上角新增【牙龈 0】入口，可把误标整块快速改回牙龈。\n"
            "3. 灰显牙位：表示当前病例中暂时没有该牙位，但仍可点选用于补标。\n"
            "4. 牙位下方的小眼睛：控制该牙位显示/隐藏。\n"
            "5. 若魔棒已经选中连通域，再点 FDI 牙位按钮会把整块替换成该牙位。\n\n"
            "六、快捷键总览\n"
            "1. ↑ / ↓：上一个病例 / 下一个病例。\n"
            "2. 1 / 2 / 3：咬合面 / 颊侧 / 舌侧视图。\n"
            "3. Shift + 左键拖拽：临时笔刷涂抹。\n"
            "4. Alt + 左键：吸管取色。\n"
            "5. Ctrl + 鼠标滚轮：调节笔刷大小。\n"
            "6. C：切换【涂抹模式】。\n"
            "7. M：切换【魔棒模式】。\n"
            "8. F2：切换【线框填充模式】。\n"
            "9. Enter：闭合当前线框。\n"
            "10. Space：使用当前悬浮点执行线框填充。\n"
            "11. Backspace：撤销最近一个线框点。\n"
            "12. Esc：重置当前线框。\n"
            "13. S：边缘平滑。\n"
            "14. Shift + S：切换【局部平滑模式】。\n"
            "15. H：隐藏当前悬浮牙位。\n"
            "16. Shift + H：孤立显示当前悬浮牙位。\n"
            "17. A：恢复全部显示。\n"
            "18. Ctrl + Z：撤销。\n"
            "19. Ctrl + Y：重做。\n"
            "20. Ctrl + S：保存。\n\n"
            "七、线框闭合填充工作流\n"
            "1. 点击【线框填充:开(F2)】。\n"
            "2. 在模型上依次左键点出边界点。\n"
            "3. F2 模式下如果要转视角，请改用右键拖拽旋转。\n"
            "4. 当前线框会尽量沿模型表面生成贴面路径，并且会受正常遮挡关系影响。\n"
            "5. 至少 3 个点后，点击【闭合线框(Enter)】。\n"
            "6. 把鼠标移动到你认为在线框内部的区域。\n"
            "7. 点击【填充当前悬浮点(Space)】或按 Space，用当前悬浮点作为内部种子。\n"
            "8. 系统会把线框边界圈住的区域整体替换成当前画笔标签，而不是只改原标签一致的那一块；最终保存时会自动重建 instance。\n"
            "9. 当前路径与填充也会优先限制在当前前侧局部表面，尽量避免穿到对侧。\n"
            "10. 若想重来，点击【重置线框(Esc)】。\n\n"
            "八、当前版本已可用功能\n"
            "1. OBJ+JSON 扫描、加载、显示、保存。\n"
            "2. FDI 画笔选牙位与牙龈 0 快速入口。\n"
            "3. 临时涂抹与锁定涂抹。\n"
            "4. 吸管。\n"
            "5. 隐藏 / 孤立 / 全显。\n"
            "6. 魔棒整块替换 + 选区高亮。\n"
            "7. 边缘平滑。\n"
            "8. 局部平滑模式。\n"
            "9. 孤岛清理。\n"
            "10. 线框闭合填充基础工作流。\n"
            "11. 保存时自动重建 instances。\n"
            "12. 撤销 / 重做 / 手动保存。\n"
            "13. 笔刷大小滑条与 Ctrl+滚轮调半径（0.1–2.5）。\n\n"
            "九、当前版本说明\n"
            "1. 线框闭合填充目前已具备基础工作流和路径显示，但仍可继续增强更高级的测地线路径与更稳定的区域判定。\n"
            "2. 如果想先高效使用，优先掌握：选择目录 -> 选病例 -> 选牙位 -> 调笔刷大小 -> Shift 涂抹 / Alt 吸管 / 魔棒 / 保存。\n"
        )

    def hide_hovered_label(self) -> None:
        if self.current_case is None:
            return
        hovered_vertex_id = self.current_case.hovered_vertex_id
        if hovered_vertex_id is None or hovered_vertex_id < 0:
            return
        label_value = int(self.current_case.hovered_label)
        if label_value < 0:
            return
        self.fdi_panel.hide_label(label_value)
        self.current_case.set_label_visibility(label_value, False)
        self.current_case.set_hovered_vertex(None)
        self._last_hover_state = None
        self.scene.update_brush_cursor((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.current_brush_radius, visible=False)
        self.scene.refresh_visibility()
        self._refresh_case_summary()
        if label_value == 0:
            self._update_status_bar("已隐藏牙龈 0")
        else:
            self._update_status_bar(f"已隐藏牙位 {label_value}")

    def isolate_hovered_label(self) -> None:
        if self.current_case is None:
            return
        label_value = int(self.current_case.hovered_label)
        if label_value <= 0:
            return
        self.fdi_panel.isolate_label(label_value)
        self.current_case.visible_labels = {label_value}
        self.current_case.hidden_labels = {label for label in self.current_case.hidden_labels.union(self.current_case.get_existing_labels()) if label != label_value}
        self.scene.refresh_visibility()
        self._refresh_case_summary()
        self._update_status_bar(f"已孤立显示牙位 {label_value}")

    def show_all_labels(self) -> None:
        self.fdi_panel.show_all_labels()
        if self.current_case is None:
            return
        self.current_case.reset_visibility()
        self.scene.refresh_visibility()
        self._refresh_case_summary()
        self._update_status_bar("已恢复全部显示")

    def _slider_value_to_radius(self, slider_value: int) -> float:
        normalized = (max(1, min(100, int(slider_value))) - 1) / 99.0
        return 0.1 + normalized * 2.4

    def _radius_to_slider_value(self, radius: float) -> int:
        normalized = (max(0.1, min(2.5, float(radius))) - 0.1) / 2.4
        return int(round(normalized * 99.0)) + 1

    def _change_brush_radius(self, delta: float) -> None:
        radius = min(2.5, max(0.1, self.current_brush_radius + float(delta)))
        self.current_brush_radius = radius
        if self.current_case is not None:
            self.current_case.set_brush_radius(radius)
        self._sync_brush_ui()
        self._update_status_bar(f"笔刷大小已调整为 {radius:.2f}")

    def _handle_brush_radius_wheel(self, event: QEvent) -> bool:
        modifiers = event.modifiers()
        if not (modifiers & Qt.ControlModifier):
            return False
        delta = event.angleDelta().y()
        if delta == 0:
            return False
        slider_step = 1 if delta > 0 else -1
        next_slider_value = max(
            self.slider_brush_radius.minimum(),
            min(self.slider_brush_radius.maximum(), self.slider_brush_radius.value() + slider_step),
        )
        self.on_brush_radius_slider_changed(next_slider_value)
        return True

    def on_brush_radius_slider_changed(self, slider_value: int) -> None:
        radius = self._slider_value_to_radius(slider_value)
        self.current_brush_radius = radius
        if self.current_case is not None:
            self.current_case.set_brush_radius(radius)
        self._sync_brush_ui()
        self._update_status_bar(f"笔刷大小已调整为 {radius:.2f}")

    def on_fdi_label_selected(self, label_value: int) -> None:
        self.current_brush_label = int(label_value)
        if self.current_case is not None:
            self.current_case.set_brush_label(self.current_brush_label)
            if self.magic_wand_selection is not None:
                self._apply_magic_wand_replace(self.current_brush_label)
        self._sync_brush_ui()
        self._update_status_bar(f"当前画笔牙位: {self.current_brush_label}")

    def on_visibility_changed(self, label_value: int, visible: bool) -> None:
        if self.current_case is not None:
            self.current_case.set_label_visibility(label_value, visible)
            self.scene.refresh_visibility()
            self._refresh_case_summary()
        state = "显示" if visible else "隐藏"
        self._update_status_bar(f"牙位 {label_value}: {state}")

    def smooth_current_selection(self) -> None:
        if self.current_case is None or self.current_mesh_index is None:
            return

        focus_vertices = np.empty(0, dtype=np.int32)
        locked_label: int | None = None

        if self.magic_wand_selection is not None and self.magic_wand_selection.vertex_indices.size > 0:
            focus_vertices = self._filter_editable_vertices(self.magic_wand_selection.vertex_indices)
            locked_label = int(self.magic_wand_selection.label)
        elif self.current_case.hovered_vertex_id is not None and self.current_case.hovered_vertex_id >= 0:
            hovered_vertex = int(self.current_case.hovered_vertex_id)
            selection = select_magic_wand_component(
                self.current_mesh_index,
                self.current_case.labels,
                hovered_vertex,
            )
            if selection.vertex_indices.size > 0:
                focus_vertices = self._filter_editable_vertices(selection.vertex_indices)
                locked_label = int(selection.label)

        if focus_vertices.size == 0:
            self._update_status_bar("边缘平滑失败：没有可用选区")
            return

        result = smooth_boundary_majority_vote(
            self.current_mesh_index,
            self.current_case.labels,
            focus_vertices,
            locked_label=locked_label,
            iterations=1,
        )
        filtered_indices, filtered_before, filtered_after = self._filter_result_hidden_targets(
            result.vertex_indices,
            result.before_labels,
            result.after_labels,
        )
        if filtered_indices.size == 0:
            self._update_status_bar("边缘平滑：当前选区无需调整")
            return

        result.vertex_indices = filtered_indices
        result.before_labels = filtered_before
        result.after_labels = filtered_after

        self.current_case.dirty = True
        self.current_history.push(
            LabelEditAction.create(
                vertex_indices=result.vertex_indices,
                before_labels=result.before_labels,
                after_labels=result.after_labels,
                description="边缘平滑",
            )
        )
        self.scene.apply_partial_label_colors(self.current_case.labels, result.vertex_indices)
        self.scene.refresh_label_actors()
        self.scene.render()
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self._refresh_case_summary()
        self.btn_save.setEnabled(True)
        self._sync_history_buttons()
        self._append_info(f"边缘平滑完成：调整 {len(result.vertex_indices)} 个顶点")
        self._update_status_bar(f"边缘平滑完成：调整 {len(result.vertex_indices)} 个顶点")

    def run_despeckle(self) -> None:
        if self.current_case is None or self.current_mesh_index is None:
            return

        result = despeckle_small_components(
            self.current_mesh_index,
            self.current_case.labels,
            max_component_size=50,
        )
        filtered_indices, filtered_before, filtered_after = self._filter_result_hidden_targets(
            result.vertex_indices,
            result.before_labels,
            result.after_labels,
        )
        if filtered_indices.size == 0:
            self._update_status_bar("孤岛清理：未发现需要清理的小型斑块")
            return

        result.vertex_indices = filtered_indices
        result.before_labels = filtered_before
        result.after_labels = filtered_after

        self.current_case.dirty = True
        self.current_history.push(
            LabelEditAction.create(
                vertex_indices=result.vertex_indices,
                before_labels=result.before_labels,
                after_labels=result.after_labels,
                description="孤岛清理",
            )
        )
        self.scene.apply_partial_label_colors(self.current_case.labels, result.vertex_indices)
        self.scene.refresh_label_actors()
        self.scene.render()
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self._refresh_case_summary()
        self.btn_save.setEnabled(True)
        self._sync_history_buttons()
        self._append_info(f"孤岛清理完成：调整 {len(result.vertex_indices)} 个顶点")
        self._update_status_bar(f"孤岛清理完成：调整 {len(result.vertex_indices)} 个顶点")

    def handle_undo_shortcut(self) -> None:
        if self.loop_fill_mode and self.loop_fill_session.control_vertices:
            self.undo_last_loop_fill_point()
            return
        self.undo_last_action()

    def undo_last_action(self) -> None:
        if self.current_case is None:
            return

        action = self.current_history.undo(self.current_case.labels)
        if action is None:
            self._update_status_bar("没有可撤销的操作")
            return

        self.current_case.dirty = self.current_history.is_dirty()
        self.scene.apply_partial_label_colors(self.current_case.labels, action.vertex_indices)
        self.scene.refresh_label_actors()
        self.scene.render()
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self._refresh_case_summary()
        self._sync_history_buttons()
        self._append_info(f"已撤销：{action.description or '一次操作'}")
        self._update_status_bar(f"已撤销：{action.description or '一次操作'}")

    def redo_last_action(self) -> None:
        if self.current_case is None:
            return

        action = self.current_history.redo(self.current_case.labels)
        if action is None:
            self._update_status_bar("没有可恢复的操作")
            return

        self.current_case.dirty = self.current_history.is_dirty()
        self.scene.apply_partial_label_colors(self.current_case.labels, action.vertex_indices)
        self.scene.refresh_label_actors()
        self.scene.render()
        self.fdi_panel.set_existing_labels(self.current_case.get_existing_labels())
        self._refresh_case_summary()
        self._sync_history_buttons()
        self._append_info(f"已恢复：{action.description or '一次操作'}")
        self._update_status_bar(f"已恢复：{action.description or '一次操作'}")

    def save_current_case(self) -> bool:
        if self.current_case is None:
            return False

        try:
            instances = self.current_case.rebuild_instances()
            save_annotation_json(
                json_path=self.current_case.json_path,
                patient_id=self.current_case.patient_id,
                jaw=self.current_case.jaw,
                labels=self.current_case.labels,
                instances=instances,
                create_backup=True,
            )
            self.current_case.mark_saved()
            self.current_history.mark_saved()
            self._sync_history_buttons()
            self._append_info(f"已保存 JSON：{self.current_case.json_path}")
            self._update_status_bar("保存完成")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            self._update_status_bar(f"保存失败: {exc}")
            return False

    def _has_unsaved_changes(self) -> bool:
        if self.current_case is None:
            return False
        return bool(self.current_case.dirty or self.current_history.is_dirty())

    def _ensure_safe_to_leave_current_case(self) -> bool:
        if self.current_case is None or not self._has_unsaved_changes():
            return True

        backup_note = ""
        try:
            backup_path = create_json_backup(self.current_case.json_path)
            if backup_path:
                backup_note = f"\n已自动生成备份：{backup_path}"
        except Exception as exc:
            backup_note = f"\n自动备份失败：{exc}"

        choice = QMessageBox.question(
            self,
            "未保存修改",
            "当前病例存在未保存修改，是否先保存再继续切换？" + backup_note,
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )

        if choice == QMessageBox.Save:
            return self.save_current_case()
        if choice == QMessageBox.Discard:
            return True
        return False

    def _sync_history_buttons(self) -> None:
        has_case = self.current_case is not None
        loop_fill_can_undo = has_case and self.loop_fill_mode and bool(self.loop_fill_session.control_vertices)
        self.btn_save.setEnabled(has_case)
        self.btn_undo.setEnabled(has_case and (self.current_history.can_undo() or loop_fill_can_undo))
        self.btn_redo.setEnabled(has_case and self.current_history.can_redo())

    def _refresh_case_summary(self) -> None:
        if self.current_case_entry is None or self.current_case is None or self.current_case_row < 0:
            return
        self._show_case_summary(self.current_case_entry, self.current_case_row, self.current_case)

    def _append_info(self, message: str) -> None:
        current_text = self.info_display.toPlainText().strip()
        if not current_text:
            self.info_display.setPlainText(message)
            return
        self.info_display.setPlainText(current_text + "\n" + message)

    def _sync_mode_buttons(self) -> None:
        self.btn_brush_lock.setText(f"涂抹模式: {'开' if self.brush_lock_mode else '关'}(C)")
        self.btn_magic_wand.setText(f"魔棒模式: {'开' if self.magic_wand_mode else '关'}(M)")
        self.btn_loop_fill_mode.setText(f"线框填充: {'开' if self.loop_fill_mode else '关'}(F2)")
        self.btn_local_smooth.setText(f"局部平滑: {'开' if self.local_smooth_mode else '关'}(Shift+S)")
        self.btn_brush_lock.setToolTip("切换锁定涂抹模式；开启后左键直接涂抹（快捷键 C）")
        self.btn_magic_wand.setToolTip("切换魔棒模式；开启后左键点模型选中同标签连通域（快捷键 M）")

        active_style = (
            "QPushButton {"
            "background-color: #ffd54f;"
            "border: 2px solid #ff9800;"
            "border-radius: 6px;"
            "font-weight: bold;"
            "}"
        )
        inactive_style = ""
        self.btn_brush_lock.setStyleSheet(active_style if self.brush_lock_mode else inactive_style)
        self.btn_magic_wand.setStyleSheet(active_style if self.magic_wand_mode else inactive_style)
        self.btn_loop_fill_mode.setStyleSheet(active_style if self.loop_fill_mode else inactive_style)
        self.btn_local_smooth.setStyleSheet(active_style if self.local_smooth_mode else inactive_style)

        has_loop_case = self.current_case is not None and self.current_mesh_index is not None
        has_loop_points = bool(self.loop_fill_session.control_vertices)
        loop_session_active = has_loop_case and self.loop_fill_mode
        self.btn_loop_fill_close.setEnabled(
            loop_session_active and not self.loop_fill_session.closed and len(self.loop_fill_session.control_vertices) >= 3
        )
        self.btn_loop_fill_apply.setEnabled(loop_session_active and self.loop_fill_session.closed)
        self.btn_loop_fill_undo.setEnabled(loop_session_active and has_loop_points)
        self.btn_loop_fill_reset.setEnabled(loop_session_active and (has_loop_points or self.loop_fill_session.closed))
        self._sync_history_buttons()

    def _sync_brush_ui(self) -> None:
        red, green, blue = get_color_by_label(self.current_brush_label)
        self.lbl_brush_color.setStyleSheet(
            "border: 1px solid #666666; border-radius: 4px; "
            f"background-color: rgb({red}, {green}, {blue});"
        )
        slider_value = self._radius_to_slider_value(self.current_brush_radius)
        if self.slider_brush_radius.value() != slider_value:
            self.slider_brush_radius.blockSignals(True)
            self.slider_brush_radius.setValue(slider_value)
            self.slider_brush_radius.blockSignals(False)
        self.lbl_brush_radius_value.setText(f"{self.current_brush_radius:.2f}")
        self.lbl_brush_info.setText(
            f"牙位 {self.current_brush_label} | 半径 {self.current_brush_radius:.2f} | 涂抹 {'开' if self.brush_lock_mode else '关'} | 魔棒 {'开' if self.magic_wand_mode else '关'}"
        )

    def _update_status_bar(self, message: str | None = None) -> None:
        if message:
            self.status_label.setText(message)
            return

        self.status_label.setText(
            f"画笔牙位: {self.current_brush_label} | 画笔半径: {self.current_brush_radius:.2f}"
        )
