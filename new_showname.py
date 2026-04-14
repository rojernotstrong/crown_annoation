import sys
import json
import os
import shutil
import numpy as np

import vtkmodules.all as vtk
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QFileDialog, QPushButton, QTextEdit, 
                             QSplitter, QLabel, QMessageBox, QShortcut, QListWidget)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence

# ================= 关闭 VTK 烦人的底层警告 (解决 OBJ 顶点颜色报错刷屏) =================
vtk.vtkObject.GlobalWarningDisplayOff()

# ================= 自定义交互器：只增加旋转灵敏度 =================
class FastRotateInteractorStyle(vtk.vtkInteractorStyleTrackballCamera):
    def __init__(self, rotation_multiplier=3.0):
        super().__init__()
        self.rotation_multiplier = rotation_multiplier
        self.AddObserver("MouseMoveEvent", self.on_mouse_move)

    def on_mouse_move(self, obj, event):
        if self.GetState() == 1: # VTKIS_ROTATE (左键拖拽旋转)
            iren = self.GetInteractor()
            last_pos = iren.GetLastEventPosition()
            curr_pos = iren.GetEventPosition()

            self.OnMouseMove() # 基类基础旋转

            ren = self.GetCurrentRenderer()
            if ren:
                camera = ren.GetActiveCamera()
                dx = curr_pos[0] - last_pos[0]
                dy = curr_pos[1] - last_pos[1]
                size = ren.GetRenderWindow().GetSize()
                
                if size[0] > 0 and size[1] > 0:
                    extra_mult = self.rotation_multiplier - 1.0
                    camera.Azimuth(-360.0 * dx * extra_mult / size[0] * 0.5)
                    camera.Elevation(-360.0 * dy * extra_mult / size[1] * 0.5)
                    camera.OrthogonalizeViewUp()
                    ren.GetRenderWindow().Render()
        else:
            self.OnMouseMove()

# ================= 主窗口类 =================
class VTKViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Dental Batch Viewer - Pro Layout")
        self.resize(1400, 900) # 给一个宽屏默认分辨率

        # 批处理状态变量
        self.base_folder = ""
        self.file_list =[]      # 存储元组: (obj绝对路径, json绝对路径, 相对显示路径)
        self.trash_dir = ""
        self.undo_stack =[]
        self.labels_always_on_top = False  # 标签是否始终置顶（不被模型遮挡）
        self.text_actors = []              # 当前文本标签actor列表

        self.init_ui()
        self.init_shortcuts()

    def init_ui(self):
        # 创建主分割器 (左右分栏)
        self.main_splitter = QSplitter(Qt.Horizontal)

        # ================= 左侧控制面板 =================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)

        # 1. 按钮区
        self.btn_load_folder = QPushButton("📁 1. 选择数据主文件夹")
        self.btn_load_folder.setMinimumHeight(40)
        self.btn_load_folder.clicked.connect(self.select_data_folder)
        left_layout.addWidget(self.btn_load_folder)

        self.btn_set_trash = QPushButton("🗑️ 2. 设置删除/转移目录")
        self.btn_set_trash.setMinimumHeight(40)
        self.btn_set_trash.clicked.connect(self.select_trash_folder)
        left_layout.addWidget(self.btn_set_trash)

        # 标签置顶切换按钮
        self.btn_labels_top = QPushButton("🏷️ 标签置顶: ❌ 关闭")
        self.btn_labels_top.setMinimumHeight(40)
        self.btn_labels_top.setToolTip("开启后，标签文字将始终显示在模型上方，不会被遮挡")
        self.btn_labels_top.clicked.connect(self.toggle_labels_on_top)
        left_layout.addWidget(self.btn_labels_top)

        # 快捷键说明
        lbl_shortcuts = QLabel(
            "<b>快捷键操作：</b><br>"
            "&nbsp;&nbsp;<b>↑</b> : 上一个模型<br>"
            "&nbsp;&nbsp;<b>↓</b> : 下一个模型<br>"
            "&nbsp;&nbsp;<b>Q</b> : 删除当前(转移到垃圾桶)<br>"
            "&nbsp;&nbsp;<b>Z</b> : 撤销刚才的删除"
        )
        lbl_shortcuts.setStyleSheet("color: #555; padding: 5px; background: #eee; border-radius: 4px;")
        left_layout.addWidget(lbl_shortcuts)

        # 2. 文件列表区 (方便看结构)
        left_layout.addWidget(QLabel("<b>📦 文件列表 (可点击切换):</b>"))
        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self.on_list_row_changed)
        left_layout.addWidget(self.list_widget, stretch=2) # 列表占较大空间

        # 3. 详细信息区
        left_layout.addWidget(QLabel("<b>📄 当前模型信息:</b>"))
        self.info_display = QTextEdit()
        self.info_display.setReadOnly(True)
        self.info_display.setStyleSheet("background: #f9f9f9;")
        left_layout.addWidget(self.info_display, stretch=1) # 信息框占较小空间

        # ================= 右侧 3D 渲染区 =================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.vtk_widget = QVTKRenderWindowInteractor(self)
        self.vtk_renderer = vtk.vtkRenderer()
        self.vtk_renderer.SetBackground(0.15, 0.15, 0.15) # 深灰色背景
        self.vtk_widget.GetRenderWindow().AddRenderer(self.vtk_renderer)

        # ===== 标签覆盖层渲染器 (用于"标签置顶"功能) =====
        # 双层渲染器架构：主渲染器画模型，覆盖层渲染器画标签
        # 覆盖层保留主渲染器的颜色缓冲（PreserveColorBuffer），但使用独立的深度缓冲
        # 这样标签永远在模型前面，不会被遮挡
        self.vtk_widget.GetRenderWindow().SetNumberOfLayers(2)
        self.vtk_renderer.SetLayer(0)
        self.vtk_overlay_renderer = vtk.vtkRenderer()
        self.vtk_overlay_renderer.SetLayer(1)
        self.vtk_overlay_renderer.SetPreserveColorBuffer(1)  # 不清除主渲染器的画面
        self.vtk_overlay_renderer.SetInteractive(0)           # 不响应鼠标交互
        self.vtk_overlay_renderer.SetActiveCamera(self.vtk_renderer.GetActiveCamera())  # 共享相机
        self.vtk_widget.GetRenderWindow().AddRenderer(self.vtk_overlay_renderer)

        # 注入高灵敏度鼠标交互器
        style = FastRotateInteractorStyle(rotation_multiplier=3.5)
        self.vtk_widget.GetRenderWindow().GetInteractor().SetInteractorStyle(style)
        
        right_layout.addWidget(self.vtk_widget)

        # ================= 组装布局 =================
        self.main_splitter.addWidget(left_panel)
        self.main_splitter.addWidget(right_panel)
        
        # 设置左右比例，侧边栏较窄，3D区域宽广 (比如 1:4 的比例)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 4)
        # 设置分割条稍微宽一点方便拖拽
        self.main_splitter.setHandleWidth(3)

        self.setCentralWidget(self.main_splitter)

        self.vtk_widget.Initialize()
        self.vtk_widget.Start()

    def init_shortcuts(self):
        # 全局快捷键
        QShortcut(QKeySequence(Qt.Key_Up), self).activated.connect(self.prev_model)
        QShortcut(QKeySequence(Qt.Key_Down), self).activated.connect(self.next_model)
        QShortcut(QKeySequence(Qt.Key_Q), self).activated.connect(self.delete_model)
        QShortcut(QKeySequence(Qt.Key_Z), self).activated.connect(self.undo_delete)

    # ================= 目录与文件读取 =================
    def select_data_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择包含 obj/json 的主目录")
        if not folder: return
        self.base_folder = folder

        self.file_list.clear()
        self.list_widget.clear()

        # 遍历目录
        for root, dirs, files in os.walk(folder):
            for f in files:
                if f.endswith('.obj') and not f.endswith('_uv.obj'):
                    obj_path = os.path.join(root, f)
                    json_path = os.path.splitext(obj_path)[0] + '.json'
                    
                    if os.path.exists(json_path):
                        # 计算相对路径以便在左侧列表中展示层级结构
                        rel_path = os.path.relpath(obj_path, folder)
                        self.file_list.append((obj_path, json_path, rel_path))
        
        if not self.file_list:
            QMessageBox.warning(self, "提示", "未找到成对的 .obj 和 .json 文件！")
            return

        # 填充到 UI 列表
        for item in self.file_list:
            self.list_widget.addItem(item[2])

        # 默认垃圾桶设置
        default_trash = os.path.join(folder, "_Trash")
        os.makedirs(default_trash, exist_ok=True)
        self.trash_dir = default_trash
        self.btn_set_trash.setText(f"🗑️ 垃圾桶: {os.path.basename(self.trash_dir)}")

        # 默认选中第一个
        self.list_widget.setCurrentRow(0)

    def select_trash_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择删除转移目录")
        if folder:
            self.trash_dir = folder
            self.btn_set_trash.setText(f"🗑️ 垃圾桶: {os.path.basename(self.trash_dir)}")

    # ================= 列表点击与快捷键导航 =================
    def on_list_row_changed(self, row):
        if row < 0 or row >= len(self.file_list): return
        self.load_model_by_index(row)

    def prev_model(self):
        curr = self.list_widget.currentRow()
        if curr > 0:
            self.list_widget.setCurrentRow(curr - 1)

    def next_model(self):
        curr = self.list_widget.currentRow()
        if curr < self.list_widget.count() - 1:
            self.list_widget.setCurrentRow(curr + 1)

    def delete_model(self):
        curr = self.list_widget.currentRow()
        if curr < 0 or curr >= len(self.file_list): return
        if not self.trash_dir:
            QMessageBox.warning(self, "警告", "请先设置删除转移目录！")
            return

        obj_path, json_path, rel_path = self.file_list[curr]
        
        os.makedirs(self.trash_dir, exist_ok=True)
        target_obj = os.path.join(self.trash_dir, os.path.basename(obj_path))
        target_json = os.path.join(self.trash_dir, os.path.basename(json_path))

        try:
            shutil.move(obj_path, target_obj)
            shutil.move(json_path, target_json)
            
            # 记录到撤销栈
            self.undo_stack.append({
                'orig_obj': obj_path, 'orig_json': json_path, 'rel_path': rel_path,
                'trash_obj': target_obj, 'trash_json': target_json,
                'row_index': curr  # 记录它原来的行号
            })

            # 从后台数据和前端UI列表中同时移除
            del self.file_list[curr]
            self.list_widget.takeItem(curr)
            
            # 移除后，ListWidget会自动将 currentRow 设为下一个，如果全删光了则变为 -1
            if self.list_widget.count() == 0:
                self.vtk_renderer.RemoveAllViewProps()
                self.vtk_overlay_renderer.RemoveAllViewProps()
                self.text_actors.clear()
                self.vtk_widget.GetRenderWindow().Render()
                self.info_display.setPlainText("所有文件已处理完毕！")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"移动文件失败: {str(e)}")

    def undo_delete(self):
        if not self.undo_stack: return

        last_action = self.undo_stack.pop()
        row = last_action['row_index']
        
        try:
            shutil.move(last_action['trash_obj'], last_action['orig_obj'])
            shutil.move(last_action['trash_json'], last_action['orig_json'])
            
            # 防止索引越界 (比如在末尾追加)
            if row > len(self.file_list): row = len(self.file_list)

            # 恢复数据和列表UI
            self.file_list.insert(row, (last_action['orig_obj'], last_action['orig_json'], last_action['rel_path']))
            self.list_widget.insertItem(row, last_action['rel_path'])
            
            # 跳转到撤回的文件
            self.list_widget.setCurrentRow(row)
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"撤销失败: {str(e)}")

    # ================= 渲染与信息解析 =================
    def load_model_by_index(self, index):
        obj_path, json_path, rel_path = self.file_list[index]
        
        try:
            with open(json_path, 'r', encoding='utf-8') as json_file:
                annotations = json.load(json_file)
        except Exception as e:
            self.info_display.setPlainText(f"读取JSON报错: {str(e)}")
            return

        reader = vtk.vtkOBJReader()
        reader.SetFileName(obj_path)
        reader.Update()

        polydata = reader.GetOutput()
        num_points = polydata.GetNumberOfPoints()

        if num_points == 0:
            self.info_display.setPlainText(f"模型为空或读取失败: {rel_path}")
            return

        # 极速计算质心并赋予颜色
        vtk_points = polydata.GetPoints().GetData()
        pts_array = vtk_to_numpy(vtk_points)
        labels_list = annotations.get('labels',[])
        
        color_array = vtk.vtkUnsignedCharArray()
        color_array.SetNumberOfComponents(3)
        color_array.SetName("VertexColors")

        centroid_sum = {}
        centroid_count = {}

        for i in range(num_points):
            label = labels_list[i] if i < len(labels_list) else 0
            color = self.get_color_by_label(label)
            color_array.InsertNextTuple3(*color)

            if label > 0:
                if label not in centroid_sum:
                    centroid_sum[label] = np.zeros(3)
                    centroid_count[label] = 0
                centroid_sum[label] += pts_array[i]
                centroid_count[label] += 1

        polydata.GetPointData().SetScalars(color_array)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)

        self.vtk_renderer.RemoveAllViewProps()
        self.vtk_overlay_renderer.RemoveAllViewProps()
        self.text_actors.clear()
        self.vtk_renderer.AddActor(actor)

        # 选择标签放置的渲染器
        label_renderer = self.vtk_overlay_renderer if self.labels_always_on_top else self.vtk_renderer

        # 生成3D文本标签 (与质心同色 + 白色描边 + 透明背景)
        # 技巧：用双层文字模拟描边 —— 底层白色大字 + 上层彩色小字，均居中对齐
        for label, total_pos in centroid_sum.items():
            count = centroid_count[label]
            if count > 0:
                cx, cy, cz = total_pos / count
                
                # 获取该标签对应的颜色并归一化到 0~1
                lr, lg, lb = self.get_color_by_label(label)
                
                # --- 第1层：白色描边底层（稍大字号，先添加=渲染在后面） ---
                outline_actor = vtk.vtkBillboardTextActor3D()
                outline_actor.SetPosition(cx, cy, cz)
                outline_actor.SetInput(str(label))
                outline_prop = outline_actor.GetTextProperty()
                outline_prop.SetFontSize(28)                    # 比主文字大，形成描边
                outline_prop.SetColor(1.0, 1.0, 1.0)           # 纯白
                outline_prop.BoldOn()
                outline_prop.SetJustificationToCentered()      # 水平居中
                outline_prop.SetVerticalJustificationToCentered()  # 垂直居中
                label_renderer.AddActor(outline_actor)
                self.text_actors.append(outline_actor)
                
                # --- 第2层：彩色主文字（后添加=渲染在前面，覆盖白色中心） ---
                text_actor = vtk.vtkBillboardTextActor3D()
                text_actor.SetPosition(cx, cy, cz)
                text_actor.SetInput(str(label))
                txt_prop = text_actor.GetTextProperty()
                txt_prop.SetFontSize(22)                        # 适中小字号
                txt_prop.SetColor(lr/255.0, lg/255.0, lb/255.0) # 与质心同色
                txt_prop.BoldOn()
                txt_prop.SetJustificationToCentered()          # 水平居中
                txt_prop.SetVerticalJustificationToCentered()  # 垂直居中
                label_renderer.AddActor(text_actor)
                self.text_actors.append(text_actor)

        self.vtk_renderer.ResetCamera()
        self.vtk_widget.GetRenderWindow().Render()

        self.update_info_display(obj_path, num_points, polydata.GetNumberOfCells(), annotations, index)

    def toggle_labels_on_top(self):
        """切换标签是否始终显示在模型上方（不被遮挡）"""
        self.labels_always_on_top = not self.labels_always_on_top
        
        if self.labels_always_on_top:
            self.btn_labels_top.setText("🏷️ 标签置顶: ✅ 已开启")
            target_renderer = self.vtk_overlay_renderer
        else:
            self.btn_labels_top.setText("🏷️ 标签置顶: ❌ 已关闭")
            target_renderer = self.vtk_renderer
        
        # 将所有文本标签从两个渲染器中移除，再添加到目标渲染器
        for ta in self.text_actors:
            self.vtk_renderer.RemoveActor(ta)
            self.vtk_overlay_renderer.RemoveActor(ta)
            target_renderer.AddActor(ta)
        
        self.vtk_widget.GetRenderWindow().Render()

    def update_info_display(self, obj_file, num_points, num_faces, annotations, index):
        unique = set(annotations.get('labels',[]))
        teeth_num = len(unique) - (1 if 0 in unique else 0)
        
        text = ""
        # 保留单牙缺失检查
        for i in range(1, 50):
            single_tooth = obj_file.split('.')[0] + '_' + str(i) + '.obj'
            single_tooth_path = obj_file.split('.')[0] + '_' + str(i) + '_uv.obj'
            if os.path.isfile(single_tooth):
                if not os.path.isfile(single_tooth_path):
                    text += "⚠️ 单牙缺失UV: " + os.path.basename(single_tooth) + "\n"

        info_text = (
            f"进度: {index + 1} / {len(self.file_list)}\n"
            f"{'-'*30}\n"
            f"文件名: {os.path.basename(obj_file)}\n"
            f"顶点数: {num_points}\n"
            f"面片数: {num_faces}\n"
            f"上下颌: {annotations.get('jaw', 'N/A')}\n"
            f"牙齿总数: {teeth_num}\n"
            f"检出牙位: {sorted(list(unique - {0}))}\n"
            f"\n{text}"
        )
        self.info_display.setPlainText(info_text)

    def get_color_by_label(self, label):
        if label == 0:
            return (220, 220, 220) # 牙龈浅灰白

        suffix = label % 10
        quadrant = label // 10

        base_colors = {
            1: (255, 60, 60),     # 1切牙 红色
            2: (255, 170, 0),     # 2侧切 橙色
            3: (255, 240, 0),     # 3尖牙 黄色
            4: (50, 255, 50),     # 4前磨 绿色
            5: (0, 240, 240),     # 5前磨 青色
            6: (60, 120, 255),    # 6磨牙 蓝色
            7: (160, 60, 255),    # 7磨牙 紫色
            8: (255, 110, 180),   # 8智齿 粉色
        }
        color = base_colors.get(suffix, (180, 180, 180))

        # 区分左右侧，左半口（2, 3象限）颜色稍微暗一点
        if quadrant in [2, 3, 6, 7]: 
            color = tuple(int(c * 0.65) for c in color)

        return color

if __name__ == '__main__':
    app = QApplication(sys.argv)
    viewer = VTKViewer()
    viewer.show()
    sys.exit(app.exec_())