from __future__ import annotations

from typing import List, Optional

import numpy as np
import vtkmodules.all as vtk
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QWidget
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from app.core.constants import get_color_by_label
from app.models.dental_case import DentalCase


class DentalVTKScene:
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        self.widget = QVTKRenderWindowInteractor(parent)
        self.render_window = self.widget.GetRenderWindow()
        self.render_window.SetMultiSamples(0)
        self.render_window.SetDesiredUpdateRate(120.0)

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.15, 0.15, 0.15)

        self.overlay_renderer = vtk.vtkRenderer()
        self.overlay_renderer.SetLayer(1)
        self.overlay_renderer.SetPreserveColorBuffer(1)
        self.overlay_renderer.SetInteractive(0)

        self.render_window.SetNumberOfLayers(2)
        self.renderer.SetLayer(0)
        self.render_window.AddRenderer(self.renderer)
        self.render_window.AddRenderer(self.overlay_renderer)
        self.overlay_renderer.SetActiveCamera(self.renderer.GetActiveCamera())

        interactor = self.render_window.GetInteractor()
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

        self.model_mapper = vtk.vtkPolyDataMapper()
        self.model_mapper.StaticOn()
        self.model_actor = vtk.vtkActor()
        self.model_actor.SetMapper(self.model_mapper)
        self.renderer.AddActor(self.model_actor)

        self.cell_picker = vtk.vtkCellPicker()
        self.cell_picker.SetTolerance(0.0005)
        self.cell_picker.PickFromListOn()
        self.cell_picker.AddPickList(self.model_actor)

        self.brush_cursor_source = vtk.vtkRegularPolygonSource()
        self.brush_cursor_source.GeneratePolygonOff()
        self.brush_cursor_source.SetNumberOfSides(64)
        self.brush_cursor_source.SetRadius(1.0)
        self.brush_cursor_source.SetCenter(0.0, 0.0, 0.0)
        self.brush_cursor_source.SetNormal(0.0, 0.0, 1.0)

        self.brush_cursor_mapper = vtk.vtkPolyDataMapper()
        self.brush_cursor_mapper.SetInputConnection(self.brush_cursor_source.GetOutputPort())
        self.brush_cursor_actor = vtk.vtkActor()
        self.brush_cursor_actor.SetMapper(self.brush_cursor_mapper)
        self.brush_cursor_actor.GetProperty().SetColor(0.1, 0.9, 1.0)
        self.brush_cursor_actor.GetProperty().SetLineWidth(2.0)
        self.brush_cursor_actor.GetProperty().SetOpacity(0.75)
        self.brush_cursor_actor.VisibilityOff()
        self.renderer.AddActor(self.brush_cursor_actor)

        self.loop_fill_polydata = vtk.vtkPolyData()
        self.loop_fill_mapper = vtk.vtkPolyDataMapper()
        self.loop_fill_mapper.SetInputData(self.loop_fill_polydata)
        self.loop_fill_actor = vtk.vtkActor()
        self.loop_fill_actor.SetMapper(self.loop_fill_mapper)
        self.loop_fill_actor.GetProperty().SetColor(1.0, 0.85, 0.15)
        self.loop_fill_actor.GetProperty().SetLineWidth(3.0)
        self.loop_fill_actor.GetProperty().SetPointSize(8.0)
        self.loop_fill_actor.GetProperty().RenderPointsAsSpheresOn()
        self.loop_fill_actor.VisibilityOff()
        self.renderer.AddActor(self.loop_fill_actor)

        self.selection_polydata = vtk.vtkPolyData()
        self.selection_mapper = vtk.vtkPolyDataMapper()
        self.selection_mapper.SetInputData(self.selection_polydata)
        self.selection_actor = vtk.vtkActor()
        self.selection_actor.SetMapper(self.selection_mapper)
        self.selection_actor.GetProperty().SetColor(1.0, 1.0, 0.2)
        self.selection_actor.GetProperty().SetOpacity(0.22)
        self.selection_actor.GetProperty().SetEdgeColor(1.0, 1.0, 0.15)
        self.selection_actor.GetProperty().EdgeVisibilityOn()
        self.selection_actor.GetProperty().SetLineWidth(2.5)
        self.selection_actor.VisibilityOff()
        self.overlay_renderer.AddActor(self.selection_actor)

        self.source_polydata: Optional[vtk.vtkPolyData] = None
        self.render_polydata: Optional[vtk.vtkPolyData] = None
        self.current_case: Optional[DentalCase] = None
        self.color_array: Optional[vtk.vtkUnsignedCharArray] = None
        self.text_actors: List[vtk.vtkProp3D] = []
        self.labels_always_on_top: bool = True
        self._render_pending: bool = False

        self.widget.Initialize()
        self.widget.Start()

    def clear(self) -> None:
        self.current_case = None
        self.source_polydata = None
        self.render_polydata = None
        self.color_array = None
        self.model_mapper.SetInputData(None)
        self._clear_text_actors()
        self.brush_cursor_actor.VisibilityOff()
        self.clear_loop_fill_overlay()
        self.clear_selection_overlay()
        self.render()

    def set_case(self, dental_case: DentalCase) -> None:
        self.current_case = dental_case
        self.source_polydata = vtk.vtkPolyData()
        self.source_polydata.DeepCopy(dental_case.polydata)
        self.refresh_visibility()
        self.clear_loop_fill_overlay()
        self.clear_selection_overlay()
        self.renderer.ResetCamera()
        self.render()

    def render(self) -> None:
        if self._render_pending:
            return
        self._render_pending = True
        QTimer.singleShot(0, self._flush_render)

    def _flush_render(self) -> None:
        self._render_pending = False
        self.render_window.Render()

    def _build_color_lut(self) -> np.ndarray:
        lut = np.zeros((100, 3), dtype=np.uint8)
        for label in range(100):
            lut[label] = np.asarray(get_color_by_label(label), dtype=np.uint8)
        return lut

    def apply_full_label_colors(self, labels: np.ndarray) -> None:
        if self.render_polydata is None:
            return

        point_count = self.render_polydata.GetNumberOfPoints()
        normalized_labels = np.asarray(labels, dtype=np.int32)
        padded_labels = np.zeros(point_count, dtype=np.int32)
        copy_count = min(point_count, len(normalized_labels))
        if copy_count > 0:
            padded_labels[:copy_count] = normalized_labels[:copy_count]

        lut = self._build_color_lut()
        clipped_labels = np.clip(padded_labels, 0, len(lut) - 1)
        colors = np.ascontiguousarray(lut[clipped_labels], dtype=np.uint8)

        self.color_array = numpy_to_vtk(colors, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        self.color_array.SetNumberOfComponents(3)
        self.color_array.SetName("VertexColors")
        self.render_polydata.GetPointData().SetScalars(self.color_array)
        self.render_polydata.Modified()

    def apply_partial_label_colors(self, labels: np.ndarray, vertex_indices: np.ndarray) -> None:
        if self.render_polydata is None or self.color_array is None:
            return

        normalized_labels = np.asarray(labels, dtype=np.int32)
        changed_indices = np.asarray(vertex_indices, dtype=np.int32)
        if changed_indices.size == 0:
            return

        valid_mask = (changed_indices >= 0) & (changed_indices < len(normalized_labels))
        valid_indices = changed_indices[valid_mask]
        if valid_indices.size == 0:
            return

        lut = self._build_color_lut()
        clipped_labels = np.clip(normalized_labels[valid_indices], 0, len(lut) - 1)
        updated_colors = np.ascontiguousarray(lut[clipped_labels], dtype=np.uint8)

        color_buffer = vtk_to_numpy(self.color_array).reshape(-1, 3)
        color_buffer[valid_indices] = updated_colors
        self.color_array.Modified()
        self.render_polydata.Modified()

    def refresh_visibility(self) -> None:
        if self.current_case is None:
            return

        self.render_polydata = self._build_visible_polydata(set(self.current_case.visible_labels))
        self.model_mapper.SetInputData(self.render_polydata)
        self.apply_full_label_colors(self.current_case.labels)
        self.refresh_label_actors()
        self.render()

    def _build_visible_polydata(self, visible_labels: set[int]) -> vtk.vtkPolyData:
        polydata = vtk.vtkPolyData()
        if self.current_case is None:
            return polydata

        points = np.asarray(self.current_case.points, dtype=np.float64)
        faces = np.asarray(self.current_case.faces, dtype=np.int32)
        labels = np.asarray(self.current_case.labels, dtype=np.int32)

        if len(points) == 0:
            return polydata

        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(points, deep=True))
        polydata.SetPoints(vtk_points)

        if len(faces) == 0:
            return polydata

        normalized_visible_labels = {int(label) for label in visible_labels}
        visible_face_mask = []
        for face in faces:
            face_labels = {int(labels[int(vertex_index)]) for vertex_index in face}
            is_visible = face_labels.issubset(normalized_visible_labels)
            visible_face_mask.append(is_visible)

        visible_faces = faces[np.asarray(visible_face_mask, dtype=bool)]
        if len(visible_faces) == 0:
            return polydata

        cell_buffer = np.empty((len(visible_faces), 4), dtype=np.int64)
        cell_buffer[:, 0] = 3
        cell_buffer[:, 1:] = visible_faces
        vtk_cells = vtk.vtkCellArray()
        vtk_cells.SetCells(len(visible_faces), numpy_to_vtkIdTypeArray(cell_buffer.ravel(), deep=True))
        polydata.SetPolys(vtk_cells)
        return polydata

    def set_labels_on_top(self, enabled: bool) -> None:
        self.labels_always_on_top = bool(enabled)
        self.refresh_label_actors()
        self.render()

    def refresh_label_actors(self) -> None:
        self._clear_text_actors()
        if self.current_case is None:
            return

        label_renderer = self.overlay_renderer if self.labels_always_on_top else self.renderer
        labels = np.asarray(self.current_case.labels, dtype=np.int32)
        points = np.asarray(self.current_case.points, dtype=np.float64)

        visible_labels = set(self.current_case.visible_labels)
        unique_labels = sorted(
            int(value)
            for value in np.unique(labels)
            if int(value) != 0 and int(value) in visible_labels
        )
        for label in unique_labels:
            vertex_indices = np.flatnonzero(labels == label)
            if vertex_indices.size == 0:
                continue

            centroid = np.mean(points[vertex_indices], axis=0)
            red, green, blue = get_color_by_label(label)

            outline_actor = vtk.vtkBillboardTextActor3D()
            outline_actor.SetInput(str(label))
            outline_actor.SetPosition(*centroid)
            outline_prop = outline_actor.GetTextProperty()
            outline_prop.SetFontSize(28)
            outline_prop.SetColor(1.0, 1.0, 1.0)
            outline_prop.BoldOn()
            outline_prop.SetJustificationToCentered()
            outline_prop.SetVerticalJustificationToCentered()
            label_renderer.AddActor(outline_actor)
            self.text_actors.append(outline_actor)

            text_actor = vtk.vtkBillboardTextActor3D()
            text_actor.SetInput(str(label))
            text_actor.SetPosition(*centroid)
            text_prop = text_actor.GetTextProperty()
            text_prop.SetFontSize(22)
            text_prop.SetColor(red / 255.0, green / 255.0, blue / 255.0)
            text_prop.BoldOn()
            text_prop.SetJustificationToCentered()
            text_prop.SetVerticalJustificationToCentered()
            label_renderer.AddActor(text_actor)
            self.text_actors.append(text_actor)

    def _clear_text_actors(self) -> None:
        for actor in self.text_actors:
            self.renderer.RemoveActor(actor)
            self.overlay_renderer.RemoveActor(actor)
        self.text_actors.clear()

    def pick_vertex(self, display_x: int, display_y: int) -> Optional[int]:
        if self.render_polydata is None:
            return None

        picked = self.cell_picker.Pick(float(display_x), float(display_y), 0.0, self.renderer)
        if not picked:
            return None

        cell_id = int(self.cell_picker.GetCellId())
        if cell_id < 0:
            return None

        picked_position = np.asarray(self.cell_picker.GetPickPosition(), dtype=np.float64)
        cell = self.render_polydata.GetCell(cell_id)
        if cell is None:
            return None

        point_ids = cell.GetPointIds()
        if point_ids is None or point_ids.GetNumberOfIds() == 0:
            return None

        candidate_ids = np.asarray(
            [int(point_ids.GetId(i)) for i in range(point_ids.GetNumberOfIds())],
            dtype=np.int32,
        )
        if candidate_ids.size == 0:
            return None

        candidate_points = np.asarray([self.render_polydata.GetPoint(int(i)) for i in candidate_ids], dtype=np.float64)
        distances = np.linalg.norm(candidate_points - picked_position, axis=1)
        nearest_index = int(np.argmin(distances))
        return int(candidate_ids[nearest_index])

    def get_picked_world_position(self) -> Optional[np.ndarray]:
        if self.render_polydata is None:
            return None

        cell_id = int(self.cell_picker.GetCellId())
        if cell_id < 0:
            return None

        return np.asarray(self.cell_picker.GetPickPosition(), dtype=np.float64)

    def update_brush_cursor(
        self,
        center: np.ndarray,
        normal: np.ndarray,
        radius: float,
        visible: bool = True,
        mode: str = "brush",
    ) -> None:
        if not visible:
            self.brush_cursor_actor.VisibilityOff()
            return

        normalized_center = np.asarray(center, dtype=np.float64)
        normalized_normal = np.asarray(normal, dtype=np.float64)
        normal_length = np.linalg.norm(normalized_normal)
        if normal_length <= 1e-12:
            normalized_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            normalized_normal = normalized_normal / normal_length

        display_radius = max(0.1, float(radius))
        if mode == "eyedropper":
            self.brush_cursor_actor.GetProperty().SetColor(1.0, 0.85, 0.15)
            self.brush_cursor_actor.GetProperty().SetLineWidth(4.0)
            self.brush_cursor_actor.GetProperty().SetOpacity(0.95)
            display_radius = max(0.18, display_radius * 0.45)
        else:
            self.brush_cursor_actor.GetProperty().SetColor(0.1, 0.9, 1.0)
            self.brush_cursor_actor.GetProperty().SetLineWidth(2.0)
            self.brush_cursor_actor.GetProperty().SetOpacity(0.75)

        self.brush_cursor_source.SetCenter(*normalized_center)
        self.brush_cursor_source.SetNormal(*normalized_normal)
        self.brush_cursor_source.SetRadius(display_radius)
        self.brush_cursor_source.Update()
        self.brush_cursor_actor.VisibilityOn()

    def update_selection_overlay(self, vertex_indices: np.ndarray) -> None:
        if self.current_case is None:
            self.clear_selection_overlay()
            return

        indices = np.asarray(vertex_indices, dtype=np.int32)
        if indices.size == 0:
            self.clear_selection_overlay()
            return

        selection_set = {int(index) for index in indices.tolist()}
        faces = np.asarray(self.current_case.faces, dtype=np.int32)
        selected_faces = []
        for face in faces:
            if all(int(vertex_index) in selection_set for vertex_index in face):
                selected_faces.append([int(face[0]), int(face[1]), int(face[2])])

        if not selected_faces:
            self.clear_selection_overlay()
            return

        selected_faces_array = np.asarray(selected_faces, dtype=np.int32)
        used_vertices = np.unique(selected_faces_array.ravel())
        remap = {int(old_index): new_index for new_index, old_index in enumerate(used_vertices.tolist())}
        remapped_faces = np.vectorize(lambda value: remap[int(value)], otypes=[np.int32])(selected_faces_array)
        compact_points = self.current_case.points[used_vertices]

        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(np.asarray(compact_points, dtype=np.float64), deep=True))
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(vtk_points)

        cell_buffer = np.empty((len(remapped_faces), 4), dtype=np.int64)
        cell_buffer[:, 0] = 3
        cell_buffer[:, 1:] = remapped_faces
        vtk_cells = vtk.vtkCellArray()
        vtk_cells.SetCells(len(remapped_faces), numpy_to_vtkIdTypeArray(cell_buffer.ravel(), deep=True))
        polydata.SetPolys(vtk_cells)

        self.selection_polydata = polydata
        self.selection_mapper.SetInputData(self.selection_polydata)
        self.selection_actor.VisibilityOn()
        self.render()

    def clear_selection_overlay(self) -> None:
        self.selection_polydata = vtk.vtkPolyData()
        self.selection_mapper.SetInputData(self.selection_polydata)
        self.selection_actor.VisibilityOff()

    def update_loop_fill_overlay(self, path_points: np.ndarray) -> None:
        normalized_points = np.asarray(path_points, dtype=np.float64)
        if normalized_points.size == 0:
            self.clear_loop_fill_overlay()
            return

        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(normalized_points, deep=True))

        verts = vtk.vtkCellArray()
        for point_index in range(len(normalized_points)):
            verts.InsertNextCell(1)
            verts.InsertCellPoint(point_index)

        polyline = vtk.vtkCellArray()
        if len(normalized_points) >= 2:
            polyline.InsertNextCell(len(normalized_points))
            for point_index in range(len(normalized_points)):
                polyline.InsertCellPoint(point_index)

        self.loop_fill_polydata = vtk.vtkPolyData()
        self.loop_fill_polydata.SetPoints(vtk_points)
        self.loop_fill_polydata.SetVerts(verts)
        if len(normalized_points) >= 2:
            self.loop_fill_polydata.SetLines(polyline)

        self.loop_fill_mapper.SetInputData(self.loop_fill_polydata)
        self.loop_fill_actor.VisibilityOn()
        self.render()

    def clear_loop_fill_overlay(self) -> None:
        self.loop_fill_polydata = vtk.vtkPolyData()
        self.loop_fill_mapper.SetInputData(self.loop_fill_polydata)
        self.loop_fill_actor.VisibilityOff()

    def set_orthographic_view(self, view_key: str) -> None:
        if self.render_polydata is None:
            return

        bounds = self.render_polydata.GetBounds()
        center = np.array(
            [
                (bounds[0] + bounds[1]) * 0.5,
                (bounds[2] + bounds[3]) * 0.5,
                (bounds[4] + bounds[5]) * 0.5,
            ],
            dtype=np.float64,
        )
        span = max(
            bounds[1] - bounds[0],
            bounds[3] - bounds[2],
            bounds[5] - bounds[4],
            1.0,
        )

        direction_map = {
            "occlusal": (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
            "buccal": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            "lingual": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        }
        direction, view_up = direction_map.get(
            view_key,
            (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        )

        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction * span * 2.5))
        camera.SetViewUp(*view_up)
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCamera()
        self.render()

    def get_points_as_numpy(self) -> np.ndarray:
        if self.render_polydata is None or self.render_polydata.GetPoints() is None:
            return np.empty((0, 3), dtype=np.float64)
        return vtk_to_numpy(self.render_polydata.GetPoints().GetData()).astype(np.float64, copy=False)
