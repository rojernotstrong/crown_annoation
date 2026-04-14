from __future__ import annotations

from typing import List, Optional

import numpy as np
import vtkmodules.all as vtk
from PyQt5.QtWidgets import QWidget
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from app.core.constants import get_color_by_label
from app.models.dental_case import DentalCase


class DentalVTKScene:
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        self.widget = QVTKRenderWindowInteractor(parent)
        self.render_window = self.widget.GetRenderWindow()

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
        self.model_actor = vtk.vtkActor()
        self.model_actor.SetMapper(self.model_mapper)
        self.renderer.AddActor(self.model_actor)

        self.point_picker = vtk.vtkPointPicker()
        self.point_picker.SetTolerance(0.002)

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
        self.overlay_renderer.AddActor(self.loop_fill_actor)

        self.source_polydata: Optional[vtk.vtkPolyData] = None
        self.render_polydata: Optional[vtk.vtkPolyData] = None
        self.current_case: Optional[DentalCase] = None
        self.color_array: Optional[vtk.vtkUnsignedCharArray] = None
        self.text_actors: List[vtk.vtkProp3D] = []
        self.labels_always_on_top: bool = True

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
        self.render()

    def set_case(self, dental_case: DentalCase) -> None:
        self.current_case = dental_case
        self.source_polydata = vtk.vtkPolyData()
        self.source_polydata.DeepCopy(dental_case.polydata)
        self.refresh_visibility()
        self.clear_loop_fill_overlay()
        self.renderer.ResetCamera()
        self.render()

    def render(self) -> None:
        self.render_window.Render()

    def apply_full_label_colors(self, labels: np.ndarray) -> None:
        if self.render_polydata is None:
            return

        point_count = self.render_polydata.GetNumberOfPoints()
        self.color_array = vtk.vtkUnsignedCharArray()
        self.color_array.SetNumberOfComponents(3)
        self.color_array.SetName("VertexColors")
        self.color_array.SetNumberOfTuples(point_count)

        normalized_labels = np.asarray(labels, dtype=np.int32)
        for point_index in range(point_count):
            label = int(normalized_labels[point_index]) if point_index < len(normalized_labels) else 0
            self.color_array.SetTuple3(point_index, *get_color_by_label(label))

        self.render_polydata.GetPointData().SetScalars(self.color_array)
        self.render_polydata.Modified()

    def apply_partial_label_colors(self, labels: np.ndarray, vertex_indices: np.ndarray) -> None:
        if self.render_polydata is None or self.color_array is None:
            return

        normalized_labels = np.asarray(labels, dtype=np.int32)
        changed_indices = np.asarray(vertex_indices, dtype=np.int32)
        for vertex_index in changed_indices:
            index = int(vertex_index)
            if index < 0 or index >= len(normalized_labels):
                continue
            self.color_array.SetTuple3(index, *get_color_by_label(int(normalized_labels[index])))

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

        visible_face_mask = []
        for face in faces:
            face_labels = {int(labels[int(vertex_index)]) for vertex_index in face if int(labels[int(vertex_index)]) != 0}
            is_visible = not face_labels or face_labels.issubset(visible_labels)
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

        picked = self.point_picker.Pick(float(display_x), float(display_y), 0.0, self.renderer)
        if not picked:
            return None

        point_id = int(self.point_picker.GetPointId())
        return point_id if point_id >= 0 else None

    def get_picked_world_position(self) -> Optional[np.ndarray]:
        point_id = self.point_picker.GetPointId()
        if point_id < 0 or self.render_polydata is None:
            return None

        points = self.render_polydata.GetPoints()
        if points is None:
            return None

        return np.asarray(points.GetPoint(point_id), dtype=np.float64)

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
