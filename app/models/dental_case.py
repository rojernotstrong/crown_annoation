from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Set

import numpy as np
import vtkmodules.all as vtk

from app.core.constants import DEFAULT_BRUSH_LABEL, DEFAULT_BRUSH_RADIUS, FDI_LABELS
from app.services.instance_builder import build_instances_from_labels
from app.services.io_service import AnnotationData, ObjMeshData


@dataclass
class DentalCase:
    obj_path: str
    json_path: str
    relative_path: str
    patient_id: str
    jaw: str
    polydata: vtk.vtkPolyData
    points: np.ndarray
    faces: np.ndarray
    labels: np.ndarray
    instances: np.ndarray
    brush_label: int = DEFAULT_BRUSH_LABEL
    brush_radius: float = DEFAULT_BRUSH_RADIUS
    dirty: bool = False
    visible_labels: Set[int] = field(default_factory=set)
    hidden_labels: Set[int] = field(default_factory=set)
    hovered_vertex_id: Optional[int] = None
    hovered_label: int = 0

    @classmethod
    def from_loaded_data(
        cls,
        relative_path: str,
        mesh_data: ObjMeshData,
        annotation_data: AnnotationData,
    ) -> "DentalCase":
        return cls(
            obj_path=mesh_data.obj_path,
            json_path=annotation_data.json_path,
            relative_path=relative_path,
            patient_id=annotation_data.patient_id,
            jaw=annotation_data.jaw,
            polydata=mesh_data.polydata,
            points=np.asarray(mesh_data.points, dtype=np.float64),
            faces=np.asarray(mesh_data.faces, dtype=np.int32),
            labels=np.asarray(annotation_data.labels, dtype=np.int32),
            instances=np.asarray(annotation_data.instances, dtype=np.int32),
            visible_labels={0, *FDI_LABELS},
        )

    @property
    def vertex_count(self) -> int:
        return int(len(self.points))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))

    def get_existing_labels(self) -> Set[int]:
        return {int(value) for value in np.unique(self.labels) if int(value) != 0}

    def get_label_counts(self) -> Dict[int, int]:
        unique, counts = np.unique(self.labels, return_counts=True)
        return {
            int(label): int(count)
            for label, count in zip(unique, counts)
            if int(label) != 0
        }

    def set_brush_label(self, label: int) -> None:
        self.brush_label = int(label)

    def set_brush_radius(self, radius: float) -> None:
        self.brush_radius = max(0.1, float(radius))

    def set_hovered_vertex(self, vertex_id: Optional[int]) -> None:
        self.hovered_vertex_id = vertex_id
        if vertex_id is None or vertex_id < 0 or vertex_id >= self.vertex_count:
            self.hovered_label = 0
            return
        self.hovered_label = int(self.labels[int(vertex_id)])

    def apply_label_to_vertices(self, vertex_indices: np.ndarray, label: int) -> np.ndarray:
        indices = np.asarray(vertex_indices, dtype=np.int32)
        if indices.size == 0:
            return np.empty(0, dtype=np.int32)

        original = self.labels[indices]
        changed_mask = original != int(label)
        changed_indices = indices[changed_mask]

        if changed_indices.size > 0:
            self.labels[changed_indices] = int(label)
            self.dirty = True

        return changed_indices

    def rebuild_instances(self) -> np.ndarray:
        self.instances = build_instances_from_labels(self.labels, self.faces)
        return self.instances

    def mark_saved(self) -> None:
        self.dirty = False

    def set_label_visibility(self, label: int, visible: bool) -> None:
        label = int(label)
        if visible:
            self.hidden_labels.discard(label)
            self.visible_labels.add(label)
            return
        self.visible_labels.discard(label)
        self.hidden_labels.add(label)

    def reset_visibility(self) -> None:
        self.hidden_labels.clear()
        self.visible_labels = {0, *FDI_LABELS}
