from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import vtkmodules.all as vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

from app.core.constants import JSON_BACKUP_SUFFIX


@dataclass
class ObjMeshData:
    obj_path: str
    polydata: vtk.vtkPolyData
    points: np.ndarray
    faces: np.ndarray
    patient_id: str
    jaw: str


@dataclass
class AnnotationData:
    json_path: str
    patient_id: str
    jaw: str
    labels: np.ndarray
    instances: np.ndarray


def parse_case_metadata_from_stem(file_stem: str) -> Tuple[str, str]:
    """兼容旧脚本 [json_data](标注_整牙.py:262) 的命名回退规则。"""
    parts = file_stem.split("_")
    patient_id = parts[0] if parts else file_stem
    jaw = parts[1] if len(parts) > 1 else "unknown"
    return patient_id, jaw


def _extract_faces_from_polydata(polydata: vtk.vtkPolyData) -> np.ndarray:
    polys = polydata.GetPolys()
    if polys is None or polys.GetNumberOfCells() == 0:
        return np.empty((0, 3), dtype=np.int32)

    raw = vtk_to_numpy(polys.GetData())
    faces: List[List[int]] = []
    cursor = 0

    while cursor < len(raw):
        point_count = int(raw[cursor])
        cursor += 1
        cell = raw[cursor: cursor + point_count]
        cursor += point_count

        if point_count == 3:
            faces.append([int(cell[0]), int(cell[1]), int(cell[2])])
            continue

        for index in range(1, point_count - 1):
            faces.append([int(cell[0]), int(cell[index]), int(cell[index + 1])])

    if not faces:
        return np.empty((0, 3), dtype=np.int32)

    return np.asarray(faces, dtype=np.int32)


@contextmanager
def _vtk_warning_suppressed():
    previous_global_warning_display = None
    previous_stderr_verbosity = None

    vtk_object = getattr(vtk, "vtkObject", None)
    if vtk_object is not None and hasattr(vtk_object, "GetGlobalWarningDisplay"):
        previous_global_warning_display = int(vtk_object.GetGlobalWarningDisplay())

    vtk_logger = getattr(vtk, "vtkLogger", None)
    if vtk_logger is not None and hasattr(vtk_logger, "GetStderrVerbosity"):
        previous_stderr_verbosity = vtk_logger.GetStderrVerbosity()

    try:
        if vtk_logger is not None and hasattr(vtk_logger, "SetStderrVerbosity"):
            error_level = getattr(vtk_logger, "VERBOSITY_ERROR", None)
            if error_level is not None:
                vtk_logger.SetStderrVerbosity(error_level)

        if vtk_object is not None and hasattr(vtk_object, "SetGlobalWarningDisplay"):
            vtk_object.SetGlobalWarningDisplay(0)
        elif vtk_object is not None and hasattr(vtk_object, "GlobalWarningDisplayOff"):
            vtk_object.GlobalWarningDisplayOff()

        yield
    finally:
        if vtk_logger is not None and hasattr(vtk_logger, "SetStderrVerbosity") and previous_stderr_verbosity is not None:
            vtk_logger.SetStderrVerbosity(previous_stderr_verbosity)

        if vtk_object is not None and hasattr(vtk_object, "SetGlobalWarningDisplay") and previous_global_warning_display is not None:
            vtk_object.SetGlobalWarningDisplay(int(previous_global_warning_display))
        elif vtk_object is not None and previous_global_warning_display:
            if hasattr(vtk_object, "GlobalWarningDisplayOn"):
                vtk_object.GlobalWarningDisplayOn()


def load_obj_mesh(obj_path: str) -> ObjMeshData:
    reader = vtk.vtkOBJReader()
    reader.SetFileName(obj_path)
    with _vtk_warning_suppressed():
        reader.Update()

    triangle_filter = vtk.vtkTriangleFilter()
    triangle_filter.SetInputData(reader.GetOutput())
    triangle_filter.Update()

    polydata = triangle_filter.GetOutput()
    points_data = polydata.GetPoints()
    if points_data is None or points_data.GetNumberOfPoints() == 0:
        raise ValueError(f"OBJ 模型为空或读取失败: {obj_path}")

    points = vtk_to_numpy(points_data.GetData()).astype(np.float64, copy=False)
    faces = _extract_faces_from_polydata(polydata)

    file_stem = Path(obj_path).stem
    patient_id, jaw = parse_case_metadata_from_stem(file_stem)

    return ObjMeshData(
        obj_path=obj_path,
        polydata=polydata,
        points=points,
        faces=faces,
        patient_id=patient_id,
        jaw=jaw,
    )


def load_annotation_json(json_path: str, vertex_count: int) -> AnnotationData:
    file_stem = Path(json_path).stem
    fallback_patient_id, fallback_jaw = parse_case_metadata_from_stem(file_stem)

    with open(json_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    labels = np.asarray(payload.get("labels", []), dtype=np.int32)
    instances = np.asarray(payload.get("instances", []), dtype=np.int32)

    if len(labels) != vertex_count:
        raise ValueError(
            f"labels 长度与顶点数不一致: labels={len(labels)}, vertices={vertex_count}"
        )

    if len(instances) != vertex_count:
        instances = np.zeros(vertex_count, dtype=np.int32)

    return AnnotationData(
        json_path=json_path,
        patient_id=str(payload.get("id_patient", fallback_patient_id)),
        jaw=str(payload.get("jaw", fallback_jaw)),
        labels=labels,
        instances=instances,
    )


def create_json_backup(json_path: str) -> str | None:
    if not os.path.exists(json_path):
        return None

    backup_path = json_path + JSON_BACKUP_SUFFIX
    with open(json_path, "r", encoding="utf-8") as source:
        content = source.read()
    with open(backup_path, "w", encoding="utf-8") as target:
        target.write(content)
    return backup_path


def save_annotation_json(
    json_path: str,
    patient_id: str,
    jaw: str,
    labels: np.ndarray,
    instances: np.ndarray,
    create_backup: bool = True,
) -> None:
    if create_backup:
        create_json_backup(json_path)

    payload = {
        "id_patient": patient_id,
        "jaw": jaw,
        "labels": np.asarray(labels, dtype=np.int32).tolist(),
        "instances": np.asarray(instances, dtype=np.int32).tolist(),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False)
