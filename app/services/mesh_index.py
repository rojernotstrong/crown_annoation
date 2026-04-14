from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List

import numpy as np
from scipy.spatial import KDTree


@dataclass
class MeshIndex:
    points: np.ndarray
    faces: np.ndarray
    kdtree: KDTree
    vertex_neighbors: List[np.ndarray]
    vertex_to_faces: List[np.ndarray]
    face_normals: np.ndarray
    vertex_normals: np.ndarray

    @classmethod
    def build(cls, points: np.ndarray, faces: np.ndarray) -> "MeshIndex":
        normalized_points = np.asarray(points, dtype=np.float64)
        normalized_faces = np.asarray(faces, dtype=np.int32)
        vertex_count = len(normalized_points)

        vertex_neighbor_sets = [set() for _ in range(vertex_count)]
        vertex_face_lists: List[List[int]] = [[] for _ in range(vertex_count)]

        for face_index, face in enumerate(normalized_faces):
            if len(face) < 3:
                continue

            a, b, c = int(face[0]), int(face[1]), int(face[2])
            vertex_neighbor_sets[a].update((b, c))
            vertex_neighbor_sets[b].update((a, c))
            vertex_neighbor_sets[c].update((a, b))

            vertex_face_lists[a].append(face_index)
            vertex_face_lists[b].append(face_index)
            vertex_face_lists[c].append(face_index)

        vertex_neighbors = [
            np.asarray(sorted(neighbors), dtype=np.int32)
            for neighbors in vertex_neighbor_sets
        ]
        vertex_to_faces = [
            np.asarray(face_indices, dtype=np.int32)
            for face_indices in vertex_face_lists
        ]

        face_normals = cls._compute_face_normals(normalized_points, normalized_faces)
        vertex_normals = cls._compute_vertex_normals(
            vertex_count=vertex_count,
            faces=normalized_faces,
            face_normals=face_normals,
            vertex_to_faces=vertex_to_faces,
        )

        return cls(
            points=normalized_points,
            faces=normalized_faces,
            kdtree=KDTree(normalized_points),
            vertex_neighbors=vertex_neighbors,
            vertex_to_faces=vertex_to_faces,
            face_normals=face_normals,
            vertex_normals=vertex_normals,
        )

    @staticmethod
    def _compute_face_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
        if len(faces) == 0:
            return np.empty((0, 3), dtype=np.float64)

        triangles = points[faces]
        edge_1 = triangles[:, 1] - triangles[:, 0]
        edge_2 = triangles[:, 2] - triangles[:, 0]
        normals = np.cross(edge_1, edge_2)

        lengths = np.linalg.norm(normals, axis=1)
        valid_mask = lengths > 1e-12
        normals[valid_mask] = normals[valid_mask] / lengths[valid_mask][:, None]
        normals[~valid_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return normals

    @staticmethod
    def _compute_vertex_normals(
        vertex_count: int,
        faces: np.ndarray,
        face_normals: np.ndarray,
        vertex_to_faces: List[np.ndarray],
    ) -> np.ndarray:
        vertex_normals = np.zeros((vertex_count, 3), dtype=np.float64)

        for vertex_index in range(vertex_count):
            related_faces = vertex_to_faces[vertex_index]
            if related_faces.size == 0:
                vertex_normals[vertex_index] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                continue

            normal_sum = np.sum(face_normals[related_faces], axis=0)
            length = np.linalg.norm(normal_sum)
            if length <= 1e-12:
                vertex_normals[vertex_index] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                continue

            vertex_normals[vertex_index] = normal_sum / length

        return vertex_normals

    def query_radius(self, center: np.ndarray, radius: float) -> np.ndarray:
        indices = self.kdtree.query_ball_point(np.asarray(center, dtype=np.float64), float(radius))
        return np.asarray(indices, dtype=np.int32)

    def find_nearest_vertex(self, position: np.ndarray) -> int:
        _, index = self.kdtree.query(np.asarray(position, dtype=np.float64))
        return int(index)

    def collect_connected_component(self, seed_vertex: int, labels: np.ndarray) -> np.ndarray:
        seed_vertex = int(seed_vertex)
        normalized_labels = np.asarray(labels, dtype=np.int32)
        if seed_vertex < 0 or seed_vertex >= len(normalized_labels):
            return np.empty(0, dtype=np.int32)

        target_label = int(normalized_labels[seed_vertex])
        visited = np.zeros(len(normalized_labels), dtype=bool)
        queue: Deque[int] = deque([seed_vertex])
        visited[seed_vertex] = True
        component: List[int] = []

        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in self.vertex_neighbors[current]:
                neighbor = int(neighbor)
                if visited[neighbor]:
                    continue
                if int(normalized_labels[neighbor]) != target_label:
                    continue
                visited[neighbor] = True
                queue.append(neighbor)

        return np.asarray(component, dtype=np.int32)

    def get_component_neighbor_labels(self, component: np.ndarray, labels: np.ndarray) -> Dict[int, int]:
        component_set = {int(index) for index in np.asarray(component, dtype=np.int32)}
        normalized_labels = np.asarray(labels, dtype=np.int32)
        neighbor_counts: Dict[int, int] = {}

        for vertex_index in component_set:
            for neighbor in self.vertex_neighbors[vertex_index]:
                neighbor = int(neighbor)
                if neighbor in component_set:
                    continue
                label = int(normalized_labels[neighbor])
                neighbor_counts[label] = neighbor_counts.get(label, 0) + 1

        return neighbor_counts

    def filter_by_normal_angle(
        self,
        candidate_vertices: np.ndarray,
        reference_vertex: int,
        max_angle_degrees: float,
    ) -> np.ndarray:
        candidates = np.asarray(candidate_vertices, dtype=np.int32)
        if candidates.size == 0:
            return candidates

        reference_normal = self.vertex_normals[int(reference_vertex)]
        candidate_normals = self.vertex_normals[candidates]
        cos_threshold = np.cos(np.deg2rad(float(max_angle_degrees)))
        dot_values = np.einsum("ij,j->i", candidate_normals, reference_normal)
        keep_mask = dot_values >= cos_threshold
        return candidates[keep_mask]

    def filter_by_view_direction(
        self,
        candidate_vertices: np.ndarray,
        camera_position: np.ndarray,
        min_view_dot: float = 0.05,
    ) -> np.ndarray:
        candidates = np.asarray(candidate_vertices, dtype=np.int32)
        if candidates.size == 0:
            return candidates

        camera = np.asarray(camera_position, dtype=np.float64)
        candidate_points = self.points[candidates]
        candidate_normals = self.vertex_normals[candidates]
        view_vectors = camera - candidate_points
        lengths = np.linalg.norm(view_vectors, axis=1)
        valid_mask = lengths > 1e-12
        if not np.any(valid_mask):
            return np.empty(0, dtype=np.int32)

        normalized_view_vectors = np.zeros_like(view_vectors)
        normalized_view_vectors[valid_mask] = view_vectors[valid_mask] / lengths[valid_mask][:, None]
        dot_values = np.einsum("ij,ij->i", candidate_normals, normalized_view_vectors)
        keep_mask = valid_mask & (dot_values >= float(min_view_dot))
        return candidates[keep_mask]
