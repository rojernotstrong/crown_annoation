from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Deque, Dict, List, Optional

import numpy as np

from app.services.mesh_index import MeshIndex


@dataclass
class MagicWandSelection:
    seed_vertex: int
    label: int
    vertex_indices: np.ndarray


@dataclass
class SmoothingResult:
    vertex_indices: np.ndarray
    before_labels: np.ndarray
    after_labels: np.ndarray

    def is_empty(self) -> bool:
        return self.vertex_indices.size == 0


@dataclass
class LoopFillSession:
    control_vertices: List[int] = field(default_factory=list)
    path_vertices: List[int] = field(default_factory=list)
    closed: bool = False
    fill_seed_vertex: int | None = None


@dataclass
class LoopFillPreview:
    boundary_vertices: np.ndarray
    suggested_fill_vertices: np.ndarray


@dataclass
class DespeckleResult:
    vertex_indices: np.ndarray
    before_labels: np.ndarray
    after_labels: np.ndarray

    def is_empty(self) -> bool:
        return self.vertex_indices.size == 0


def select_magic_wand_component(
    mesh_index: MeshIndex,
    labels: np.ndarray,
    seed_vertex: int,
) -> MagicWandSelection:
    normalized_labels = np.asarray(labels, dtype=np.int32)
    seed_vertex = int(seed_vertex)

    if seed_vertex < 0 or seed_vertex >= len(normalized_labels):
        return MagicWandSelection(
            seed_vertex=seed_vertex,
            label=0,
            vertex_indices=np.empty(0, dtype=np.int32),
        )

    label_value = int(normalized_labels[seed_vertex])
    if label_value == 0:
        return MagicWandSelection(
            seed_vertex=seed_vertex,
            label=0,
            vertex_indices=np.empty(0, dtype=np.int32),
        )

    component = mesh_index.collect_connected_component(seed_vertex, normalized_labels)
    return MagicWandSelection(
        seed_vertex=seed_vertex,
        label=label_value,
        vertex_indices=np.asarray(component, dtype=np.int32),
    )


def replace_vertices_label(
    labels: np.ndarray,
    vertex_indices: np.ndarray,
    new_label: int,
) -> SmoothingResult:
    normalized_labels = np.asarray(labels, dtype=np.int32)
    indices = np.asarray(vertex_indices, dtype=np.int32)
    if indices.size == 0:
        return SmoothingResult(
            vertex_indices=np.empty(0, dtype=np.int32),
            before_labels=np.empty(0, dtype=np.int32),
            after_labels=np.empty(0, dtype=np.int32),
        )

    before = normalized_labels[indices].copy()
    change_mask = before != int(new_label)
    changed_indices = indices[change_mask]
    if changed_indices.size == 0:
        return SmoothingResult(
            vertex_indices=np.empty(0, dtype=np.int32),
            before_labels=np.empty(0, dtype=np.int32),
            after_labels=np.empty(0, dtype=np.int32),
        )

    changed_before = before[change_mask]
    changed_after = np.full(changed_indices.shape, int(new_label), dtype=np.int32)
    normalized_labels[changed_indices] = int(new_label)
    return SmoothingResult(
        vertex_indices=changed_indices,
        before_labels=changed_before,
        after_labels=changed_after,
    )


def smooth_boundary_majority_vote(
    mesh_index: MeshIndex,
    labels: np.ndarray,
    focus_vertices: np.ndarray,
    locked_label: int | None = None,
    iterations: int = 1,
) -> SmoothingResult:
    normalized_labels = np.asarray(labels, dtype=np.int32)
    focus = np.asarray(focus_vertices, dtype=np.int32)
    if focus.size == 0:
        return SmoothingResult(
            vertex_indices=np.empty(0, dtype=np.int32),
            before_labels=np.empty(0, dtype=np.int32),
            after_labels=np.empty(0, dtype=np.int32),
        )

    tracked_indices: Dict[int, int] = {}
    original_labels = normalized_labels.copy()
    working = normalized_labels.copy()

    for _ in range(max(1, int(iterations))):
        proposed_changes: Dict[int, int] = {}

        for vertex_index in focus.tolist():
            neighbors = mesh_index.vertex_neighbors[int(vertex_index)]
            if len(neighbors) == 0:
                continue

            current_label = int(working[int(vertex_index)])
            if locked_label is not None and current_label != int(locked_label):
                continue

            neighbor_labels = [int(working[int(neighbor)]) for neighbor in neighbors]
            unique_neighbor_labels = set(neighbor_labels)
            if len(unique_neighbor_labels) <= 1 and current_label in unique_neighbor_labels:
                continue

            counts: Dict[int, int] = {}
            for neighbor_label in neighbor_labels:
                counts[neighbor_label] = counts.get(neighbor_label, 0) + 1

            majority_label = max(counts.items(), key=lambda item: (item[1], -item[0]))[0]
            if majority_label != current_label:
                proposed_changes[int(vertex_index)] = int(majority_label)

        if not proposed_changes:
            break

        for vertex_index, new_label in proposed_changes.items():
            working[vertex_index] = int(new_label)
            tracked_indices[vertex_index] = original_labels[vertex_index]

    if not tracked_indices:
        return SmoothingResult(
            vertex_indices=np.empty(0, dtype=np.int32),
            before_labels=np.empty(0, dtype=np.int32),
            after_labels=np.empty(0, dtype=np.int32),
        )

    changed_indices = np.asarray(sorted(tracked_indices.keys()), dtype=np.int32)
    before_labels = np.asarray([tracked_indices[int(index)] for index in changed_indices], dtype=np.int32)
    after_labels = working[changed_indices].copy()
    normalized_labels[changed_indices] = after_labels

    return SmoothingResult(
        vertex_indices=changed_indices,
        before_labels=before_labels,
        after_labels=after_labels,
    )


def despeckle_small_components(
    mesh_index: MeshIndex,
    labels: np.ndarray,
    max_component_size: int = 50,
) -> DespeckleResult:
    normalized_labels = np.asarray(labels, dtype=np.int32)
    vertex_count = len(normalized_labels)
    visited = np.zeros(vertex_count, dtype=bool)
    replacements: Dict[int, int] = {}

    for seed_vertex in range(vertex_count):
        if visited[seed_vertex]:
            continue

        label_value = int(normalized_labels[seed_vertex])
        if label_value == 0:
            visited[seed_vertex] = True
            continue

        component = mesh_index.collect_connected_component(seed_vertex, normalized_labels)
        for vertex_index in component.tolist():
            visited[int(vertex_index)] = True

        if component.size == 0 or component.size > int(max_component_size):
            continue

        neighbor_counts = mesh_index.get_component_neighbor_labels(component, normalized_labels)
        filtered_neighbors = {label: count for label, count in neighbor_counts.items() if int(label) != label_value}
        if not filtered_neighbors:
            continue

        replacement_label = max(filtered_neighbors.items(), key=lambda item: (item[1], -item[0]))[0]
        for vertex_index in component.tolist():
            replacements[int(vertex_index)] = int(replacement_label)

    if not replacements:
        return DespeckleResult(
            vertex_indices=np.empty(0, dtype=np.int32),
            before_labels=np.empty(0, dtype=np.int32),
            after_labels=np.empty(0, dtype=np.int32),
        )

    changed_indices = np.asarray(sorted(replacements.keys()), dtype=np.int32)
    before_labels = normalized_labels[changed_indices].copy()
    after_labels = np.asarray([replacements[int(index)] for index in changed_indices], dtype=np.int32)
    normalized_labels[changed_indices] = after_labels

    return DespeckleResult(
        vertex_indices=changed_indices,
        before_labels=before_labels,
        after_labels=after_labels,
    )


def _point_to_segment_distance(points: np.ndarray, start_point: np.ndarray, end_point: np.ndarray) -> np.ndarray:
    segment = end_point - start_point
    length_sq = float(np.dot(segment, segment))
    if length_sq <= 1e-12:
        return np.linalg.norm(points - start_point[None, :], axis=1)

    projections = np.einsum("ij,j->i", points - start_point[None, :], segment) / length_sq
    projections = np.clip(projections, 0.0, 1.0)
    closest = start_point[None, :] + projections[:, None] * segment[None, :]
    return np.linalg.norm(points - closest, axis=1)


def _estimate_vertex_scale(mesh_index: MeshIndex, vertex_id: int) -> float:
    neighbors = mesh_index.vertex_neighbors[int(vertex_id)]
    if len(neighbors) == 0:
        return 1.0
    center = mesh_index.points[int(vertex_id)]
    neighbor_points = mesh_index.points[np.asarray(neighbors, dtype=np.int32)]
    distances = np.linalg.norm(neighbor_points - center[None, :], axis=1)
    valid = distances[distances > 1e-9]
    if valid.size == 0:
        return 1.0
    return float(np.median(valid))


def _shortest_path_vertices(
    mesh_index: MeshIndex,
    start_vertex: int,
    end_vertex: int,
    allowed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    start = int(start_vertex)
    end = int(end_vertex)
    if start == end:
        return np.asarray([start], dtype=np.int32)

    if allowed_mask is None:
        effective_allowed_mask = np.ones(len(mesh_index.points), dtype=bool)
    else:
        effective_allowed_mask = np.asarray(allowed_mask, dtype=bool).reshape(-1)
        if effective_allowed_mask.size != len(mesh_index.points):
            effective_allowed_mask = np.ones(len(mesh_index.points), dtype=bool)
        else:
            effective_allowed_mask = effective_allowed_mask.copy()
    effective_allowed_mask[start] = True
    effective_allowed_mask[end] = True

    start_point = mesh_index.points[start]
    end_point = mesh_index.points[end]
    direct_distance = float(np.linalg.norm(end_point - start_point))
    local_scale = max(_estimate_vertex_scale(mesh_index, start), _estimate_vertex_scale(mesh_index, end), 0.5)

    point_distances_to_segment = _point_to_segment_distance(mesh_index.points, start_point, end_point)
    endpoint_distance = np.minimum(
        np.linalg.norm(mesh_index.points - start_point[None, :], axis=1),
        np.linalg.norm(mesh_index.points - end_point[None, :], axis=1),
    )

    def _normalize_vector(vector: np.ndarray) -> np.ndarray:
        normalized = np.asarray(vector, dtype=np.float64)
        length = float(np.linalg.norm(normalized))
        if length <= 1e-12:
            return np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return normalized / length

    start_normal = _normalize_vector(mesh_index.vertex_normals[start])
    end_normal = _normalize_vector(mesh_index.vertex_normals[end])
    reference_normal = _normalize_vector(start_normal + end_normal)
    vertex_normal_alignment = np.clip(
        np.einsum("ij,j->i", mesh_index.vertex_normals, reference_normal),
        -1.0,
        1.0,
    )
    same_side_mask = vertex_normal_alignment >= 0.10

    def _reconstruct_path(parent: Dict[int, int]) -> np.ndarray:
        path: List[int] = [end]
        cursor = end
        while parent[cursor] != -1:
            cursor = parent[cursor]
            path.append(cursor)
        path.reverse()
        return np.asarray(path, dtype=np.int32)

    def _run_dijkstra(
        search_mask: Optional[np.ndarray],
        leash_radius: float,
        soft_outside_penalty: bool,
    ) -> Optional[np.ndarray]:
        best_distance: Dict[int, float] = {start: 0.0}
        parent: Dict[int, int] = {start: -1}
        heap: List[tuple[float, int]] = [(0.0, start)]

        while heap:
            current_distance, current_vertex = heappop(heap)
            if current_vertex == end:
                return _reconstruct_path(parent)
            if current_distance > best_distance.get(current_vertex, float("inf")):
                continue

            current_point = mesh_index.points[current_vertex]
            for neighbor in mesh_index.vertex_neighbors[current_vertex]:
                neighbor = int(neighbor)
                if search_mask is not None and not search_mask[neighbor]:
                    continue

                edge_length = float(np.linalg.norm(mesh_index.points[neighbor] - current_point))
                deviation_ratio = float(point_distances_to_segment[neighbor] / max(leash_radius, 1e-6))
                normal_penalty = max(0.0, 1.0 - float(max(vertex_normal_alignment[neighbor], 0.0)))
                cost_multiplier = 1.0 + 1.5 * deviation_ratio + 1.2 * normal_penalty
                if soft_outside_penalty:
                    if not effective_allowed_mask[neighbor]:
                        cost_multiplier += 8.0
                    if not same_side_mask[neighbor]:
                        cost_multiplier += 4.0

                new_distance = current_distance + edge_length * cost_multiplier
                if new_distance >= best_distance.get(neighbor, float("inf")):
                    continue
                best_distance[neighbor] = new_distance
                parent[neighbor] = current_vertex
                heappush(heap, (new_distance, neighbor))

        return None

    leash_candidates = [
        max(direct_distance * 0.20, local_scale * 3.0),
        max(direct_distance * 0.35, local_scale * 4.5),
        max(direct_distance * 0.55, local_scale * 6.5),
        max(direct_distance * 0.80, local_scale * 9.0),
    ]

    for leash_radius in leash_candidates:
        corridor_mask = (
            (point_distances_to_segment <= leash_radius)
            | (endpoint_distance <= leash_radius)
        )
        search_mask = effective_allowed_mask & corridor_mask & same_side_mask
        search_mask[start] = True
        search_mask[end] = True
        path = _run_dijkstra(search_mask, leash_radius, soft_outside_penalty=False)
        if path is not None:
            return path

    relaxed_leash = max(direct_distance * 0.80, local_scale * 9.0)
    relaxed_mask = effective_allowed_mask & same_side_mask
    relaxed_mask[start] = True
    relaxed_mask[end] = True
    relaxed_path = _run_dijkstra(relaxed_mask, relaxed_leash, soft_outside_penalty=False)
    if relaxed_path is not None:
        return relaxed_path

    fallback_leash = max(direct_distance, local_scale * 12.0)
    fallback_path = _run_dijkstra(None, fallback_leash, soft_outside_penalty=True)
    if fallback_path is not None:
        return fallback_path

    return np.asarray([start], dtype=np.int32)


def add_loop_fill_control_vertex(
    session: LoopFillSession,
    vertex_id: int,
    mesh_index: Optional[MeshIndex] = None,
    allowed_mask: Optional[np.ndarray] = None,
) -> LoopFillSession:
    normalized_vertex = int(vertex_id)
    if session.control_vertices and int(session.control_vertices[-1]) == normalized_vertex:
        return session

    if not session.control_vertices:
        session.control_vertices.append(normalized_vertex)
        session.path_vertices.append(normalized_vertex)
        return session

    previous_vertex = int(session.control_vertices[-1])
    session.control_vertices.append(normalized_vertex)

    if mesh_index is None:
        segment = np.asarray([previous_vertex, normalized_vertex], dtype=np.int32)
    else:
        segment = _shortest_path_vertices(
            mesh_index,
            previous_vertex,
            normalized_vertex,
            allowed_mask=allowed_mask,
        )

    if not session.path_vertices:
        session.path_vertices = segment.tolist()
    else:
        session.path_vertices.extend(int(index) for index in segment[1:])

    return session


def close_loop_fill_session(
    session: LoopFillSession,
    mesh_index: Optional[MeshIndex] = None,
    allowed_mask: Optional[np.ndarray] = None,
) -> LoopFillSession:
    if len(session.control_vertices) < 3:
        return session

    session.closed = True
    first_vertex = int(session.control_vertices[0])
    last_vertex = int(session.control_vertices[-1])

    if mesh_index is None:
        segment = np.asarray([last_vertex, first_vertex], dtype=np.int32)
    else:
        segment = _shortest_path_vertices(
            mesh_index,
            last_vertex,
            first_vertex,
            allowed_mask=allowed_mask,
        )

    if not session.path_vertices:
        session.path_vertices = segment.tolist()
    else:
        session.path_vertices.extend(int(index) for index in segment[1:])
    return session


def preview_loop_fill_region(
    mesh_index: MeshIndex,
    labels: np.ndarray,
    session: LoopFillSession,
    fill_seed_vertex: int,
    allowed_mask: Optional[np.ndarray] = None,
) -> LoopFillPreview:
    boundary_vertices = np.asarray(session.path_vertices, dtype=np.int32)
    if not session.closed or boundary_vertices.size == 0:
        return LoopFillPreview(
            boundary_vertices=boundary_vertices,
            suggested_fill_vertices=np.empty(0, dtype=np.int32),
        )

    normalized_labels = np.asarray(labels, dtype=np.int32)
    seed_vertex = int(fill_seed_vertex)
    if seed_vertex < 0 or seed_vertex >= len(normalized_labels):
        return LoopFillPreview(
            boundary_vertices=boundary_vertices,
            suggested_fill_vertices=np.empty(0, dtype=np.int32),
        )

    if allowed_mask is None:
        effective_allowed_mask = np.ones(len(normalized_labels), dtype=bool)
    else:
        effective_allowed_mask = np.asarray(allowed_mask, dtype=bool).reshape(-1)
        if effective_allowed_mask.size != len(normalized_labels):
            effective_allowed_mask = np.ones(len(normalized_labels), dtype=bool)
        else:
            effective_allowed_mask = effective_allowed_mask.copy()

    boundary_set = {int(index) for index in boundary_vertices.tolist()}
    if seed_vertex in boundary_set or not effective_allowed_mask[seed_vertex]:
        return LoopFillPreview(
            boundary_vertices=boundary_vertices,
            suggested_fill_vertices=np.empty(0, dtype=np.int32),
        )

    session.fill_seed_vertex = seed_vertex
    visited = np.zeros(len(normalized_labels), dtype=bool)
    queue: Deque[int] = deque([seed_vertex])
    visited[seed_vertex] = True
    fill_vertices: List[int] = []

    while queue:
        current = queue.popleft()
        if current not in boundary_set and effective_allowed_mask[current]:
            fill_vertices.append(current)

        for neighbor in mesh_index.vertex_neighbors[current]:
            neighbor = int(neighbor)
            if visited[neighbor] or neighbor in boundary_set:
                continue
            if not effective_allowed_mask[neighbor]:
                continue
            visited[neighbor] = True
            queue.append(neighbor)

    return LoopFillPreview(
        boundary_vertices=boundary_vertices,
        suggested_fill_vertices=np.asarray(fill_vertices, dtype=np.int32),
    )
