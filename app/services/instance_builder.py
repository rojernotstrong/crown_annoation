from __future__ import annotations

from collections import deque
from typing import Deque, List

import numpy as np


def _build_vertex_adjacency(vertex_count: int, faces: np.ndarray) -> List[List[int]]:
    adjacency_sets = [set() for _ in range(vertex_count)]

    for face in np.asarray(faces, dtype=np.int32):
        if len(face) < 3:
            continue

        a, b, c = int(face[0]), int(face[1]), int(face[2])
        adjacency_sets[a].update((b, c))
        adjacency_sets[b].update((a, c))
        adjacency_sets[c].update((a, b))

    return [sorted(neighbors) for neighbors in adjacency_sets]


def build_instances_from_labels(labels: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """
    按当前逐顶点 `labels` 重建逐顶点 `instances`。

    规则：
    1. 仅对非 0 标签生成 instance。
    2. 连通性基于网格拓扑，而不是空间距离。
    3. instance 编号顺序稳定：先按 label 升序，再按连通域最小顶点索引升序。
    """
    normalized_labels = np.asarray(labels, dtype=np.int32)
    vertex_count = len(normalized_labels)
    instances = np.zeros(vertex_count, dtype=np.int32)

    if vertex_count == 0:
        return instances

    adjacency = _build_vertex_adjacency(vertex_count, np.asarray(faces, dtype=np.int32))
    visited = np.zeros(vertex_count, dtype=bool)
    next_instance_id = 1

    for label in sorted(int(value) for value in np.unique(normalized_labels) if int(value) != 0):
        candidate_indices = np.flatnonzero(normalized_labels == label)

        for seed in candidate_indices:
            seed_index = int(seed)
            if visited[seed_index]:
                continue

            queue: Deque[int] = deque([seed_index])
            component: List[int] = []
            visited[seed_index] = True

            while queue:
                current = queue.popleft()
                component.append(current)

                for neighbor in adjacency[current]:
                    if visited[neighbor]:
                        continue
                    if normalized_labels[neighbor] != label:
                        continue
                    visited[neighbor] = True
                    queue.append(neighbor)

            for vertex_index in component:
                instances[vertex_index] = next_instance_id

            next_instance_id += 1

    return instances
