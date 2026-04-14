from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class LabelEditAction:
    vertex_indices: np.ndarray
    before_labels: np.ndarray
    after_labels: np.ndarray
    description: str = ""

    @classmethod
    def create(
        cls,
        vertex_indices: np.ndarray,
        before_labels: np.ndarray,
        after_labels: np.ndarray,
        description: str = "",
    ) -> "LabelEditAction":
        return cls(
            vertex_indices=np.asarray(vertex_indices, dtype=np.int32).copy(),
            before_labels=np.asarray(before_labels, dtype=np.int32).copy(),
            after_labels=np.asarray(after_labels, dtype=np.int32).copy(),
            description=description,
        )

    def is_empty(self) -> bool:
        return self.vertex_indices.size == 0


class EditHistory:
    def __init__(self) -> None:
        self.undo_stack: List[LabelEditAction] = []
        self.redo_stack: List[LabelEditAction] = []
        self.revision: int = 0
        self.saved_revision: int = 0

    def clear(self) -> None:
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.revision = 0
        self.saved_revision = 0

    def can_undo(self) -> bool:
        return bool(self.undo_stack)

    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    def is_dirty(self) -> bool:
        return self.revision != self.saved_revision

    def mark_saved(self) -> None:
        self.saved_revision = self.revision

    def push(self, action: LabelEditAction) -> None:
        if action.is_empty():
            return

        self.undo_stack.append(action)
        self.redo_stack.clear()
        self.revision += 1

    def undo(self, labels: np.ndarray) -> LabelEditAction | None:
        if not self.undo_stack:
            return None

        action = self.undo_stack.pop()
        labels[np.asarray(action.vertex_indices, dtype=np.int32)] = np.asarray(
            action.before_labels,
            dtype=np.int32,
        )
        self.redo_stack.append(action)
        self.revision -= 1
        return action

    def redo(self, labels: np.ndarray) -> LabelEditAction | None:
        if not self.redo_stack:
            return None

        action = self.redo_stack.pop()
        labels[np.asarray(action.vertex_indices, dtype=np.int32)] = np.asarray(
            action.after_labels,
            dtype=np.int32,
        )
        self.undo_stack.append(action)
        self.revision += 1
        return action
