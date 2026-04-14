from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from app.core.constants import SUPPORTED_MODEL_EXTENSIONS


@dataclass(frozen=True)
class CaseEntry:
    obj_path: str
    json_path: str
    relative_path: str
    file_stem: str


class CaseRepository:
    def __init__(self) -> None:
        self.base_dir: str = ""
        self.cases: List[CaseEntry] = []
        self.current_index: int = -1

    def scan(self, base_dir: str) -> List[CaseEntry]:
        root = Path(base_dir)
        if not root.exists() or not root.is_dir():
            raise ValueError(f"无效目录: {base_dir}")

        discovered: List[CaseEntry] = []
        for obj_path in root.rglob("*"):
            if not obj_path.is_file():
                continue
            if obj_path.suffix.lower() not in SUPPORTED_MODEL_EXTENSIONS:
                continue
            if obj_path.name.lower().endswith("_uv.obj"):
                continue

            json_path = obj_path.with_suffix(".json")
            if not json_path.exists():
                continue

            relative_path = obj_path.relative_to(root).as_posix()
            discovered.append(
                CaseEntry(
                    obj_path=str(obj_path),
                    json_path=str(json_path),
                    relative_path=relative_path,
                    file_stem=obj_path.stem,
                )
            )

        discovered.sort(key=lambda item: item.relative_path.lower())

        self.base_dir = str(root)
        self.cases = discovered
        self.current_index = 0 if discovered else -1
        return list(self.cases)

    def clear(self) -> None:
        self.base_dir = ""
        self.cases = []
        self.current_index = -1

    def count(self) -> int:
        return len(self.cases)

    def is_empty(self) -> bool:
        return not self.cases

    def get_case(self, index: int) -> CaseEntry:
        if index < 0 or index >= len(self.cases):
            raise IndexError(f"病例索引越界: {index}")
        return self.cases[index]

    def get_current(self) -> CaseEntry | None:
        if self.current_index < 0 or self.current_index >= len(self.cases):
            return None
        return self.cases[self.current_index]

    def set_current_index(self, index: int) -> CaseEntry:
        case = self.get_case(index)
        self.current_index = index
        return case

    def move_next(self) -> CaseEntry | None:
        if self.current_index < len(self.cases) - 1:
            self.current_index += 1
            return self.cases[self.current_index]
        return None

    def move_previous(self) -> CaseEntry | None:
        if self.current_index > 0:
            self.current_index -= 1
            return self.cases[self.current_index]
        return None
