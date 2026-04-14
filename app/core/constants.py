from typing import Dict, List, Tuple


APP_NAME = "3D牙齿二次标注与精修软件"
JSON_BACKUP_SUFFIX = ".backup"
DEFAULT_BRUSH_RADIUS = 1.2
DEFAULT_BRUSH_LABEL = 11
DEFAULT_SMALL_COMPONENT_THRESHOLD = 50
SUPPORTED_MODEL_EXTENSIONS = (".obj",)
ORTHOGRAPHIC_VIEW_KEYS = ("occlusal", "buccal", "lingual")

FDI_LABELS: List[int] = [
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
]

UPPER_ARCH_LABELS: List[int] = [
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
]

LOWER_ARCH_LABELS: List[int] = [
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
]

TOOTH_BASE_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (255, 60, 60),
    2: (255, 170, 0),
    3: (255, 240, 0),
    4: (50, 255, 50),
    5: (0, 240, 240),
    6: (60, 120, 255),
    7: (160, 60, 255),
    8: (255, 110, 180),
}

GINGIVA_COLOR: Tuple[int, int, int] = (220, 220, 220)
UNKNOWN_LABEL_COLOR: Tuple[int, int, int] = (180, 180, 180)
LEFT_SIDE_QUADRANTS = {2, 3, 6, 7}


def get_color_by_label(label: int) -> Tuple[int, int, int]:
    """保持与 [new_showname.py](new_showname.py) 一致的牙位配色规则。"""
    if label == 0:
        return GINGIVA_COLOR

    suffix = label % 10
    quadrant = label // 10
    color = TOOTH_BASE_COLORS.get(suffix, UNKNOWN_LABEL_COLOR)

    if quadrant in LEFT_SIDE_QUADRANTS:
        return tuple(int(channel * 0.65) for channel in color)

    return color


def is_valid_fdi_label(label: int) -> bool:
    return label == 0 or label in FDI_LABELS
