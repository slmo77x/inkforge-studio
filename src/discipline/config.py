from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Tuple


class QualityMode(str, Enum):
    FAST = "FAST"
    NORMAL = "NORMAL"
    DETAILED = "DETAILED"
    ULTRA = "ULTRA"

    @classmethod
    def from_string(cls, value: str) -> "QualityMode":
        normalized = value.strip().upper()
        for mode in cls:
            if mode.value == normalized:
                return mode
        raise ValueError(f"Unsupported quality mode: {value}")


@dataclass(frozen=True)
class QualityProfile:
    mode: QualityMode
    canvas_long_edge: int
    analysis_long_edge: int
    etf_iterations: int
    primary_min_contour_len: int
    detail_min_contour_len: int
    hatch_spacing_primary: float
    hatch_spacing_secondary: float
    hatch_spacing_tertiary: float
    stipple_budget: int
    color_pass_scales: Tuple[float, ...]
    color_stroke_density: float
    hair_stroke_budget: int
    detail_highlight_budget: int
    typography_hatch_step: float
    bezier_subdivisions: int


QUALITY_PROFILES: dict[QualityMode, QualityProfile] = {
    QualityMode.FAST: QualityProfile(
        mode=QualityMode.FAST,
        canvas_long_edge=1080,
        analysis_long_edge=600,
        etf_iterations=2,
        primary_min_contour_len=14,
        detail_min_contour_len=9,
        hatch_spacing_primary=8.5,
        hatch_spacing_secondary=11.0,
        hatch_spacing_tertiary=13.5,
        stipple_budget=2600,
        color_pass_scales=(16.0, 8.8, 4.6),
        color_stroke_density=0.78,
        hair_stroke_budget=420,
        detail_highlight_budget=950,
        typography_hatch_step=2.0,
        bezier_subdivisions=4,
    ),
    QualityMode.NORMAL: QualityProfile(
        mode=QualityMode.NORMAL,
        canvas_long_edge=1440,
        analysis_long_edge=780,
        etf_iterations=2,
        primary_min_contour_len=12,
        detail_min_contour_len=8,
        hatch_spacing_primary=6.4,
        hatch_spacing_secondary=8.2,
        hatch_spacing_tertiary=10.0,
        stipple_budget=5800,
        color_pass_scales=(16.5, 9.2, 5.0, 2.9),
        color_stroke_density=0.92,
        hair_stroke_budget=780,
        detail_highlight_budget=1850,
        typography_hatch_step=1.5,
        bezier_subdivisions=5,
    ),
    QualityMode.DETAILED: QualityProfile(
        mode=QualityMode.DETAILED,
        canvas_long_edge=1840,
        analysis_long_edge=960,
        etf_iterations=3,
        primary_min_contour_len=10,
        detail_min_contour_len=6,
        hatch_spacing_primary=5.0,
        hatch_spacing_secondary=6.5,
        hatch_spacing_tertiary=8.0,
        stipple_budget=10500,
        color_pass_scales=(17.0, 9.8, 5.4, 3.1),
        color_stroke_density=1.08,
        hair_stroke_budget=1350,
        detail_highlight_budget=3400,
        typography_hatch_step=1.15,
        bezier_subdivisions=6,
    ),
    QualityMode.ULTRA: QualityProfile(
        mode=QualityMode.ULTRA,
        canvas_long_edge=2300,
        analysis_long_edge=1200,
        etf_iterations=4,
        primary_min_contour_len=8,
        detail_min_contour_len=5,
        hatch_spacing_primary=3.8,
        hatch_spacing_secondary=5.0,
        hatch_spacing_tertiary=6.2,
        stipple_budget=19500,
        color_pass_scales=(18.0, 10.5, 5.8, 3.2, 2.0),
        color_stroke_density=1.28,
        hair_stroke_budget=2300,
        detail_highlight_budget=6000,
        typography_hatch_step=0.9,
        bezier_subdivisions=8,
    ),
}


def get_quality_profile(mode: QualityMode) -> QualityProfile:
    return QUALITY_PROFILES[mode]


@dataclass
class AppConfig:
    title_text: str = "DISCIPLINE"
    default_quality: QualityMode = QualityMode.DETAILED
    default_speed: float = 1.0
    canvas_background: Tuple[int, int, int] = (2, 4, 6)
    title_header_ratio: float = 0.175
    margin_ratio: float = 0.04
    auto_start_on_load: bool = True
    show_construction_patina: bool = True
    construction_final_opacity: float = 0.16
    export_dpi: int = 300
    default_output_dir: str = "output"

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        if path is None:
            project_root = Path(__file__).resolve().parents[2]
            path = project_root / "config" / "default_config.json"
        if not path.exists():
            return cls()
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        bg = tuple(int(c) for c in raw.get("canvas_background", [2, 4, 6])[:3])
        return cls(
            title_text=str(raw.get("title_text", "DISCIPLINE")).upper(),
            default_quality=QualityMode.from_string(raw.get("default_quality", "DETAILED")),
            default_speed=float(raw.get("default_speed", 1.0)),
            canvas_background=(bg[0], bg[1], bg[2]),
            title_header_ratio=float(raw.get("title_header_ratio", 0.175)),
            margin_ratio=float(raw.get("margin_ratio", 0.04)),
            auto_start_on_load=bool(raw.get("auto_start_on_load", True)),
            show_construction_patina=bool(raw.get("show_construction_patina", True)),
            construction_final_opacity=float(raw.get("construction_final_opacity", 0.16)),
            export_dpi=int(raw.get("export_dpi", 300)),
            default_output_dir=str(raw.get("default_output_dir", "output")),
        )
