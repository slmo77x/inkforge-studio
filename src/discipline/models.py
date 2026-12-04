from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .config import QualityMode
from .palette import RGBA, InkPalette


class Stage(IntEnum):
    COMPOSITION = 1
    PRIMARY_OUTLINES = 2
    INTRICATE_LINE_ART = 3
    BLACK_SHADOWS = 4
    COLOR_LAYERING = 5
    FINAL_DETAILING = 6
    TYPOGRAPHY = 7
    FINAL_ARTWORK = 8

    @property
    def label(self) -> str:
        return STAGE_LABELS[self]


STAGE_LABELS: Dict[Stage, str] = {
    Stage.COMPOSITION: "STAGE 1 — COMPOSITION AND CONSTRUCTION",
    Stage.PRIMARY_OUTLINES: "STAGE 2 — PRIMARY INK OUTLINES",
    Stage.INTRICATE_LINE_ART: "STAGE 3 — INTRICATE LINE ART",
    Stage.BLACK_SHADOWS: "STAGE 4 — BLACK SHADOW CONSTRUCTION",
    Stage.COLOR_LAYERING: "STAGE 5 — COLOR LAYERING",
    Stage.FINAL_DETAILING: "STAGE 6 — FINAL DETAILING",
    Stage.TYPOGRAPHY: "STAGE 7 — DISCIPLINE LETTERING",
    Stage.FINAL_ARTWORK: "STAGE 8 — FINAL ARTWORK",
}


class LayerId(IntEnum):
    GUIDES = 0
    COLOR_DEEP = 1
    COLOR_MID = 2
    COLOR_LIGHT = 3
    SHADOWS = 4
    INK_LINEART = 5
    INK_OUTLINES = 6
    HIGHLIGHTS = 7
    TYPOGRAPHY = 8


@dataclass(frozen=True)
class CanvasLayout:
    width: int
    height: int
    art_x: int
    art_y: int
    art_w: int
    art_h: int
    title_top: int
    title_bottom: int

    @property
    def art_rect(self) -> Tuple[int, int, int, int]:
        return (self.art_x, self.art_y, self.art_w, self.art_h)


@dataclass
class StrokeOp:
    stage: Stage
    layer: LayerId
    points: np.ndarray  # float32 shape (N, 2)
    color: RGBA
    width: float
    widths: Optional[np.ndarray] = None  # optional float32 shape (N,) for tapered/variable ink stroke
    smooth: bool = True
    glow_color: Optional[RGBA] = None
    glow_width: float = 0.0
    under_rim_color: Optional[RGBA] = None
    under_rim_width: float = 0.0


@dataclass
class FilledPathOp:
    stage: Stage
    layer: LayerId
    points: np.ndarray  # float32 shape (N, 2) closed polygon contour
    color: RGBA
    outline_color: Optional[RGBA] = None
    outline_width: float = 0.0
    holes: Tuple[np.ndarray, ...] = ()


@dataclass
class StippleOp:
    stage: Stage
    layer: LayerId
    points: np.ndarray  # float32 shape (M, 3): x, y, radius
    color: RGBA


@dataclass
class GuideOp:
    stage: Stage
    layer: LayerId
    kind: str  # "line", "ellipse", "crosshair", "rect"
    coords: Tuple[float, ...]
    color: RGBA
    width: float = 1.0
    dashed: bool = False


@dataclass
class LayerOpacityOp:
    stage: Stage
    layer: LayerId
    opacity: float


DrawOp = Union[StrokeOp, FilledPathOp, StippleOp, GuideOp, LayerOpacityOp]


@dataclass
class RegionMasks:
    foreground: np.ndarray
    face: np.ndarray
    hair: np.ndarray
    armor: np.ndarray
    fabric: np.ndarray
    clouds: np.ndarray
    celestial: np.ndarray
    deep_shadow: np.ndarray
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h in analysis space


@dataclass
class AnalysisResult:
    source_rgb: np.ndarray  # uint8 (H, W, 3) resized to analysis space
    luminance: np.ndarray  # float32 [0, 1] raw perceptual luminance
    tone_map: np.ndarray  # float32 [0, 1] chiaroscuro-adjusted tonal luminance
    coarse_tone: np.ndarray  # float32 [0, 1] coarse edge-preserving tone
    medium_tone: np.ndarray  # float32 [0, 1] medium edge-preserving tone
    detail_tone: np.ndarray  # float32 [0, 1] locally contrasted fine tone
    grad_mag: np.ndarray  # float32 [0, 1] normalized gradient magnitude
    tangent_x: np.ndarray  # float32 unit ETF tangent x
    tangent_y: np.ndarray  # float32 unit ETF tangent y
    coherence: np.ndarray  # float32 [0, 1] structure tensor anisotropy
    fdog_primary: np.ndarray  # float32 [0, 1] coherent strong ink ridge map
    fdog_detail: np.ndarray  # float32 [0, 1] coherent fine detail ink ridge map
    highlight_ridges: np.ndarray  # float32 [0, 1] bright specular ridge map
    saliency: np.ndarray  # float32 [0, 1] combined perceptual importance map
    regions: RegionMasks
    style_palette: InkPalette


@dataclass
class DrawingProgram:
    layout: CanvasLayout
    quality: QualityMode
    palette: InkPalette
    title_text: str
    ops: List[DrawOp] = field(default_factory=list)
    stage_ranges: Dict[Stage, Tuple[int, int]] = field(default_factory=dict)
    source_path: Optional[str] = None
    style_path: Optional[str] = None
    analysis_seconds: float = 0.0

    @property
    def total_ops(self) -> int:
        return len(self.ops)

    def stage_for_index(self, index: int) -> Stage:
        if not self.ops:
            return Stage.COMPOSITION
        clamped = min(max(index, 0), len(self.ops) - 1)
        return self.ops[clamped].stage
