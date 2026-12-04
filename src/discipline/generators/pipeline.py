from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..analysis import ImageAnalyzer, compute_canvas_layout
from ..config import AppConfig, QualityMode, get_quality_profile
from ..models import AnalysisResult, DrawingProgram, DrawOp, Stage
from .color_layers import generate_color_layer_ops
from .construction import generate_construction_ops
from .detailing import generate_detailing_ops, generate_final_artwork_ops
from .hatching import generate_hatching_ops
from .line_art import generate_intricate_line_art_ops
from .outlines import generate_primary_outline_ops
from .shadows import generate_shadow_ops
from .stippling import generate_stippling_ops
from .typography import generate_typography_ops

ProgressCallback = Callable[[float, str], None]


class GenerativePipeline:
    """Converts a source image into an ordered 8-stage program of genuine drawing operations."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.analyzer = ImageAnalyzer(config)

    def build_program(
        self,
        source_path: Path | str,
        quality: QualityMode,
        style_path: Optional[Path | str] = None,
        title_text: Optional[str] = None,
        seed: int = 42,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Tuple[DrawingProgram, AnalysisResult]:
        t0 = time.perf_counter()
        profile = get_quality_profile(quality)
        rng = np.random.default_rng(seed)

        def report(pct: float, msg: str) -> None:
            if on_progress is not None:
                on_progress(pct, msg)

        report(0.05, "Loading and upscaling source image...")
        source_rgb = self.analyzer.load_rgb(source_path)
        layout = compute_canvas_layout(source_rgb.shape[1], source_rgb.shape[0], profile, self.config)

        report(0.16, "Computing multi-scale tone, ETF orientation field, FDoG ridges, and region masks...")
        analysis = self.analyzer.analyze(source_rgb, profile, style_path=style_path)

        ops: List[DrawOp] = []
        stage_ranges: Dict[Stage, Tuple[int, int]] = {}

        def append_stage(stage: Stage, stage_ops: List[DrawOp]) -> None:
            start = len(ops)
            ops.extend(stage_ops)
            stage_ranges[stage] = (start, len(ops))

        report(0.32, "Planning Stage 1: Composition and construction guides...")
        append_stage(Stage.COMPOSITION, generate_construction_ops(analysis, layout, profile))

        report(0.42, "Planning Stage 2: Primary ink outlines...")
        append_stage(Stage.PRIMARY_OUTLINES, generate_primary_outline_ops(analysis, layout, profile))

        report(0.55, "Planning Stage 3: Intricate line art, cross-hatching, and stippling...")
        s3_ops: List[DrawOp] = []
        s3_ops.extend(generate_intricate_line_art_ops(analysis, layout, profile, rng))
        s3_ops.extend(generate_hatching_ops(analysis, layout, profile, rng))
        s3_ops.extend(generate_stippling_ops(analysis, layout, profile, rng))
        append_stage(Stage.INTRICATE_LINE_ART, s3_ops)

        report(0.67, "Planning Stage 4: Black shadow construction...")
        append_stage(Stage.BLACK_SHADOWS, generate_shadow_ops(analysis, layout, profile, rng))

        report(0.79, "Planning Stage 5: Monochromatic cyan and teal color layering...")
        append_stage(Stage.COLOR_LAYERING, generate_color_layer_ops(analysis, layout, profile, rng))

        report(0.88, "Planning Stage 6: Final detailing and highlights...")
        append_stage(Stage.FINAL_DETAILING, generate_detailing_ops(analysis, layout, profile, self.config, rng))

        report(0.94, "Planning Stage 7: DISCIPLINE typography...")
        resolved_title = (title_text if title_text is not None else self.config.title_text).strip().upper()
        append_stage(
            Stage.TYPOGRAPHY,
            generate_typography_ops(resolved_title, layout, analysis.style_palette, profile),
        )

        report(0.98, "Planning Stage 8: Final artwork balancing...")
        append_stage(Stage.FINAL_ARTWORK, generate_final_artwork_ops(analysis, layout, profile, rng))

        elapsed = time.perf_counter() - t0
        report(1.0, f"Ready — {len(ops):,} drawing operations planned in {elapsed:.2f}s")

        program = DrawingProgram(
            layout=layout,
            quality=quality,
            palette=analysis.style_palette,
            title_text=resolved_title,
            ops=ops,
            stage_ranges=stage_ranges,
            source_path=str(source_path),
            style_path=str(style_path) if style_path is not None else None,
            analysis_seconds=elapsed,
        )
        return program, analysis
