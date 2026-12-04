from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, LayerId, Stage, StrokeOp
from .geometry import analysis_to_canvas, smooth_polyline, tapered_width_profile, trace_etf_streamline


def _generate_hatch_pass(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    spacing: float,
    tone_max: float,
    angle_offset_deg: float,
    width_scale: float,
    alpha_range: Tuple[int, int],
    max_steps: int,
    rng: np.random.Generator,
    allow_face: bool,
    layer: LayerId = LayerId.INK_LINEART,
    stage: Stage = Stage.INTRICATE_LINE_ART,
    etch_light_mode: bool = False,
) -> List[DrawOp]:
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette

    tone = analysis.medium_tone
    if etch_light_mode:
        # Subtle bright copperplate burin cuts along mid-lit planes (visible during Stage 3 before color layering)
        valid = (tone >= 0.30) & (tone <= 0.85) & (analysis.regions.foreground > 0.25)
    else:
        valid = tone < tone_max
        if not allow_face:
            # Keep illuminated facial skin clean and sculptural; allow fine hatching only in real facial shadows
            valid = valid & ((analysis.regions.face < 0.35) | (tone < 0.32))
        else:
            valid = valid & ((analysis.regions.face < 0.35) | (tone < 0.44))

    if not np.any(valid):
        return []

    occ_scale = 1.0 / max(spacing, 1.5)
    occ_h = max(2, int(np.ceil(ah * occ_scale)) + 1)
    occ_w = max(2, int(np.ceil(aw * occ_scale)) + 1)
    occ = np.zeros((occ_h, occ_w), dtype=np.uint8)

    # Jittered regular grid seeds ordered top-to-bottom for organic visual progression
    step_px = max(2.2, spacing)
    ys_grid = np.arange(step_px * 0.5, ah - step_px * 0.5, step_px)
    xs_grid = np.arange(step_px * 0.5, aw - step_px * 0.5, step_px)
    seeds = []
    for gy in ys_grid:
        row_seeds = []
        for gx in xs_grid:
            jx = float(np.clip(gx + rng.uniform(-0.38, 0.38) * step_px, 1.0, aw - 2.0))
            jy = float(np.clip(gy + rng.uniform(-0.38, 0.38) * step_px, 1.0, ah - 2.0))
            if valid[int(jy), int(jx)]:
                row_seeds.append((jx, jy))
        if row_seeds:
            # Mild horizontal jitter keeps hatching organic rather than scanline-mechanical
            rng.shuffle(row_seeds)
            seeds.extend(row_seeds)

    angle_rad = float(np.deg2rad(angle_offset_deg))
    ops: List[DrawOp] = []

    for sx, sy in seeds:
        ox0 = min(max(int(sx * occ_scale), 0), occ_w - 1)
        oy0 = min(max(int(sy * occ_scale), 0), occ_h - 1)
        if occ[oy0, ox0]:
            continue

        iy0, ix0 = int(sy), int(sx)
        is_cloud = analysis.regions.clouds[iy0, ix0] > 0.55
        is_face = analysis.regions.face[iy0, ix0] > 0.35

        # Region-specific stroke length & angle organic irregularity
        local_angle = angle_rad + (float(rng.normal(0.0, 0.14)) if is_cloud else float(rng.normal(0.0, 0.035)))
        local_steps = max(5, int(max_steps * (0.55 if is_cloud else (0.50 if is_face else 1.0))))

        pts = trace_etf_streamline(
            sx,
            sy,
            analysis.tangent_x,
            analysis.tangent_y,
            valid,
            angle_offset_rad=local_angle,
            step_size=2.0,
            max_steps_each_dir=local_steps,
            occupancy=occ,
            occ_scale=occ_scale,
            edge_stop=analysis.fdog_primary,
            edge_threshold=0.58 if not is_cloud else 0.72,
        )
        if pts is None or len(pts) < 4:
            continue

        pts = smooth_polyline(pts, passes=1)
        ox = np.clip((pts[:, 0] * occ_scale).astype(np.int32), 0, occ_w - 1)
        oy = np.clip((pts[:, 1] * occ_scale).astype(np.int32), 0, occ_h - 1)
        occ[oy, ox] = 1

        px = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
        py = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
        mean_tone = float(tone[py, px].mean())
        darkness = float(np.clip(1.0 - mean_tone / max(tone_max, 0.1), 0.0, 1.0))

        c_pts = analysis_to_canvas(pts, aw, ah, layout)
        if etch_light_mode:
            w_stroke = max(0.60, width_scale * scale * (0.75 + 0.45 * mean_tone))
            col = palette.sample_rgba(min(0.76, mean_tone * 0.82 + 0.12), alpha=int(alpha_range[0] + (alpha_range[1] - alpha_range[0]) * mean_tone))
        else:
            face_thin = 0.65 if is_face else 1.0
            w_stroke = max(0.55, width_scale * scale * face_thin * (0.70 + 0.60 * darkness))
            alpha = int(alpha_range[0] + (alpha_range[1] - alpha_range[0]) * darkness)
            col = (*palette.ink_black, int(np.clip(alpha, 0, 255)))

        widths = tapered_width_profile(len(c_pts), w_stroke, taper_fraction=0.25, min_ratio=0.16)
        ops.append(
            StrokeOp(
                stage=stage,
                layer=layer,
                points=c_pts,
                color=col,
                width=w_stroke,
                widths=widths,
                smooth=True,
            )
        )

    return ops


def generate_hatching_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 3B — Multi-angle curved engraving hatching and copperplate cross-hatching."""
    ops: List[DrawOp] = []

    # 1. Subtle luminous copperplate burin cuts along lit/midtone forms (gives sculptural relief during Stage 3)
    ops.extend(
        _generate_hatch_pass(
            analysis=analysis,
            layout=layout,
            spacing=profile.hatch_spacing_primary * 1.45,
            tone_max=0.85,
            angle_offset_deg=0.0,
            width_scale=0.68,
            alpha_range=(45, 115),
            max_steps=18,
            rng=rng,
            allow_face=False,
            layer=LayerId.GUIDES,
            stage=Stage.INTRICATE_LINE_ART,
            etch_light_mode=True,
        )
    )

    # 2. Primary contour-aligned black engraving hatching (follows local 3D surface curvature)
    ops.extend(
        _generate_hatch_pass(
            analysis=analysis,
            layout=layout,
            spacing=profile.hatch_spacing_primary,
            tone_max=0.68,
            angle_offset_deg=0.0,
            width_scale=0.80,
            alpha_range=(125, 232),
            max_steps=20,
            rng=rng,
            allow_face=True,
        )
    )

    # 3. Secondary cross-hatching (+58 deg to local contour flow) in mid-dark and shadow planes
    ops.extend(
        _generate_hatch_pass(
            analysis=analysis,
            layout=layout,
            spacing=profile.hatch_spacing_secondary,
            tone_max=0.46,
            angle_offset_deg=58.0,
            width_scale=0.76,
            alpha_range=(135, 238),
            max_steps=16,
            rng=rng,
            allow_face=False,
        )
    )

    # 4. Tertiary deep engraving cross-hatching (-52 deg) in deep shadow valleys
    ops.extend(
        _generate_hatch_pass(
            analysis=analysis,
            layout=layout,
            spacing=profile.hatch_spacing_tertiary,
            tone_max=0.29,
            angle_offset_deg=-52.0,
            width_scale=0.82,
            alpha_range=(165, 248),
            max_steps=13,
            rng=rng,
            allow_face=False,
        )
    )

    return ops
