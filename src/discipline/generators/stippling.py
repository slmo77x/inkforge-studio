from __future__ import annotations

from typing import List

import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, LayerId, Stage, StippleOp


def _sample_stipple_batches(
    density_map: np.ndarray,
    budget: int,
    layout: CanvasLayout,
    color: tuple[int, int, int, int],
    radius_range: tuple[float, float],
    layer: LayerId,
    stage: Stage,
    rng: np.random.Generator,
    batch_size: int = 18,
) -> List[DrawOp]:
    ah, aw = density_map.shape
    flat = np.maximum(density_map.ravel(), 0.0).astype(np.float64)
    total = float(flat.sum())
    if total <= 1e-6 or budget <= 0:
        return []

    prob = flat / total
    n_pts = min(budget, int(np.count_nonzero(flat > 1e-4)))
    if n_pts <= 0:
        return []

    indices = rng.choice(len(flat), size=n_pts, replace=False, p=prob)
    ys = (indices // aw).astype(np.float32) + rng.uniform(-0.45, 0.45, size=n_pts).astype(np.float32)
    xs = (indices % aw).astype(np.float32) + rng.uniform(-0.45, 0.45, size=n_pts).astype(np.float32)

    # Sort spatially in gentle diagonal sweeps so stippling visibly gathers across the artwork
    order = np.argsort(ys * 1.15 + xs * 0.35 + rng.uniform(-18.0, 18.0, size=n_pts))
    xs = xs[order]
    ys = ys[order]

    sx = layout.art_w / max(float(aw - 1), 1.0)
    sy = layout.art_h / max(float(ah - 1), 1.0)
    cx = layout.art_x + xs * sx
    cy = layout.art_y + ys * sy

    dens_vals = density_map[
        np.clip(ys.astype(np.int32), 0, ah - 1),
        np.clip(xs.astype(np.int32), 0, aw - 1),
    ]
    r0, r1 = radius_range
    radii = (r0 + (r1 - r0) * np.clip(dens_vals, 0.0, 1.0) * rng.uniform(0.75, 1.15, size=n_pts)).astype(np.float32)

    pts_all = np.column_stack((cx, cy, radii)).astype(np.float32)
    ops: List[DrawOp] = []
    for start in range(0, len(pts_all), batch_size):
        chunk = pts_all[start : start + batch_size]
        ops.append(StippleOp(stage=stage, layer=layer, points=chunk, color=color))
    return ops


def generate_stippling_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 3C — Importance-sampled ink stippling for tonal transitions, metallic texture, and atmospheric clouds."""
    scale = layout.art_w / max(float(analysis.luminance.shape[1]), 1.0)
    palette = analysis.style_palette
    tone = analysis.medium_tone

    ops: List[DrawOp] = []

    # 1. Fine black ink stippling in midtone shading transitions (face shadows, armor patina, cloud texture)
    midtone_band = np.exp(-(((tone - 0.36) / 0.22) ** 2)).astype(np.float32)
    dark_stipple_density = midtone_band * (
        0.55 * analysis.regions.clouds
        + 0.45 * analysis.regions.armor
        + 0.35 * analysis.regions.fabric
        + 0.40 * analysis.regions.face * np.clip((0.55 - tone) * 2.2, 0.0, 1.0)
    )
    ops.extend(
        _sample_stipple_batches(
            density_map=dark_stipple_density,
            budget=int(profile.stipple_budget * 0.68),
            layout=layout,
            color=(*palette.ink_black, 215),
            radius_range=(max(0.65, 0.65 * scale), max(1.45, 1.45 * scale)),
            layer=LayerId.INK_LINEART,
            stage=Stage.INTRICATE_LINE_ART,
            rng=rng,
            batch_size=22,
        )
    )

    # 2. Luminous cyan-teal stippling in glowing cloud wisps, brocade armor texture, and celestial aura
    lit_band = np.clip((tone - 0.34) / 0.56, 0.0, 1.0).astype(np.float32)
    light_stipple_density = lit_band * (
        0.65 * analysis.regions.celestial
        + 0.55 * analysis.regions.armor
        + 0.35 * analysis.regions.clouds
    )
    ops.extend(
        _sample_stipple_batches(
            density_map=light_stipple_density,
            budget=int(profile.stipple_budget * 0.32),
            layout=layout,
            color=palette.sample_rgba(0.76, alpha=140),
            radius_range=(max(0.60, 0.60 * scale), max(1.35, 1.35 * scale)),
            layer=LayerId.GUIDES,
            stage=Stage.INTRICATE_LINE_ART,
            rng=rng,
            batch_size=22,
        )
    )

    return ops
