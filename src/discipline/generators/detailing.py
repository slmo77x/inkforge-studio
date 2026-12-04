from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import AppConfig, QualityProfile
from ..models import (
    AnalysisResult,
    CanvasLayout,
    DrawOp,
    LayerId,
    LayerOpacityOp,
    Stage,
    StippleOp,
    StrokeOp,
)
from .geometry import (
    analysis_to_canvas,
    smooth_polyline,
    tapered_width_profile,
    trace_etf_streamline,
    trace_skeleton_paths,
)


def generate_detailing_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    config: AppConfig,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 6 — Specular luminous cyan highlights, hair rims, armor filigree gleam, facial accents, and ink refinement."""
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette
    ops: List[DrawOp] = []

    # Dial Stage 1 drafting guides down to subtle archival patina now that luminous color layers are established
    target_guide_opacity = config.construction_final_opacity if config.show_construction_patina else 0.0
    ops.append(
        LayerOpacityOp(
            stage=Stage.FINAL_DETAILING,
            layer=LayerId.GUIDES,
            opacity=float(np.clip(target_guide_opacity, 0.0, 0.35)),
        )
    )

    # 1. Luminous specular ridge lines (chestplate relief, sword edge, pauldron bevel, curl rims, brow/nose gleam)
    ridge_thresh = np.full((ah, aw), 0.36, dtype=np.float32)
    ridge_thresh -= 0.14 * analysis.regions.armor
    ridge_thresh -= 0.12 * analysis.regions.face
    ridge_thresh -= 0.10 * analysis.regions.hair
    ridge_thresh -= 0.08 * analysis.regions.celestial
    ridge_thresh += 0.16 * analysis.regions.clouds

    ridge_mask = (analysis.highlight_ridges > ridge_thresh) & (analysis.detail_tone > 0.36)
    ridge_paths = trace_skeleton_paths(
        ridge_mask,
        min_length=max(4, profile.detail_min_contour_len - 1),
        max_turn_cos=0.32,
        max_path_len=100,
    )

    scored_ridges: List[Tuple[float, StrokeOp]] = []
    for path in ridge_paths:
        xs = np.clip(path[:, 0].astype(np.int32), 0, aw - 1)
        ys = np.clip(path[:, 1].astype(np.int32), 0, ah - 1)
        mean_r = float(analysis.highlight_ridges[ys, xs].mean())
        mean_t = float(analysis.detail_tone[ys, xs].mean())
        face_w = float(analysis.regions.face[ys, xs].mean())
        armor_w = float(analysis.regions.armor[ys, xs].mean())

        tone_col = float(np.clip(0.74 + 0.26 * max(mean_t, mean_r), 0.74, 1.0))
        alpha = int(np.clip(135 + mean_r * 115, 130, 248))
        col = palette.sample_rgba(tone_col, alpha=alpha)

        c_pts = analysis_to_canvas(path, aw, ah, layout)
        base_w = max(0.70, (0.78 if face_w > 0.3 else (1.15 if armor_w > 0.25 else 0.95)) * scale)
        widths = tapered_width_profile(len(c_pts), base_w, weights=analysis.highlight_ridges[ys, xs], taper_fraction=0.28, min_ratio=0.14)

        glow_c = palette.sample_rgba(0.84, alpha=65) if (mean_t > 0.65 and armor_w + float(analysis.regions.celestial[ys, xs].mean()) > 0.25) else None
        op = StrokeOp(
            stage=Stage.FINAL_DETAILING,
            layer=LayerId.HIGHLIGHTS,
            points=c_pts,
            color=col,
            width=base_w,
            widths=widths,
            smooth=True,
            glow_color=glow_c,
            glow_width=base_w * 2.8 if glow_c is not None else 0.0,
        )
        scored_ridges.append((mean_r + mean_t * 0.5, op))

    scored_ridges.sort(key=lambda item: item[0], reverse=True)
    ops.extend(op for _, op in scored_ridges[: profile.detail_highlight_budget])

    # 2. Luminous hair rim strands & celestial light filaments following ETF
    for region_mask, tone_min, budget_frac, max_steps, glow_enabled in (
        (analysis.regions.hair, 0.34, 0.26, 14, False),
        (analysis.regions.celestial, 0.48, 0.18, 24, True),
    ):
        valid = (region_mask > 0.26) & (analysis.detail_tone > tone_min)
        ys_r, xs_r = np.nonzero(valid & (analysis.coherence > 0.16))
        if len(xs_r) == 0:
            continue
        n_s = min(int(profile.detail_highlight_budget * budget_frac), len(xs_r))
        w_prob = analysis.detail_tone[ys_r, xs_r] * region_mask[ys_r, xs_r]
        w_prob = w_prob / max(float(w_prob.sum()), 1e-6)
        chosen = rng.choice(len(xs_r), size=n_s, replace=False, p=w_prob)

        for idx in chosen:
            pts = trace_etf_streamline(
                float(xs_r[idx]),
                float(ys_r[idx]),
                analysis.tangent_x,
                analysis.tangent_y,
                valid,
                angle_offset_rad=0.0,
                step_size=1.8,
                max_steps_each_dir=max_steps,
            )
            if pts is None or len(pts) < 4:
                continue
            pts = smooth_polyline(pts, passes=2)
            px = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
            py = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
            mt = float(analysis.detail_tone[py, px].mean())
            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            w_s = max(0.65, (0.85 if not glow_enabled else 1.25) * scale)
            widths = tapered_width_profile(len(c_pts), w_s, taper_fraction=0.32, min_ratio=0.10)
            ops.append(
                StrokeOp(
                    stage=Stage.FINAL_DETAILING,
                    layer=LayerId.HIGHLIGHTS,
                    points=c_pts,
                    color=palette.sample_rgba(min(0.98, 0.72 + mt * 0.28), alpha=int(np.clip(110 + mt * 125, 110, 235))),
                    width=w_s,
                    widths=widths,
                    smooth=True,
                    glow_color=palette.sample_rgba(0.82, alpha=45) if glow_enabled else None,
                    glow_width=w_s * 3.0 if glow_enabled else 0.0,
                )
            )

    # 3. Specular micro-stipple accents on ornate armor brocade and celestial mist (excluding smooth facial skin)
    non_face = np.clip(1.0 - analysis.regions.face * 1.4, 0.0, 1.0)
    spark_density = non_face * (
        np.clip((analysis.detail_tone - 0.58) * 2.2, 0.0, 1.0) * (0.78 * analysis.regions.armor + 0.50 * analysis.regions.celestial)
        + np.clip((analysis.highlight_ridges - 0.54) * 2.0, 0.0, 1.0) * 0.45 * analysis.regions.armor
    )
    flat = np.maximum(spark_density.ravel(), 0.0).astype(np.float64)
    total = float(flat.sum())
    if total > 1e-6:
        n_sparks = min(int(profile.stipple_budget * 0.20), int(np.count_nonzero(flat > 1e-4)))
        if n_sparks > 0:
            idxs = rng.choice(len(flat), size=n_sparks, replace=False, p=flat / total)
            sy_s = (idxs // aw).astype(np.float32) + rng.uniform(-0.3, 0.3, size=n_sparks).astype(np.float32)
            sx_s = (idxs % aw).astype(np.float32) + rng.uniform(-0.3, 0.3, size=n_sparks).astype(np.float32)
            cx = layout.art_x + sx_s * (layout.art_w / max(float(aw - 1), 1.0))
            cy = layout.art_y + sy_s * (layout.art_h / max(float(ah - 1), 1.0))
            radii = rng.uniform(max(0.65, 0.65 * scale), max(1.65, 1.65 * scale), size=n_sparks).astype(np.float32)
            pts_sp = np.column_stack((cx, cy, radii)).astype(np.float32)
            for start in range(0, len(pts_sp), 20):
                ops.append(
                    StippleOp(
                        stage=Stage.FINAL_DETAILING,
                        layer=LayerId.HIGHLIGHTS,
                        points=pts_sp[start : start + 20],
                        color=palette.sample_rgba(0.95, alpha=215),
                    )
                )

    # 4. Top-layer black ink edge refinement on peak focal contours (eyes, brows, nose, lips, armor medallion crevices)
    focal_mask = ((analysis.regions.face > 0.30) | (analysis.regions.armor > 0.35)) & (analysis.fdog_detail > 0.46)
    focal_paths = trace_skeleton_paths(focal_mask, min_length=max(4, profile.detail_min_contour_len - 1), max_turn_cos=0.35, max_path_len=80)
    for path in focal_paths:
        c_pts = analysis_to_canvas(path, aw, ah, layout)
        xs = np.clip(path[:, 0].astype(np.int32), 0, aw - 1)
        ys = np.clip(path[:, 1].astype(np.int32), 0, ah - 1)
        face_w = float(analysis.regions.face[ys, xs].mean())
        w_ref = max(0.75, (0.90 if face_w > 0.35 else 1.15) * scale)
        widths = tapered_width_profile(len(c_pts), w_ref, weights=analysis.fdog_detail[ys, xs], taper_fraction=0.22, min_ratio=0.18)
        ops.append(
            StrokeOp(
                stage=Stage.FINAL_DETAILING,
                layer=LayerId.HIGHLIGHTS,
                points=c_pts,
                color=(*palette.ink_black, 242),
                width=w_ref,
                widths=widths,
                smooth=True,
            )
        )

    return ops


def generate_final_artwork_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 8 — Final balancing strokes, luminous peak catchlights, subtle vignette integration, and edge polish."""
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette
    ops: List[DrawOp] = []

    # 1. Peak ice-white-cyan catchlights on brightest focal highlights (armor centerpiece, eyes, sword gleam, celestial core)
    peak_mask = (analysis.detail_tone > 0.84) & (analysis.highlight_ridges > 0.32)
    peak_paths = trace_skeleton_paths(peak_mask, min_length=3, max_turn_cos=0.35, max_path_len=55)
    for path in peak_paths[: max(120, profile.detail_highlight_budget // 8)]:
        c_pts = analysis_to_canvas(path, aw, ah, layout)
        w_p = max(0.85, 1.15 * scale)
        widths = tapered_width_profile(len(c_pts), w_p, taper_fraction=0.35, min_ratio=0.12)
        ops.append(
            StrokeOp(
                stage=Stage.FINAL_ARTWORK,
                layer=LayerId.HIGHLIGHTS,
                points=c_pts,
                color=palette.sample_rgba(0.99, alpha=235),
                width=w_p,
                widths=widths,
                smooth=True,
                glow_color=palette.sample_rgba(0.88, alpha=70),
                glow_width=w_p * 3.2,
            )
        )

    # 2. Organic dark ink edge-framing vignette strokes integrating dark outer perimeter seamlessly into black canvas
    ax, ay, art_w, art_h = layout.art_rect
    bg_col = (*palette.background, 185)
    # Soft corner vignette arcs along bottom and lateral dark edges (avoiding top sword/celestial light peaks)
    n_vignette = 48
    for i in range(n_vignette):
        t = i / max(n_vignette - 1, 1)
        # Left and right lower edges
        for side in (0, 1):
            x_edge = ax + (2.0 if side == 0 else art_w - 2.0)
            y_pos = ay + art_h * (0.28 + 0.72 * t)
            inward = (1.0 if side == 0 else -1.0) * rng.uniform(10.0, 28.0) * scale
            pts = np.array(
                [
                    [x_edge, y_pos - 18.0 * scale],
                    [x_edge + inward * 0.45, y_pos],
                    [x_edge, y_pos + 18.0 * scale],
                ],
                dtype=np.float32,
            )
            ops.append(
                StrokeOp(
                    stage=Stage.FINAL_ARTWORK,
                    layer=LayerId.HIGHLIGHTS,
                    points=pts,
                    color=bg_col,
                    width=max(2.2, 3.2 * scale),
                    smooth=True,
                )
            )
    # Subtle top-of-artwork transition feather so illustration rises dramatically beneath DISCIPLINE negative space
    n_top = 36
    for i in range(n_top):
        u = i / max(n_top - 1, 1)
        col_a = int(np.clip(u * (aw - 1), 0, aw - 1))
        # Preserve raised sword hilt and upper-right celestial burst; blend dark cloud top smoothly into black header
        top_tone = float(analysis.coarse_tone[min(ah - 1, 8), col_a])
        if top_tone < 0.30:
            x0 = ax + u * art_w
            pts = np.array(
                [
                    [x0 - 16.0 * scale, float(ay)],
                    [x0, float(ay) + rng.uniform(6.0, 16.0) * scale],
                    [x0 + 16.0 * scale, float(ay)],
                ],
                dtype=np.float32,
            )
            ops.append(
                StrokeOp(
                    stage=Stage.FINAL_ARTWORK,
                    layer=LayerId.HIGHLIGHTS,
                    points=pts,
                    color=(*palette.background, 210),
                    width=max(2.4, 3.6 * scale),
                    smooth=True,
                )
            )

    # 3. Crisp hairline ink frame accent along outer canvas margin (subtle museum plate border)
    inset = max(12.0, layout.art_x * 0.42)
    border_pts = np.array(
        [
            [inset, inset],
            [layout.width - inset, inset],
            [layout.width - inset, layout.height - inset],
            [inset, layout.height - inset],
            [inset, inset],
        ],
        dtype=np.float32,
    )
    ops.append(
        StrokeOp(
            stage=Stage.FINAL_ARTWORK,
            layer=LayerId.HIGHLIGHTS,
            points=border_pts,
            color=(*palette.guide_subtle, 85),
            width=max(0.9, 0.9 * scale),
            smooth=False,
        )
    )

    return ops
