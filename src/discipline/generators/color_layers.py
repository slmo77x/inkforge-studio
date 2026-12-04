from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, LayerId, Stage, StrokeOp
from .geometry import analysis_to_canvas, smooth_polyline, tapered_width_profile


def _trace_color_ribbon(
    seed_x: float,
    seed_y: float,
    tone_field: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    grad_mag: np.ndarray,
    target_tone: float,
    tone_tol: float,
    step_size: float,
    max_steps: int,
    edge_stop: float,
) -> np.ndarray | None:
    """Trace a curved directional painterly brush ribbon that halts cleanly at tonal/edge boundaries."""
    h, w = tone_field.shape

    def march(sign: float) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        px, py = seed_x, seed_y
        ix0, iy0 = int(px), int(py)
        pdx = float(tx[iy0, ix0]) * sign
        pdy = float(ty[iy0, ix0]) * sign

        for s in range(max_steps):
            ix, iy = int(px), int(py)
            vx1, vy1 = float(tx[iy, ix]), float(ty[iy, ix])
            if vx1 * pdx + vy1 * pdy < 0.0:
                vx1, vy1 = -vx1, -vy1
            mx = px + 0.5 * step_size * vx1
            my = py + 0.5 * step_size * vy1
            if not (1.0 <= mx < w - 1.0 and 1.0 <= my < h - 1.0):
                break
            imx, imy = int(mx), int(my)
            vx2, vy2 = float(tx[imy, imx]), float(ty[imy, imx])
            if vx2 * vx1 + vy2 * vy1 < 0.0:
                vx2, vy2 = -vx2, -vy2

            nx = px + step_size * vx2
            ny = py + step_size * vy2
            if not (1.0 <= nx < w - 1.0 and 1.0 <= ny < h - 1.0):
                break
            inx, iny = int(nx), int(ny)
            if abs(float(tone_field[iny, inx]) - target_tone) > tone_tol:
                break
            if s > 0 and float(grad_mag[iny, inx]) > edge_stop:
                break
            pts.append((nx, ny))
            px, py = nx, ny
            pdx, pdy = vx2, vy2
        return pts

    fwd = march(1.0)
    bwd = march(-1.0)
    bwd.reverse()
    full = bwd + [(seed_x, seed_y)] + fwd
    if len(full) < 2:
        return None
    return np.array(full, dtype=np.float32)


def generate_color_layer_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 5 — Multi-scale monochromatic cyan, teal, turquoise, and deep-blue curved brush stroke layering.

    Builds rich luminous tonal layers from dark abyssal blue-teal up through vibrant turquoise
    to radiant cyan highlights using edge-respecting curved brush ribbons — never flat color fills.
    """
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette

    # Soft vignette multiplier near outer borders so dark outer regions dissolve naturally into black canvas
    yy, xx = np.mgrid[0:ah, 0:aw].astype(np.float32)
    nx = (xx / max(float(aw - 1), 1.0)) * 2.0 - 1.0
    ny = (yy / max(float(ah - 1), 1.0)) * 2.0 - 1.0
    radial = np.sqrt((nx * 0.92) ** 2 + (ny * 0.92) ** 2)
    # Keep upper-right celestial beam & upper-left sword bright; soften dark outer corners smoothly
    border_att = np.clip(1.0 - np.maximum(radial - 0.88, 0.0) * 1.45, 0.35, 1.0)
    border_att = np.maximum(border_att, np.clip((analysis.tone_map - 0.42) * 2.5, 0.0, 1.0))

    # Build a crisp perceptually balanced tonal field for color stroke sampling:
    # fine detail preserved on face & armor, smoother painterly modeling on cape & clouds
    detail_weight = np.clip(
        0.35 + 0.55 * analysis.regions.face + 0.50 * analysis.regions.armor + 0.35 * analysis.regions.hair,
        0.0,
        0.95,
    )
    color_tone = np.clip(
        ((1.0 - detail_weight) * analysis.medium_tone + detail_weight * analysis.detail_tone) * border_att,
        0.0,
        1.0,
    ).astype(np.float32)

    # Boost luminous presence gently on foreground armor, face, cape folds, and celestial light
    luminous_boost = (
        0.06 * analysis.regions.face
        + 0.08 * analysis.regions.armor
        + 0.10 * analysis.regions.celestial
        + 0.07 * analysis.regions.fabric
        + 0.05 * analysis.regions.hair
    )
    color_tone = np.clip(color_tone + luminous_boost * np.clip((color_tone - 0.10) * 1.9, 0.0, 1.0), 0.0, 1.0)

    ops: List[DrawOp] = []
    pass_scales = profile.color_pass_scales
    density = profile.color_stroke_density

    # Multi-scale coarse-to-fine, dark-to-light painterly ink washes
    pass_configs = []
    n_passes = len(pass_scales)
    for idx, brush_r in enumerate(pass_scales):
        frac = idx / max(n_passes - 1, 1)
        if frac < 0.34:
            layer = LayerId.COLOR_DEEP
            t_min, t_max = 0.08, 0.72
            alpha_base = 152
            tone_tol = 0.16
            edge_stop = 0.48
            max_steps = 11
        elif frac < 0.72:
            layer = LayerId.COLOR_MID
            t_min, t_max = 0.19, 0.96
            alpha_base = 176
            tone_tol = 0.12
            edge_stop = 0.38
            max_steps = 9
        else:
            layer = LayerId.COLOR_LIGHT
            t_min, t_max = 0.34, 1.01
            alpha_base = 196
            tone_tol = 0.095
            edge_stop = 0.30
            max_steps = 7
        pass_configs.append((brush_r, layer, t_min, t_max, alpha_base, tone_tol, edge_stop, max_steps))

    # Precompute importance map for fine-pass vectorized gating
    fine_importance = np.maximum.reduce(
        [
            analysis.regions.face * 1.45,
            analysis.regions.armor * 1.35,
            analysis.regions.hair * 1.15,
            analysis.regions.celestial * 0.95,
            analysis.regions.fabric * 0.60,
            analysis.saliency,
        ]
    )

    for pass_idx, (brush_r, layer, t_min, t_max, alpha_base, tone_tol, edge_stop, max_steps) in enumerate(pass_configs):
        grid_step = max(2.6, brush_r * (1.36 / max(density, 0.5)))
        is_fine_pass = brush_r <= 3.6
        ys_grid = np.arange(grid_step * 0.5, ah - grid_step * 0.5, grid_step, dtype=np.float32)
        xs_grid = np.arange(grid_step * 0.5, aw - grid_step * 0.5, grid_step, dtype=np.float32)
        gx_m, gy_m = np.meshgrid(xs_grid, ys_grid)
        sx_all = np.clip(gx_m.ravel() + rng.uniform(-0.42, 0.42, size=gx_m.size).astype(np.float32) * grid_step, 1.0, aw - 2.0)
        sy_all = np.clip(gy_m.ravel() + rng.uniform(-0.42, 0.42, size=gy_m.size).astype(np.float32) * grid_step, 1.0, ah - 2.0)

        ix_all = sx_all.astype(np.int32)
        iy_all = sy_all.astype(np.int32)
        t_all = color_tone[iy_all, ix_all]

        keep = (t_all >= t_min) & (t_all <= t_max)
        if is_fine_pass:
            keep &= (fine_importance[iy_all, ix_all] >= 0.28) | (t_all >= 0.66)
        if pass_idx > 0:
            keep &= ~((analysis.regions.clouds[iy_all, ix_all] > 0.65) & (t_all < 0.16))

        valid_idxs = np.nonzero(keep)[0]
        pass_strokes: List[Tuple[float, StrokeOp]] = []

        for k in valid_idxs:
            sx = float(sx_all[k])
            sy = float(sy_all[k])
            ix = int(ix_all[k])
            iy = int(iy_all[k])
            t_val = float(t_all[k])

            face_w = float(analysis.regions.face[iy, ix])
            armor_w = float(analysis.regions.armor[iy, ix])
            hair_w = float(analysis.regions.hair[iy, ix])
            fg_w = float(analysis.regions.foreground[iy, ix])
            cel_w = float(analysis.regions.celestial[iy, ix])

            region_w_mult = 1.0
            if face_w > 0.30:
                region_w_mult = 0.58
            elif armor_w > 0.28:
                region_w_mult = 0.72
            elif hair_w > 0.28:
                region_w_mult = 0.70
            elif cel_w > 0.35:
                region_w_mult = 1.08

            local_step = max(1.4, brush_r * region_w_mult * 0.60)
            pts = _trace_color_ribbon(
                sx,
                sy,
                color_tone,
                analysis.tangent_x,
                analysis.tangent_y,
                analysis.grad_mag,
                target_tone=t_val,
                tone_tol=tone_tol * (0.75 if face_w > 0.30 else 1.0),
                step_size=local_step,
                max_steps=max_steps,
                edge_stop=edge_stop * (0.78 if (face_w > 0.30 or armor_w > 0.28) else 1.0),
            )
            if pts is None:
                vx, vy = float(analysis.tangent_x[iy, ix]), float(analysis.tangent_y[iy, ix])
                half_l = max(1.2, brush_r * region_w_mult * 0.65)
                pts = np.array(
                    [[sx - vx * half_l, sy - vy * half_l], [sx + vx * half_l, sy + vy * half_l]],
                    dtype=np.float32,
                )
            elif len(pts) >= 4:
                pts = smooth_polyline(pts, passes=1)

            px = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
            py = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
            mean_t = float(color_tone[py, px].mean())

            quant_levels = 11 if not is_fine_pass else 16
            q_t = 0.65 * (np.round(mean_t * quant_levels) / quant_levels) + 0.35 * mean_t
            stroke_t = float(np.clip(q_t + rng.uniform(-0.020, 0.020), 0.0, 1.0))

            alpha = int(np.clip(alpha_base * (0.70 + 0.44 * stroke_t) * (1.06 if fg_w > 0.4 else 0.88), 72, 238))
            col = palette.sample_rgba(stroke_t, alpha=alpha)

            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            w_px = max(1.2, brush_r * region_w_mult * scale * 1.24)
            widths = tapered_width_profile(len(c_pts), w_px, taper_fraction=0.22, min_ratio=0.38)

            op = StrokeOp(
                stage=Stage.COLOR_LAYERING,
                layer=layer,
                points=c_pts,
                color=col,
                width=w_px,
                widths=widths,
                smooth=True,
            )
            sort_key = stroke_t * 2.0 + (sy / ah) * 0.35
            pass_strokes.append((sort_key, op))

        pass_strokes.sort(key=lambda item: item[0])
        ops.extend(op for _, op in pass_strokes)

    # Dedicated high-precision facial & armor medallion micro-sculpting pass
    micro_mask = ((analysis.regions.face > 0.25) | (analysis.regions.armor > 0.34)) & (color_tone > 0.20)
    m_ys, m_xs = np.nonzero(micro_mask)
    if len(m_xs) > 0:
        micro_step = max(3, int(round(4.2 / max(density, 0.6))))
        sub_mask = ((m_ys % micro_step) == 0) & ((m_xs % micro_step) == 0)
        sub_xs = m_xs[sub_mask]
        sub_ys = m_ys[sub_mask]
        micro_strokes: List[Tuple[float, StrokeOp]] = []
        for sx_i, sy_i in zip(sub_xs, sub_ys):
            sx = float(sx_i) + float(rng.uniform(-0.4, 0.4))
            sy = float(sy_i) + float(rng.uniform(-0.4, 0.4))
            ix, iy = min(max(int(sx), 0), aw - 1), min(max(int(sy), 0), ah - 1)
            t_val = float(color_tone[iy, ix])
            pts = _trace_color_ribbon(
                sx,
                sy,
                color_tone,
                analysis.tangent_x,
                analysis.tangent_y,
                analysis.grad_mag,
                target_tone=t_val,
                tone_tol=0.075,
                step_size=1.4,
                max_steps=5,
                edge_stop=0.26,
            )
            if pts is None:
                continue
            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            col = palette.sample_rgba(t_val, alpha=int(np.clip(155 + t_val * 70, 145, 225)))
            w_px = max(1.1, 1.95 * scale)
            widths = tapered_width_profile(len(c_pts), w_px, taper_fraction=0.25, min_ratio=0.35)
            micro_strokes.append(
                (
                    t_val,
                    StrokeOp(
                        stage=Stage.COLOR_LAYERING,
                        layer=LayerId.COLOR_LIGHT,
                        points=c_pts,
                        color=col,
                        width=w_px,
                        widths=widths,
                        smooth=True,
                    ),
                )
            )
        micro_strokes.sort(key=lambda item: item[0])
        ops.extend(op for _, op in micro_strokes)

    return ops
