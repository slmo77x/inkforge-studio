from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, LayerId, Stage, StrokeOp
from .geometry import (
    analysis_to_canvas,
    smooth_polyline,
    tapered_width_profile,
    trace_etf_streamline,
    trace_skeleton_paths,
)


def generate_intricate_line_art_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 3A — Fine internal line art: facial detail, hair curls, armor filigree, and flowing fabric contours."""
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette

    ink_dark = (*palette.ink_black, 238)
    ink_fine = (*palette.shadow_ink, 215)
    etch_cyan = (*palette.etch_light, 115)

    ops: List[DrawOp] = []

    # 1. Fine-scale FDoG internal details (armor floral ornaments, facial nuances, sword engraving, tasset damask)
    detail_thresh = np.full((ah, aw), 0.34, dtype=np.float32)
    detail_thresh -= 0.12 * analysis.regions.armor
    detail_thresh -= 0.11 * analysis.regions.face
    detail_thresh -= 0.08 * analysis.regions.hair
    detail_thresh += 0.14 * analysis.regions.clouds

    detail_mask = (analysis.fdog_detail > detail_thresh) & (analysis.fdog_primary < 0.62)
    detail_paths = trace_skeleton_paths(
        detail_mask,
        min_length=max(4, profile.detail_min_contour_len),
        max_turn_cos=0.30,
        max_path_len=110,
    )

    ordered_detail: List[Tuple[float, StrokeOp]] = []
    for path in detail_paths:
        xs = np.clip(path[:, 0].astype(np.int32), 0, aw - 1)
        ys = np.clip(path[:, 1].astype(np.int32), 0, ah - 1)

        face_w = float(analysis.regions.face[ys, xs].mean())
        armor_w = float(analysis.regions.armor[ys, xs].mean())
        tone_m = float(analysis.medium_tone[ys, xs].mean())

        if face_w > 0.30:
            base_w = max(0.70, 0.78 * scale)
            col = ink_fine
        elif armor_w > 0.25:
            base_w = max(0.85, 0.96 * scale)
            col = ink_dark
        else:
            base_w = max(0.80, 0.90 * scale)
            col = ink_fine

        c_pts = analysis_to_canvas(path, aw, ah, layout)
        strength = analysis.fdog_detail[ys, xs]
        widths = tapered_width_profile(len(c_pts), base_w, weights=strength, taper_fraction=0.25, min_ratio=0.18)

        # Subtle luminous etch under-rim on brighter internal ridges makes intricate filigree readable live
        under_col = etch_cyan if tone_m > 0.32 else None
        op = StrokeOp(
            stage=Stage.INTRICATE_LINE_ART,
            layer=LayerId.INK_LINEART,
            points=c_pts,
            color=col,
            width=base_w,
            widths=widths,
            smooth=True,
            under_rim_color=under_col,
            under_rim_width=base_w + 1.1 if under_col is not None else 0.0,
        )
        priority = (0.0 if face_w > 0.3 else (1.0 if armor_w > 0.25 else 2.0)) + float(ys.mean()) / ah
        ordered_detail.append((priority, op))

    ordered_detail.sort(key=lambda item: item[0])
    ops.extend(op for _, op in ordered_detail)

    # 2. Hair directional curl strokes — dense curved Bezier locks following ETF curvature
    hair_valid = analysis.regions.hair > 0.22
    hair_ys, hair_xs = np.nonzero(hair_valid & (analysis.coherence > 0.14))
    if len(hair_xs) > 0:
        weights_h = (
            analysis.regions.hair[hair_ys, hair_xs]
            * (0.4 + 0.6 * analysis.grad_mag[hair_ys, hair_xs])
        )
        prob_h = weights_h / max(float(weights_h.sum()), 1e-6)
        n_hair = min(profile.hair_stroke_budget, len(hair_xs))
        chosen = rng.choice(len(hair_xs), size=n_hair, replace=False, p=prob_h)

        occ_scale = 0.45
        occ = np.zeros((max(1, int(ah * occ_scale) + 1), max(1, int(aw * occ_scale) + 1)), dtype=np.uint8)

        for idx in chosen:
            sx_i, sy_i = float(hair_xs[idx]), float(hair_ys[idx])
            pts = trace_etf_streamline(
                sx_i,
                sy_i,
                analysis.tangent_x,
                analysis.tangent_y,
                hair_valid,
                angle_offset_rad=float(rng.normal(0.0, 0.08)),
                step_size=1.8,
                max_steps_each_dir=15,
                occupancy=occ,
                occ_scale=occ_scale,
            )
            if pts is None or len(pts) < 4:
                continue
            pts = smooth_polyline(pts, passes=2)
            ox = np.clip((pts[:, 0] * occ_scale).astype(np.int32), 0, occ.shape[1] - 1)
            oy = np.clip((pts[:, 1] * occ_scale).astype(np.int32), 0, occ.shape[0] - 1)
            occ[oy, ox] = 1

            px = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
            py = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
            tone_v = float(analysis.detail_tone[py, px].mean())
            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            w_hair = max(0.75, (0.75 + 0.65 * (1.0 - tone_v)) * scale)
            widths = tapered_width_profile(len(c_pts), w_hair, taper_fraction=0.30, min_ratio=0.14)

            # Dark ink groove for curl valleys; subtle luminous etched cyan-teal lock on lit curl ridges
            if tone_v < 0.56:
                ops.append(
                    StrokeOp(
                        stage=Stage.INTRICATE_LINE_ART,
                        layer=LayerId.INK_LINEART,
                        points=c_pts,
                        color=(*palette.ink_black, int(np.clip(185 + (1.0 - tone_v) * 65, 180, 250))),
                        width=w_hair,
                        widths=widths,
                        smooth=True,
                        under_rim_color=(*palette.guide_primary, 95) if tone_v > 0.25 else None,
                        under_rim_width=w_hair + 0.9,
                    )
                )
            else:
                ops.append(
                    StrokeOp(
                        stage=Stage.INTRICATE_LINE_ART,
                        layer=LayerId.GUIDES,
                        points=c_pts,
                        color=palette.sample_rgba(min(0.84, tone_v + 0.14), alpha=155),
                        width=w_hair * 0.9,
                        widths=widths * 0.9,
                        smooth=True,
                    )
                )

    # 3. Flowing fabric drapery contour lines (long graceful curved strokes sweeping along cape folds)
    fabric_valid = (analysis.regions.fabric > 0.28) & (analysis.tone_map > 0.10) & (analysis.tone_map < 0.78)
    fab_ys, fab_xs = np.nonzero(fabric_valid & (analysis.coherence > 0.24))
    if len(fab_xs) > 0:
        n_fab = min(int(profile.hair_stroke_budget * 0.75), len(fab_xs))
        chosen_f = rng.choice(len(fab_xs), size=n_fab, replace=False)
        occ_f = np.zeros((max(1, ah // 4 + 1), max(1, aw // 4 + 1)), dtype=np.uint8)
        for idx in chosen_f:
            sx_i, sy_i = float(fab_xs[idx]), float(fab_ys[idx])
            ox0, oy0 = min(int(sx_i * 0.25), occ_f.shape[1] - 1), min(int(sy_i * 0.25), occ_f.shape[0] - 1)
            if occ_f[oy0, ox0]:
                continue
            pts = trace_etf_streamline(
                sx_i,
                sy_i,
                analysis.tangent_x,
                analysis.tangent_y,
                fabric_valid,
                angle_offset_rad=0.0,
                step_size=2.5,
                max_steps_each_dir=28,
                occupancy=occ_f,
                occ_scale=0.25,
                edge_stop=analysis.fdog_primary,
                edge_threshold=0.72,
            )
            if pts is None or len(pts) < 5:
                continue
            pts = smooth_polyline(pts, passes=2)
            ox = np.clip((pts[:, 0] * 0.25).astype(np.int32), 0, occ_f.shape[1] - 1)
            oy = np.clip((pts[:, 1] * 0.25).astype(np.int32), 0, occ_f.shape[0] - 1)
            occ_f[oy, ox] = 1

            px = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
            py = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
            tone_v = float(analysis.tone_map[py, px].mean())
            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            w_fab = max(0.85, (0.85 + 0.60 * (1.0 - tone_v)) * scale)
            widths = tapered_width_profile(len(c_pts), w_fab, taper_fraction=0.24, min_ratio=0.16)
            ops.append(
                StrokeOp(
                    stage=Stage.INTRICATE_LINE_ART,
                    layer=LayerId.INK_LINEART,
                    points=c_pts,
                    color=(*palette.ink_black, int(np.clip(165 + (1.0 - tone_v) * 80, 160, 245))),
                    width=w_fab,
                    widths=widths,
                    smooth=True,
                    under_rim_color=(*palette.guide_subtle, 90) if tone_v > 0.25 else None,
                    under_rim_width=w_fab + 0.8,
                )
            )

    # 4. Metallic engraving lines on ornate armor plates (fine parallel directional curvature strokes)
    armor_valid = (analysis.regions.armor > 0.28) & (analysis.tone_map > 0.14) & (analysis.tone_map < 0.86)
    arm_ys, arm_xs = np.nonzero(armor_valid & (analysis.coherence > 0.20))
    if len(arm_xs) > 0:
        n_arm = min(int(profile.hair_stroke_budget * 0.85), len(arm_xs))
        chosen_a = rng.choice(len(arm_xs), size=n_arm, replace=False)
        occ_a = np.zeros((max(1, ah // 3 + 1), max(1, aw // 3 + 1)), dtype=np.uint8)
        for idx in chosen_a:
            sx_i, sy_i = float(arm_xs[idx]), float(arm_ys[idx])
            ox0, oy0 = min(int(sx_i / 3.0), occ_a.shape[1] - 1), min(int(sy_i / 3.0), occ_a.shape[0] - 1)
            if occ_a[oy0, ox0]:
                continue
            pts = trace_etf_streamline(
                sx_i,
                sy_i,
                analysis.tangent_x,
                analysis.tangent_y,
                armor_valid,
                angle_offset_rad=0.0,
                step_size=1.9,
                max_steps_each_dir=18,
                occupancy=occ_a,
                occ_scale=1.0 / 3.0,
                edge_stop=analysis.fdog_primary,
                edge_threshold=0.62,
            )
            if pts is None or len(pts) < 4:
                continue
            pts = smooth_polyline(pts, passes=2)
            ox = np.clip((pts[:, 0] / 3.0).astype(np.int32), 0, occ_a.shape[1] - 1)
            oy = np.clip((pts[:, 1] / 3.0).astype(np.int32), 0, occ_a.shape[0] - 1)
            occ_a[oy, ox] = 1

            px = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
            py = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
            tone_v = float(analysis.detail_tone[py, px].mean())
            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            w_arm = max(0.70, 0.82 * scale)
            widths = tapered_width_profile(len(c_pts), w_arm, taper_fraction=0.26, min_ratio=0.18)
            ops.append(
                StrokeOp(
                    stage=Stage.INTRICATE_LINE_ART,
                    layer=LayerId.INK_LINEART,
                    points=c_pts,
                    color=(*palette.ink_black, int(np.clip(145 + (1.0 - tone_v) * 95, 140, 240))),
                    width=w_arm,
                    widths=widths,
                    smooth=True,
                    under_rim_color=(*palette.etch_light, 95) if tone_v > 0.35 else None,
                    under_rim_width=w_arm + 0.8,
                )
            )

    return ops
