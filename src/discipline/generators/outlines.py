from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, LayerId, Stage, StrokeOp
from .geometry import analysis_to_canvas, resample_polyline, smooth_polyline, tapered_width_profile, trace_skeleton_paths


def _semantic_priority(pts: np.ndarray, analysis: AnalysisResult) -> Tuple[int, float]:
    """Order primary outlines intentionally: silhouette -> face -> armor -> hair -> cape -> background."""
    ah, aw = analysis.luminance.shape
    xs = np.clip(pts[:, 0].astype(np.int32), 0, aw - 1)
    ys = np.clip(pts[:, 1].astype(np.int32), 0, ah - 1)
    mean_y = float(ys.mean()) / max(float(ah), 1.0)
    if float(analysis.regions.face[ys, xs].mean()) > 0.30:
        return (1, mean_y)
    if float(analysis.regions.hair[ys, xs].mean()) > 0.30:
        return (2, mean_y)
    if float(analysis.regions.armor[ys, xs].mean()) > 0.25:
        return (3, mean_y)
    if float(analysis.regions.foreground[ys, xs].mean()) > 0.45:
        return (4, mean_y)
    return (5, mean_y)


def generate_primary_outline_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
) -> List[DrawOp]:
    """STAGE 2 — Bold, expressive variable-width black ink outlines for silhouettes, face, armor, weapon, and cape."""
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette

    ink_black = (*palette.ink_black, 255)
    rim_strong = (*palette.outline_rim, 160)
    rim_soft = (*palette.guide_primary, 120)

    ops_with_order: List[Tuple[Tuple[int, float], StrokeOp]] = []

    # Primary coherent FDoG + high-gradient ink contours (strictly faithful to actual image geometry)
    # Regionally tuned thresholds keep face, ornate armor, sword, and sweeping cape folds razor-sharp
    adaptive_thresh = np.full((ah, aw), 0.33, dtype=np.float32)
    adaptive_thresh -= 0.14 * analysis.regions.face
    adaptive_thresh -= 0.10 * analysis.regions.armor
    adaptive_thresh -= 0.08 * analysis.regions.fabric
    adaptive_thresh -= 0.06 * analysis.regions.hair
    adaptive_thresh += 0.14 * analysis.regions.clouds

    strong_grad_edges = (analysis.grad_mag > 0.32) & (analysis.fdog_primary > 0.18) & (analysis.regions.foreground > 0.25)
    primary_mask = (
        (analysis.fdog_primary > adaptive_thresh)
        | strong_grad_edges
        | ((analysis.regions.face > 0.35) & (analysis.fdog_detail > 0.30))
    )
    # Remove tiny isolated specks before skeletonization
    primary_u8 = primary_mask.astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(primary_u8)
    clean_mask = np.zeros_like(primary_u8)
    min_cc_area = max(5, int(profile.primary_min_contour_len * 0.55))
    for lbl in range(1, n_cc):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_cc_area:
            clean_mask[labels == lbl] = 1

    paths = trace_skeleton_paths(
        clean_mask,
        min_length=max(5, profile.primary_min_contour_len // 2),
        max_turn_cos=0.38,
        max_path_len=145,
    )

    for path in paths:
        xs = np.clip(path[:, 0].astype(np.int32), 0, aw - 1)
        ys = np.clip(path[:, 1].astype(np.int32), 0, ah - 1)

        face_w = float(analysis.regions.face[ys, xs].mean())
        armor_w = float(analysis.regions.armor[ys, xs].mean())
        fg_w = float(analysis.regions.foreground[ys, xs].mean())
        cloud_w = float(analysis.regions.clouds[ys, xs].mean())

        mean_strength = float(analysis.fdog_primary[ys, xs].mean())
        if cloud_w > 0.58 and mean_strength < 0.45 and len(path) < profile.primary_min_contour_len:
            continue

        # Bold expressive comic-book ink line weights adapted by anatomical importance
        if face_w > 0.30:
            base_w = max(1.15, 1.20 * scale)
            rim_col = (*palette.etch_light, 165)
        elif armor_w > 0.25:
            base_w = max(1.65, 1.85 * scale)
            rim_col = rim_strong
        elif fg_w > 0.35:
            base_w = max(1.90, 2.20 * scale)
            rim_col = rim_strong
        else:
            base_w = max(1.15, 1.30 * scale)
            rim_col = rim_soft

        local_strength = np.clip(0.55 * analysis.fdog_primary[ys, xs] + 0.45 * analysis.grad_mag[ys, xs], 0.20, 1.0)
        shadow_weight = np.clip(1.0 - analysis.medium_tone[ys, xs], 0.15, 1.0)
        weights = np.clip(0.65 * local_strength + 0.35 * shadow_weight, 0.25, 1.0)

        c_pts = analysis_to_canvas(path, aw, ah, layout)
        widths = tapered_width_profile(len(c_pts), base_w, weights=weights, taper_fraction=0.20, min_ratio=0.24)
        op = StrokeOp(
            stage=Stage.PRIMARY_OUTLINES,
            layer=LayerId.INK_OUTLINES,
            points=c_pts,
            color=ink_black,
            width=base_w,
            widths=widths,
            smooth=True,
            under_rim_color=rim_col,
            under_rim_width=base_w + 1.9,
        )
        ops_with_order.append((_semantic_priority(path, analysis), op))

    ops_with_order.sort(key=lambda item: item[0])
    return [op for _, op in ops_with_order]
