from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, FilledPathOp, LayerId, Stage, StrokeOp
from .geometry import analysis_to_canvas, resample_polyline, smooth_polyline, tapered_width_profile, trace_etf_streamline


def _extract_polygons_with_holes(
    mask_u8: np.ndarray,
    aw: int,
    ah: int,
    layout: CanvasLayout,
    min_area: float,
) -> List[Tuple[float, np.ndarray, Tuple[np.ndarray, ...]]]:
    """Extract outer contours and their interior holes via two-level hierarchy so highlights stay preserved."""
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return []
    hier = hierarchy[0]
    results: List[Tuple[float, np.ndarray, Tuple[np.ndarray, ...]]] = []

    for idx, cnt in enumerate(contours):
        # Parent == -1 means outer contour
        if hier[idx][3] != -1:
            continue
        area = float(cv2.contourArea(cnt))
        if area < min_area or len(cnt) < 8:
            continue
        eps = max(1.2, aw * 0.0022)
        approx = cv2.approxPolyDP(cnt, eps, closed=True)
        if len(approx) < 4:
            continue
        outer = approx.reshape(-1, 2).astype(np.float32)
        outer = smooth_polyline(resample_polyline(np.vstack((outer, outer[0:1])), step=3.5), passes=1)[:-1]
        outer_canvas = analysis_to_canvas(outer, aw, ah, layout)

        holes: List[np.ndarray] = []
        child = int(hier[idx][2])
        while child != -1:
            h_cnt = contours[child]
            if cv2.contourArea(h_cnt) >= min_area * 0.35 and len(h_cnt) >= 6:
                h_approx = cv2.approxPolyDP(h_cnt, eps, closed=True)
                if len(h_approx) >= 4:
                    h_pts = h_approx.reshape(-1, 2).astype(np.float32)
                    h_pts = smooth_polyline(resample_polyline(np.vstack((h_pts, h_pts[0:1])), step=3.5), passes=1)[:-1]
                    holes.append(analysis_to_canvas(h_pts, aw, ah, layout))
            child = int(hier[child][0])

        results.append((area, outer_canvas, tuple(holes)))

    results.sort(key=lambda item: item[0], reverse=True)
    return results


def generate_shadow_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
    rng: np.random.Generator,
) -> List[DrawOp]:
    """STAGE 4 — Carved solid black shadow masses, negative-space preservation, and feathered shadow hatching."""
    ah, aw = analysis.luminance.shape
    scale = layout.art_w / max(float(aw), 1.0)
    palette = analysis.style_palette

    ops: List[DrawOp] = []
    pure_black = (*palette.ink_black, 255)
    deep_ink = (*palette.ink_black, 232)

    # 1. Core jet-black carved ink shadows (protecting lit facial planes, armor reliefs, and cape fold crests)
    face_protect = analysis.regions.face * np.clip((analysis.tone_map - 0.13) * 3.8, 0.0, 1.0)
    armor_highlight_protect = analysis.regions.armor * np.clip((analysis.highlight_ridges - 0.22) * 2.6, 0.0, 1.0)
    cape_crest_protect = analysis.regions.fabric * np.clip((analysis.detail_tone - 0.20) * 3.0, 0.0, 1.0)
    protect = np.clip(np.maximum(np.maximum(face_protect, armor_highlight_protect), cape_crest_protect * 0.72), 0.0, 1.0)

    effective_dark = analysis.tone_map + 0.24 * protect
    deep_thresh = float(np.clip(np.percentile(analysis.tone_map, 14), 0.06, 0.13))
    mid_shadow_thresh = float(np.clip(np.percentile(analysis.tone_map, 22), 0.12, 0.19))

    k_se = max(3, int(round(aw * 0.006)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_se, k_se))

    core_mask = (effective_dark < deep_thresh).astype(np.uint8)
    core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_OPEN, se)
    core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_CLOSE, se)

    min_area = max(35.0, (aw * ah) * 0.00018)
    for _, outer_c, holes_c in _extract_polygons_with_holes(core_mask, aw, ah, layout, min_area=min_area):
        ops.append(
            FilledPathOp(
                stage=Stage.BLACK_SHADOWS,
                layer=LayerId.SHADOWS,
                points=outer_c,
                color=pure_black,
                outline_color=pure_black,
                outline_width=max(1.2, 1.3 * scale),
                holes=holes_c,
            )
        )

    # Secondary ink shadow pools inside deep cape troughs, under jawline, and recessed armor pockets
    recess_mask = ((effective_dark < mid_shadow_thresh) & (core_mask == 0) & (analysis.regions.foreground > 0.30)).astype(np.uint8)
    recess_mask = cv2.morphologyEx(recess_mask, cv2.MORPH_OPEN, se)
    for _, outer_c, holes_c in _extract_polygons_with_holes(recess_mask, aw, ah, layout, min_area=min_area * 0.7):
        ops.append(
            FilledPathOp(
                stage=Stage.BLACK_SHADOWS,
                layer=LayerId.SHADOWS,
                points=outer_c,
                color=deep_ink,
                outline_color=pure_black,
                outline_width=max(0.9, 1.0 * scale),
                holes=holes_c,
            )
        )

    # 2. Feathered ink shadow fringe strokes radiating along contour tangents from shadow borders
    # Creates classic comic-book chiaroscuro feathering instead of harsh digital posterization
    dil = cv2.dilate(core_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    fringe_band = (dil > 0) & (core_mask == 0) & (effective_dark < mid_shadow_thresh + 0.16)
    f_ys, f_xs = np.nonzero(fringe_band)
    if len(f_xs) > 0:
        n_fringe = min(int(profile.hair_stroke_budget * 1.15), len(f_xs))
        chosen = rng.choice(len(f_xs), size=n_fringe, replace=False)
        occ_scale = 1.0 / max(3.2, profile.hatch_spacing_primary * 0.72)
        occ = np.zeros((max(2, int(ah * occ_scale) + 1), max(2, int(aw * occ_scale) + 1)), dtype=np.uint8)

        valid_fringe = effective_dark < (mid_shadow_thresh + 0.22)
        for idx in chosen:
            sx_i, sy_i = float(f_xs[idx]), float(f_ys[idx])
            ox0, oy0 = min(int(sx_i * occ_scale), occ.shape[1] - 1), min(int(sy_i * occ_scale), occ.shape[0] - 1)
            if occ[oy0, ox0]:
                continue
            pts = trace_etf_streamline(
                sx_i,
                sy_i,
                analysis.tangent_x,
                analysis.tangent_y,
                valid_fringe,
                angle_offset_rad=float(rng.choice([0.0, 0.55, -0.55])),
                step_size=1.8,
                max_steps_each_dir=12,
                occupancy=occ,
                occ_scale=occ_scale,
            )
            if pts is None or len(pts) < 4:
                continue
            pts = smooth_polyline(pts, passes=1)
            ox = np.clip((pts[:, 0] * occ_scale).astype(np.int32), 0, occ.shape[1] - 1)
            oy = np.clip((pts[:, 1] * occ_scale).astype(np.int32), 0, occ.shape[0] - 1)
            occ[oy, ox] = 1

            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            w_s = max(0.85, 1.15 * scale)
            widths = tapered_width_profile(len(c_pts), w_s, taper_fraction=0.35, min_ratio=0.10)
            ops.append(
                StrokeOp(
                    stage=Stage.BLACK_SHADOWS,
                    layer=LayerId.SHADOWS,
                    points=c_pts,
                    color=(*palette.ink_black, 225),
                    width=w_s,
                    widths=widths,
                    smooth=True,
                )
            )

    return ops
