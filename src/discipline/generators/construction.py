from __future__ import annotations

from typing import List

import cv2
import numpy as np

from ..config import QualityProfile
from ..models import AnalysisResult, CanvasLayout, DrawOp, GuideOp, LayerId, Stage, StrokeOp
from .geometry import analysis_to_canvas, resample_polyline, smooth_polyline


def generate_construction_ops(
    analysis: AnalysisResult,
    layout: CanvasLayout,
    profile: QualityProfile,
) -> List[DrawOp]:
    """STAGE 1 — Composition guides, structural proportions, landmarks, and silhouette blocking."""
    ops: List[DrawOp] = []
    palette = analysis.style_palette
    ah, aw = analysis.luminance.shape
    ax, ay, art_w, art_h = layout.art_rect

    g_subtle = (*palette.guide_subtle, 95)
    g_main = (*palette.guide_primary, 130)
    g_accent = (*palette.outline_rim, 165)

    # 1. Outer poster proportion frame and header/artwork separation guide
    ops.append(
        GuideOp(
            stage=Stage.COMPOSITION,
            layer=LayerId.GUIDES,
            kind="rect",
            coords=(float(ax), float(ay), float(art_w), float(art_h)),
            color=g_subtle,
            width=1.0,
            dashed=True,
        )
    )
    # Central vertical composition axis spanning title header and subject
    cx_canvas = layout.width * 0.5
    ops.append(
        GuideOp(
            stage=Stage.COMPOSITION,
            layer=LayerId.GUIDES,
            kind="line",
            coords=(cx_canvas, float(layout.title_top) * 0.5, cx_canvas, float(ay + art_h)),
            color=g_subtle,
            width=0.9,
            dashed=True,
        )
    )
    # Title reserve band guides (explicitly separating DISCIPLINE negative space from artwork)
    ops.append(
        GuideOp(
            stage=Stage.COMPOSITION,
            layer=LayerId.GUIDES,
            kind="line",
            coords=(float(ax + art_w * 0.08), float(layout.title_top), float(ax + art_w * 0.92), float(layout.title_top)),
            color=g_subtle,
            width=0.8,
            dashed=True,
        )
    )
    ops.append(
        GuideOp(
            stage=Stage.COMPOSITION,
            layer=LayerId.GUIDES,
            kind="line",
            coords=(float(ax + art_w * 0.08), float(layout.title_bottom), float(ax + art_w * 0.92), float(layout.title_bottom)),
            color=g_subtle,
            width=0.8,
            dashed=True,
        )
    )

    # 2. Golden ratio & rule-of-thirds proportional intersection guides inside artwork
    for ratio in (0.382, 0.618):
        vx = ax + art_w * ratio
        hy = ay + art_h * ratio
        ops.append(
            GuideOp(
                stage=Stage.COMPOSITION,
                layer=LayerId.GUIDES,
                kind="line",
                coords=(vx, float(ay), vx, float(ay + art_h)),
                color=(*palette.guide_subtle, 64),
                width=0.75,
                dashed=True,
            )
        )
        ops.append(
            GuideOp(
                stage=Stage.COMPOSITION,
                layer=LayerId.GUIDES,
                kind="line",
                coords=(float(ax), hy, float(ax + art_w), hy),
                color=(*palette.guide_subtle, 64),
                width=0.75,
                dashed=True,
            )
        )

    # 3. Anatomical head construction ellipse and gaze reference crosshairs (if face detected)
    sx = art_w / max(float(aw - 1), 1.0)
    sy = art_h / max(float(ah - 1), 1.0)
    if analysis.regions.face_bbox is not None:
        fx, fy, fw, fh = analysis.regions.face_bbox
        fcx = ax + (fx + fw * 0.5) * sx
        fcy = ay + (fy + fh * 0.5) * sy
        rx = fw * 0.55 * sx
        ry = fh * 0.60 * sy
        ops.append(
            GuideOp(
                stage=Stage.COMPOSITION,
                layer=LayerId.GUIDES,
                kind="ellipse",
                coords=(fcx, fcy, rx, ry),
                color=g_main,
                width=1.2,
                dashed=True,
            )
        )
        # Eye-line and cranial centerline crosshairs
        ops.append(
            GuideOp(
                stage=Stage.COMPOSITION,
                layer=LayerId.GUIDES,
                kind="crosshair",
                coords=(fcx, fcy - ry * 0.14, rx * 1.35),
                color=g_accent,
                width=1.0,
            )
        )

    # 4. High-saliency structural reference points (local maxima of saliency)
    sal_blur = cv2.GaussianBlur(analysis.saliency, (0, 0), max(4.0, aw * 0.014))
    dilated = cv2.dilate(sal_blur, np.ones((25, 25), np.uint8))
    peaks = np.argwhere((sal_blur == dilated) & (sal_blur > np.percentile(sal_blur, 88)))
    if len(peaks) > 0:
        scores = sal_blur[peaks[:, 0], peaks[:, 1]]
        top_idx = np.argsort(scores)[::-1][:16]
        for idx in top_idx:
            py, px = peaks[idx]
            cx_p = ax + float(px) * sx
            cy_p = ay + float(py) * sy
            ops.append(
                GuideOp(
                    stage=Stage.COMPOSITION,
                    layer=LayerId.GUIDES,
                    kind="crosshair",
                    coords=(cx_p, cy_p, 11.0),
                    color=g_main,
                    width=0.9,
                )
            )

    # 5. Structural iso-tonal boundary contours (derived strictly from actual luminance structure)
    silhouette_specs = [
        ((analysis.coarse_tone > 0.62).astype(np.uint8), g_accent, 1.35),
        ((analysis.coarse_tone > 0.42).astype(np.uint8), g_main, 1.15),
        ((analysis.coarse_tone > 0.24).astype(np.uint8), g_subtle, 0.95),
    ]
    min_contour_pts = max(14, int(aw * 0.024))
    for mask_u8, color, width in silhouette_specs:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:22]
        for cnt in contours:
            if len(cnt) < min_contour_pts:
                continue
            eps = max(1.8, aw * 0.004)
            approx = cv2.approxPolyDP(cnt, eps, closed=True)
            if len(approx) < 4:
                continue
            pts = approx.reshape(-1, 2).astype(np.float32)
            pts = np.vstack((pts, pts[0:1]))
            pts = smooth_polyline(resample_polyline(pts, step=4.0), passes=2)
            c_pts = analysis_to_canvas(pts, aw, ah, layout)
            ops.append(
                StrokeOp(
                    stage=Stage.COMPOSITION,
                    layer=LayerId.GUIDES,
                    points=c_pts,
                    color=color,
                    width=width,
                    smooth=True,
                )
            )

    # 6. Delicate diagonal structural drafting lines blocking major illuminated forms
    diag_step = max(20, int(round(aw / 36)))
    for offset in range(-ah, aw, diag_step):
        run_pts: List[tuple[float, float]] = []
        for s in range(0, min(aw, ah), 5):
            x_i = offset + s
            y_i = s
            if 2 <= x_i < aw - 2 and 2 <= y_i < ah - 2 and analysis.coarse_tone[y_i, x_i] > 0.30:
                run_pts.append((float(x_i), float(y_i)))
            else:
                if len(run_pts) >= 5:
                    p_arr = np.array([run_pts[0], run_pts[-1]], dtype=np.float32)
                    c_pts = analysis_to_canvas(p_arr, aw, ah, layout)
                    ops.append(
                        StrokeOp(
                            stage=Stage.COMPOSITION,
                            layer=LayerId.GUIDES,
                            points=c_pts,
                            color=(*palette.guide_subtle, 68),
                            width=1.0,
                            smooth=False,
                        )
                    )
                run_pts = []
        if len(run_pts) >= 5:
            p_arr = np.array([run_pts[0], run_pts[-1]], dtype=np.float32)
            c_pts = analysis_to_canvas(p_arr, aw, ah, layout)
            ops.append(
                StrokeOp(
                    stage=Stage.COMPOSITION,
                    layer=LayerId.GUIDES,
                    points=c_pts,
                    color=(*palette.guide_subtle, 68),
                    width=1.0,
                    smooth=False,
                )
            )

    return ops
