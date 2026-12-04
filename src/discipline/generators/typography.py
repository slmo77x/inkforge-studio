from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PySide6.QtGui import QFont, QFontDatabase, QPainterPath

from ..config import QualityProfile
from ..models import CanvasLayout, DrawOp, GuideOp, LayerId, Stage, StrokeOp
from ..palette import InkPalette

PREFERRED_SERIF_FAMILIES = (
    "Cinzel",
    "Trajan Pro",
    "Cormorant Garamond",
    "EB Garamond",
    "Didot",
    "Bodoni 72",
    "Times New Roman",
    "Georgia",
    "FreeSerif",
    "Liberation Serif",
    "DejaVu Serif",
    "Bitstream Charter",
)


def _select_monumental_font(point_size: float) -> QFont:
    available = set(QFontDatabase.families())
    chosen = "Serif"
    for family in PREFERRED_SERIF_FAMILIES:
        if family in available:
            chosen = family
            break
    font = QFont(chosen)
    font.setPixelSize(max(24, int(round(point_size))))
    font.setWeight(QFont.Weight.Bold)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def _clip_segment_even_odd(
    x_coord: float,
    polygons: List[np.ndarray],
) -> List[Tuple[float, float]]:
    """Compute interior vertical y-intervals inside closed glyph polygons at x = x_coord using even-odd parity."""
    intersections: List[float] = []
    for poly in polygons:
        n = len(poly)
        if n < 3:
            continue
        x0 = poly[:, 0]
        y0 = poly[:, 1]
        x1 = np.roll(x0, -1)
        y1 = np.roll(y0, -1)
        cond = ((x0 <= x_coord) & (x1 > x_coord)) | ((x1 <= x_coord) & (x0 > x_coord))
        idxs = np.nonzero(cond)[0]
        for idx in idxs:
            dx = float(x1[idx] - x0[idx])
            if abs(dx) < 1e-7:
                continue
            t = (x_coord - float(x0[idx])) / dx
            intersections.append(float(y0[idx]) + t * float(y1[idx] - y0[idx]))

    if len(intersections) < 2:
        return []
    intersections.sort()
    spans: List[Tuple[float, float]] = []
    for i in range(0, len(intersections) - 1, 2):
        ya, yb = intersections[i], intersections[i + 1]
        if yb - ya >= 1.0:
            spans.append((ya, yb))
    return spans


def _extract_glyph_polygons(char: str, font: QFont) -> Tuple[List[np.ndarray], float, float, float, float]:
    """Extract high-precision vector polygon subpaths for a single uppercase glyph via QPainterPath."""
    path = QPainterPath()
    path.addText(0.0, 0.0, font, char)
    rect = path.boundingRect()
    subpolys = path.toSubpathPolygons()
    polys: List[np.ndarray] = []
    for qpoly in subpolys:
        pts = np.array([[float(qpoly.at(i).x()), float(qpoly.at(i).y())] for i in range(qpoly.count())], dtype=np.float32)
        if len(pts) >= 3:
            polys.append(pts)
    return polys, float(rect.left()), float(rect.top()), float(rect.width()), float(rect.height())


def generate_typography_ops(
    title_text: str,
    layout: CanvasLayout,
    palette: InkPalette,
    profile: QualityProfile,
) -> List[DrawOp]:
    """STAGE 7 — Progressively construct uppercase DISCIPLINE typography via vector glyph contours and engraved shading."""
    text = (title_text or "DISCIPLINE").strip().upper()
    if not text:
        return []

    ops: List[DrawOp] = []
    band_h = max(48.0, float(layout.title_bottom - layout.title_top))
    target_w = layout.art_w * 0.78

    # Solve font pixel size so tracked uppercase letters fit harmoniously with refined negative space
    letter_spacing_ratio = 0.34
    base_px = band_h * 0.86
    font = _select_monumental_font(base_px)

    glyph_data = []
    for ch in text:
        polys, gx, gy, gw, gh = _extract_glyph_polygons(ch, font)
        glyph_data.append((ch, polys, gx, gy, gw, gh))

    raw_widths = [max(gw, base_px * 0.26) for _, _, _, _, gw, _ in glyph_data]
    raw_spacing = base_px * letter_spacing_ratio
    total_raw_w = sum(raw_widths) + raw_spacing * max(len(text) - 1, 0)
    if total_raw_w > target_w and total_raw_w > 1.0:
        fit_scale = target_w / total_raw_w
        base_px *= fit_scale
        font = _select_monumental_font(base_px)
        glyph_data = []
        for ch in text:
            polys, gx, gy, gw, gh = _extract_glyph_polygons(ch, font)
            glyph_data.append((ch, polys, gx, gy, gw, gh))
        raw_widths = [max(gw, base_px * 0.26) for _, _, _, _, gw, _ in glyph_data]
        raw_spacing = base_px * letter_spacing_ratio
        total_raw_w = sum(raw_widths) + raw_spacing * max(len(text) - 1, 0)

    # Compute overall cap height and exact centered position in pure black header
    heights = [gh for _, _, _, _, _, gh in glyph_data if gh > 0]
    tops = [gy for _, _, _, gy, _, gh in glyph_data if gh > 0]
    cap_h = float(np.median(heights)) if heights else band_h * 0.7
    min_top = float(min(tops)) if tops else -cap_h

    start_x = (layout.width - total_raw_w) * 0.5
    center_y = 0.5 * (layout.title_top + layout.title_bottom)
    baseline_y = center_y - (min_top + cap_h * 0.5)
    cap_top_y = baseline_y + min_top
    cap_bot_y = cap_top_y + cap_h

    # 1. Subtle typographic registration hairlines and ornamental tapered divider rule below title
    rule_y = cap_bot_y + max(18.0, (layout.art_y - cap_bot_y) * 0.38)
    rule_half = total_raw_w * 0.44
    cx = layout.width * 0.5
    ops.append(
        GuideOp(
            stage=Stage.TYPOGRAPHY,
            layer=LayerId.TYPOGRAPHY,
            kind="line",
            coords=(start_x - 16.0, cap_top_y, start_x + total_raw_w + 16.0, cap_top_y),
            color=(*palette.guide_subtle, 65),
            width=0.75,
            dashed=True,
        )
    )
    ops.append(
        GuideOp(
            stage=Stage.TYPOGRAPHY,
            layer=LayerId.TYPOGRAPHY,
            kind="line",
            coords=(start_x - 16.0, cap_bot_y, start_x + total_raw_w + 16.0, cap_bot_y),
            color=(*palette.guide_subtle, 75),
            width=0.75,
            dashed=True,
        )
    )

    # Refined tapered divider rule with small engraved central diamond ornament
    diamond_r = max(3.5, cap_h * 0.065)
    left_rule = np.array([[cx - rule_half, rule_y], [cx - diamond_r * 2.4, rule_y]], dtype=np.float32)
    right_rule = np.array([[cx + diamond_r * 2.4, rule_y], [cx + rule_half, rule_y]], dtype=np.float32)
    diamond = np.array(
        [
            [cx, rule_y - diamond_r],
            [cx + diamond_r * 1.45, rule_y],
            [cx, rule_y + diamond_r],
            [cx - diamond_r * 1.45, rule_y],
            [cx, rule_y - diamond_r],
        ],
        dtype=np.float32,
    )
    ops.append(
        StrokeOp(
            stage=Stage.TYPOGRAPHY,
            layer=LayerId.TYPOGRAPHY,
            points=left_rule,
            color=palette.sample_rgba(0.68, alpha=170),
            width=1.25,
            widths=np.array([0.25, 1.35], dtype=np.float32),
            smooth=False,
        )
    )
    ops.append(
        StrokeOp(
            stage=Stage.TYPOGRAPHY,
            layer=LayerId.TYPOGRAPHY,
            points=right_rule,
            color=palette.sample_rgba(0.68, alpha=170),
            width=1.25,
            widths=np.array([1.35, 0.25], dtype=np.float32),
            smooth=False,
        )
    )
    ops.append(
        StrokeOp(
            stage=Stage.TYPOGRAPHY,
            layer=LayerId.TYPOGRAPHY,
            points=diamond,
            color=(*palette.typography_stroke, 220),
            width=1.35,
            smooth=False,
        )
    )

    # 2. Construct each letter progressively from left to right (D -> I -> S -> C -> I -> P -> L -> I -> N -> E)
    cursor_x = start_x
    hatch_step = max(1.0, profile.typography_hatch_step * (layout.width / 1600.0))

    for idx, (ch, polys, gx, gy, gw, gh) in enumerate(glyph_data):
        adv_w = raw_widths[idx]
        if not polys:
            cursor_x += adv_w + raw_spacing
            continue

        dx = cursor_x - gx
        dy = baseline_y
        placed_polys: List[np.ndarray] = []
        for poly in polys:
            shifted = poly.copy()
            shifted[:, 0] += dx
            shifted[:, 1] += dy
            placed_polys.append(shifted)

        # 2a. Subtle backlit dark-teal luminous aura along letter contours
        for poly in placed_polys:
            closed = np.vstack((poly, poly[0:1]))
            ops.append(
                StrokeOp(
                    stage=Stage.TYPOGRAPHY,
                    layer=LayerId.TYPOGRAPHY,
                    points=closed,
                    color=(*palette.typography_glow, 95),
                    width=max(2.6, cap_h * 0.055),
                    smooth=False,
                    glow_color=(*palette.typography_glow, 48),
                    glow_width=max(7.5, cap_h * 0.14),
                )
            )

        # 2b. Crisp outer contour vector trace for the letterform
        for poly in placed_polys:
            closed = np.vstack((poly, poly[0:1]))
            ops.append(
                StrokeOp(
                    stage=Stage.TYPOGRAPHY,
                    layer=LayerId.TYPOGRAPHY,
                    points=closed,
                    color=(*palette.typography_stroke, 238),
                    width=max(1.35, cap_h * 0.022),
                    smooth=False,
                )
            )

        # 2c. Progressive metallic-engraved gradient shading strokes clipped cleanly inside the glyph polygon
        min_x = min(float(p[:, 0].min()) for p in placed_polys)
        max_x = max(float(p[:, 0].max()) for p in placed_polys)
        # Vertical engraving stroke sweep with segmented luminous cyan -> turquoise -> deep teal tonal gradient
        xs_scan = np.arange(min_x + hatch_step * 0.4, max_x, hatch_step)
        n_v_bands = 5
        for x_val in xs_scan:
            spans = _clip_segment_even_odd(float(x_val), placed_polys)
            for ya, yb in spans:
                # Break vertical span into tonal gradient sub-strokes so each letter shimmers from top to bottom
                for b in range(n_v_bands):
                    f0 = b / n_v_bands
                    f1 = (b + 1) / n_v_bands
                    sy0 = ya + (yb - ya) * f0
                    sy1 = ya + (yb - ya) * f1
                    v_norm = ((0.5 * (sy0 + sy1)) - cap_top_y) / max(cap_h, 1.0)
                    col = palette.typography_gradient(v_norm, alpha=238)
                    seg = np.array([[float(x_val), sy0], [float(x_val), sy1 + 0.5]], dtype=np.float32)
                    ops.append(
                        StrokeOp(
                            stage=Stage.TYPOGRAPHY,
                            layer=LayerId.TYPOGRAPHY,
                            points=seg,
                            color=col,
                            width=max(1.15, hatch_step * 1.15),
                            smooth=False,
                        )
                    )

        # 2d. Fine angled burin cross-engraving lines inside lower half of each letter for authentic print craftsmanship
        diag_step = max(3.2, hatch_step * 2.8)
        for x_val in np.arange(min_x + diag_step * 0.5, max_x, diag_step):
            spans = _clip_segment_even_odd(float(x_val), placed_polys)
            for ya, yb in spans:
                mid_y = max(ya, cap_top_y + cap_h * 0.58)
                if yb - mid_y > 2.5:
                    seg = np.array([[float(x_val), mid_y], [float(x_val), yb]], dtype=np.float32)
                    ops.append(
                        StrokeOp(
                            stage=Stage.TYPOGRAPHY,
                            layer=LayerId.TYPOGRAPHY,
                            points=seg,
                            color=(*palette.ink_black, 85),
                            width=max(0.75, hatch_step * 0.55),
                            smooth=False,
                        )
                    )

        # 2e. Crisp bright ice-cyan upper chiseled bevel highlight + razor-sharp black engraved edge shadow
        bevel_shift = max(1.0, cap_h * 0.016)
        for poly in placed_polys:
            closed = np.vstack((poly, poly[0:1]))
            shadow_poly = closed.copy()
            shadow_poly[:, 0] += bevel_shift * 1.15
            shadow_poly[:, 1] += bevel_shift * 1.15
            ops.append(
                StrokeOp(
                    stage=Stage.TYPOGRAPHY,
                    layer=LayerId.TYPOGRAPHY,
                    points=shadow_poly,
                    color=(*palette.ink_black, 175),
                    width=max(1.1, cap_h * 0.018),
                    smooth=False,
                )
            )
            hi_poly = closed.copy()
            hi_poly[:, 1] -= bevel_shift * 0.35
            ops.append(
                StrokeOp(
                    stage=Stage.TYPOGRAPHY,
                    layer=LayerId.TYPOGRAPHY,
                    points=hi_poly,
                    color=(*palette.typography_highlight, 185),
                    width=max(0.9, cap_h * 0.014),
                    smooth=False,
                )
            )

        cursor_x += adv_w + raw_spacing

    return ops
