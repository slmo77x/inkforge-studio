from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPolygonF

from ..models import DrawOp, FilledPathOp, GuideOp, LayerOpacityOp, StippleOp, StrokeOp


def _qcolor(rgba: tuple[int, int, int, int]) -> QColor:
    return QColor(int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3]))


def _build_smooth_path(pts: np.ndarray, smooth: bool) -> QPainterPath:
    path = QPainterPath()
    n = len(pts)
    if n == 0:
        return path
    path.moveTo(float(pts[0, 0]), float(pts[0, 1]))
    if n == 1:
        path.lineTo(float(pts[0, 0]) + 0.1, float(pts[0, 1]) + 0.1)
        return path
    if not smooth or n == 2:
        for i in range(1, n):
            path.lineTo(float(pts[i, 0]), float(pts[i, 1]))
        return path

    # Smooth quadratic Bezier chaining through midpoints
    for i in range(1, n - 1):
        cx = float(pts[i, 0])
        cy = float(pts[i, 1])
        mx = 0.5 * (cx + float(pts[i + 1, 0]))
        my = 0.5 * (cy + float(pts[i + 1, 1]))
        path.quadTo(cx, cy, mx, my)
    path.lineTo(float(pts[-1, 0]), float(pts[-1, 1]))
    return path


def _build_variable_width_ribbon(pts: np.ndarray, widths: np.ndarray) -> Optional[QPainterPath]:
    """Construct a closed calligraphic variable-width ribbon path from spine points and per-point widths."""
    n = len(pts)
    if n < 2:
        return None
    half_w = np.maximum(widths * 0.5, 0.25).astype(np.float32)

    # Compute smooth per-vertex tangents
    tangents = np.empty((n, 2), dtype=np.float32)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]

    norms = np.hypot(tangents[:, 0], tangents[:, 1])
    valid = norms > 1e-5
    if not np.any(valid):
        return None
    tangents[valid] /= norms[valid, None]
    tangents[~valid] = np.array([1.0, 0.0], dtype=np.float32)

    # Unit normals perpendicular to tangent
    nx = -tangents[:, 1]
    ny = tangents[:, 0]

    left_x = pts[:, 0] + nx * half_w
    left_y = pts[:, 1] + ny * half_w
    right_x = pts[:, 0] - nx * half_w
    right_y = pts[:, 1] - ny * half_w

    poly = QPolygonF()
    for i in range(n):
        poly.append(QPointF(float(left_x[i]), float(left_y[i])))
    for i in range(n - 1, -1, -1):
        poly.append(QPointF(float(right_x[i]), float(right_y[i])))

    path = QPainterPath()
    path.addPolygon(poly)
    path.closeSubpath()
    return path


def op_bounding_rect(op: DrawOp) -> QRectF:
    """Compute a padded canvas bounding box for dirty-region compositing."""
    if isinstance(op, StrokeOp):
        pts = op.points
        if len(pts) == 0:
            return QRectF()
        pad = max(op.width, op.glow_width, op.under_rim_width, 2.0) * 1.4 + 4.0
        min_x = float(pts[:, 0].min()) - pad
        min_y = float(pts[:, 1].min()) - pad
        max_x = float(pts[:, 0].max()) + pad
        max_y = float(pts[:, 1].max()) + pad
        return QRectF(min_x, min_y, max_x - min_x, max_y - min_y)

    if isinstance(op, FilledPathOp):
        pts = op.points
        if len(pts) == 0:
            return QRectF()
        pad = op.outline_width + 4.0
        min_x = float(pts[:, 0].min()) - pad
        min_y = float(pts[:, 1].min()) - pad
        max_x = float(pts[:, 0].max()) + pad
        max_y = float(pts[:, 1].max()) + pad
        return QRectF(min_x, min_y, max_x - min_x, max_y - min_y)

    if isinstance(op, StippleOp):
        pts = op.points
        if len(pts) == 0:
            return QRectF()
        pad = float(pts[:, 2].max()) + 3.0
        min_x = float(pts[:, 0].min()) - pad
        min_y = float(pts[:, 1].min()) - pad
        max_x = float(pts[:, 0].max()) + pad
        max_y = float(pts[:, 1].max()) + pad
        return QRectF(min_x, min_y, max_x - min_x, max_y - min_y)

    if isinstance(op, GuideOp):
        c = op.coords
        pad = op.width + 4.0
        if op.kind == "line" and len(c) >= 4:
            x0, y0, x1, y1 = c[0], c[1], c[2], c[3]
            return QRectF(min(x0, x1) - pad, min(y0, y1) - pad, abs(x1 - x0) + 2 * pad, abs(y1 - y0) + 2 * pad)
        if op.kind == "rect" and len(c) >= 4:
            return QRectF(c[0] - pad, c[1] - pad, c[2] + 2 * pad, c[3] + 2 * pad)
        if op.kind == "ellipse" and len(c) >= 4:
            return QRectF(c[0] - c[2] - pad, c[1] - c[3] - pad, 2 * c[2] + 2 * pad, 2 * c[3] + 2 * pad)
        if op.kind == "crosshair" and len(c) >= 3:
            r = c[2] + pad
            return QRectF(c[0] - r, c[1] - r, 2 * r, 2 * r)

    return QRectF()


def render_under_rim(op: StrokeOp, painter: QPainter) -> None:
    """Render an optional subtle drafting rim onto the guide layer beneath primary ink outlines."""
    if op.under_rim_color is None or len(op.points) < 2:
        return
    path = _build_smooth_path(op.points, op.smooth)
    pen = QPen(_qcolor(op.under_rim_color), max(1.0, op.under_rim_width))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)


def render_op_to_painter(op: DrawOp, painter: QPainter) -> None:
    """Execute a single structured drawing operation onto an active antialiased QPainter."""
    if isinstance(op, LayerOpacityOp):
        return

    if isinstance(op, StrokeOp):
        pts = op.points
        if len(pts) < 2:
            return

        if op.glow_color is not None and op.glow_width > 0.0:
            glow_path = _build_smooth_path(pts, op.smooth)
            glow_pen = QPen(_qcolor(op.glow_color), op.glow_width)
            glow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            glow_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(glow_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(glow_path)

        # Use true variable-width calligraphic ribbon for expressive strokes wider than 1.05px
        if op.widths is not None and len(op.widths) == len(pts) and float(op.widths.max()) > 1.05:
            ribbon = _build_variable_width_ribbon(pts, op.widths)
            if ribbon is not None:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(_qcolor(op.color)))
                painter.drawPath(ribbon)
                return

        path = _build_smooth_path(pts, op.smooth)
        pen = QPen(_qcolor(op.color), max(0.5, op.width))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        return

    if isinstance(op, FilledPathOp):
        if len(op.points) < 3:
            return
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)

        outer_poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in op.points])
        path.addPolygon(outer_poly)
        path.closeSubpath()

        for hole in op.holes:
            if len(hole) >= 3:
                h_poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in hole])
                path.addPolygon(h_poly)
                path.closeSubpath()

        painter.setBrush(QBrush(_qcolor(op.color)))
        if op.outline_color is not None and op.outline_width > 0.0:
            pen = QPen(_qcolor(op.outline_color), op.outline_width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPath(path)
        return

    if isinstance(op, StippleOp):
        if len(op.points) == 0:
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(_qcolor(op.color)))
        for row in op.points:
            r = float(row[2])
            painter.drawEllipse(QPointF(float(row[0]), float(row[1])), r, r)
        return

    if isinstance(op, GuideOp):
        pen = QPen(_qcolor(op.color), max(0.6, op.width))
        if op.dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setDashPattern([5.0, 5.0])
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        c = op.coords
        if op.kind == "line" and len(c) >= 4:
            painter.drawLine(QPointF(c[0], c[1]), QPointF(c[2], c[3]))
        elif op.kind == "rect" and len(c) >= 4:
            painter.drawRect(QRectF(c[0], c[1], c[2], c[3]))
        elif op.kind == "ellipse" and len(c) >= 4:
            painter.drawEllipse(QPointF(c[0], c[1]), c[2], c[3])
        elif op.kind == "crosshair" and len(c) >= 3:
            cx, cy, r = c[0], c[1], c[2]
            painter.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))
            painter.drawLine(QPointF(cx, cy - r), QPointF(cx, cy + r))
            painter.drawEllipse(QPointF(cx, cy), r * 0.35, r * 0.35)
