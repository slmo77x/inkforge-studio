from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from ..models import DrawingProgram, DrawOp, LayerId, LayerOpacityOp, Stage, StrokeOp
from .stroke_renderer import op_bounding_rect, render_op_to_painter, render_under_rim


class CanvasCompositor:
    """Manages live multi-layer RGBA drawing surfaces and incremental dirty-rect compositing."""

    LAYER_ORDER: Tuple[LayerId, ...] = (
        LayerId.GUIDES,
        LayerId.COLOR_DEEP,
        LayerId.COLOR_MID,
        LayerId.COLOR_LIGHT,
        LayerId.SHADOWS,
        LayerId.INK_LINEART,
        LayerId.INK_OUTLINES,
        LayerId.HIGHLIGHTS,
        LayerId.TYPOGRAPHY,
    )

    def __init__(self, width: int = 1200, height: int = 1480, background: Tuple[int, int, int] = (2, 4, 6)) -> None:
        self.width = width
        self.height = height
        self.background = background
        self.layers: Dict[LayerId, QImage] = {}
        self.layer_opacity: Dict[LayerId, float] = {}
        self.composite = QImage(width, height, QImage.Format.Format_RGB32)
        self.program: Optional[DrawingProgram] = None
        self.cursor: int = 0
        self._allocate_surfaces(width, height)

    def _allocate_surfaces(self, width: int, height: int) -> None:
        self.width = max(64, int(width))
        self.height = max(64, int(height))
        self.layers = {}
        self.layer_opacity = {}
        for lid in self.LAYER_ORDER:
            img = QImage(self.width, self.height, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            self.layers[lid] = img
            self.layer_opacity[lid] = 1.0
        self.composite = QImage(self.width, self.height, QImage.Format.Format_RGB32)
        self.composite.fill(QColor(*self.background))

    def clear_to_blank(self, width: Optional[int] = None, height: Optional[int] = None) -> None:
        w = width if width is not None else self.width
        h = height if height is not None else self.height
        self._allocate_surfaces(w, h)
        self.cursor = 0

    def load_program(self, program: DrawingProgram) -> None:
        self.program = program
        self.background = program.palette.background
        self._allocate_surfaces(program.layout.width, program.layout.height)
        self.cursor = 0

    def reset(self) -> None:
        self._allocate_surfaces(self.width, self.height)
        self.cursor = 0

    @property
    def is_finished(self) -> bool:
        return self.program is not None and self.cursor >= self.program.total_ops

    @property
    def progress(self) -> float:
        if self.program is None or self.program.total_ops == 0:
            return 0.0
        return min(1.0, self.cursor / float(self.program.total_ops))

    @property
    def current_stage(self) -> Stage:
        if self.program is None or self.program.total_ops == 0:
            return Stage.COMPOSITION
        if self.cursor <= 0:
            return Stage.COMPOSITION
        return self.program.stage_for_index(self.cursor - 1)

    def step(self, count: int) -> QRect:
        """Execute up to `count` next drawing operations live and re-composite the affected region."""
        if self.program is None or count <= 0 or self.cursor >= self.program.total_ops:
            return QRect()

        end = min(self.program.total_ops, self.cursor + int(count))
        batch = self.program.ops[self.cursor : end]
        self.cursor = end
        return self._execute_batch(batch)

    def render_all(self) -> QImage:
        """Execute all remaining drawing operations to completion (used for tests and headless exports)."""
        if self.program is None:
            return self.composite
        chunk = 1500
        while not self.is_finished:
            self.step(chunk)
        self._recomposite(QRect(0, 0, self.width, self.height))
        return self.composite

    def render_until_stage(self, target_stage: Stage) -> QImage:
        """Execute operations up through the end of `target_stage`."""
        if self.program is None:
            return self.composite
        end_idx = self.program.stage_ranges.get(target_stage, (0, 0))[1]
        if end_idx > self.cursor:
            self.step(end_idx - self.cursor)
        return self.composite

    def _execute_batch(self, batch: List[DrawOp]) -> QRect:
        if not batch:
            return QRect()

        dirty = QRectF()
        full_recomposite = False

        # Group operations by target layer while preserving exact execution order within each layer
        by_layer: Dict[LayerId, List[DrawOp]] = {}
        rim_ops: List[StrokeOp] = []

        for op in batch:
            if isinstance(op, LayerOpacityOp):
                self.layer_opacity[op.layer] = float(op.opacity)
                full_recomposite = True
                continue
            by_layer.setdefault(op.layer, []).append(op)
            if isinstance(op, StrokeOp) and op.under_rim_color is not None:
                rim_ops.append(op)
            rect = op_bounding_rect(op)
            if not rect.isNull():
                dirty = rect if dirty.isNull() else dirty.united(rect)

        if rim_ops:
            guide_painter = QPainter(self.layers[LayerId.GUIDES])
            guide_painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            for rop in rim_ops:
                render_under_rim(rop, guide_painter)
            guide_painter.end()

        for lid, layer_ops in by_layer.items():
            painter = QPainter(self.layers[lid])
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            for op in layer_ops:
                render_op_to_painter(op, painter)
            painter.end()

        if full_recomposite:
            target_rect = QRect(0, 0, self.width, self.height)
        elif dirty.isNull():
            return QRect()
        else:
            target_rect = dirty.toAlignedRect().intersected(QRect(0, 0, self.width, self.height))

        if not target_rect.isEmpty():
            self._recomposite(target_rect)
        return target_rect

    def _recomposite(self, rect: QRect) -> None:
        painter = QPainter(self.composite)
        painter.setClipRect(rect)
        painter.fillRect(rect, QColor(*self.background))
        for lid in self.LAYER_ORDER:
            opacity = self.layer_opacity[lid]
            if opacity <= 0.001:
                continue
            painter.setOpacity(opacity)
            painter.drawImage(rect, self.layers[lid], rect)
        painter.end()
