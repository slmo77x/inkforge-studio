from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class InkCanvasWidget(QWidget):
    """Interactive zoomable and pannable dark canvas displaying the live drawing buffer."""

    image_dropped = Signal(str)
    zoom_changed = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._zoom: float = 1.0
        self._fit_mode: bool = True
        self._pan_offset = QPointF(0.0, 0.0)
        self._dragging = False
        self._last_mouse = QPointF(0.0, 0.0)
        self._active_cursor_canvas: Optional[QPointF] = None

        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 480)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_canvas_image(self, image: QImage, reset_view: bool = False) -> None:
        self._image = image
        if reset_view:
            self.fit_to_window()
        else:
            self.update()

    def set_active_pen_point(self, point: Optional[QPointF]) -> None:
        self._active_cursor_canvas = point

    def fit_to_window(self) -> None:
        self._fit_mode = True
        self._pan_offset = QPointF(0.0, 0.0)
        if self._image is not None and not self._image.isNull():
            pad = 28.0
            avail_w = max(1.0, self.width() - pad)
            avail_h = max(1.0, self.height() - pad)
            scale = min(avail_w / self._image.width(), avail_h / self._image.height())
            self._zoom = max(0.08, min(8.0, scale))
            self.zoom_changed.emit(self._zoom)
        self.update()

    def set_zoom(self, new_zoom: float, anchor: Optional[QPointF] = None) -> None:
        clamped = max(0.12, min(8.0, float(new_zoom)))
        if self._image is None or self._image.isNull():
            self._zoom = clamped
            self.zoom_changed.emit(self._zoom)
            return

        if anchor is None:
            anchor = QPointF(self.width() * 0.5, self.height() * 0.5)

        old_rect = self._target_rect()
        rel_x = (anchor.x() - old_rect.left()) / max(old_rect.width(), 1.0)
        rel_y = (anchor.y() - old_rect.top()) / max(old_rect.height(), 1.0)

        self._fit_mode = False
        self._zoom = clamped

        new_w = self._image.width() * self._zoom
        new_h = self._image.height() * self._zoom
        base_x = (self.width() - new_w) * 0.5
        base_y = (self.height() - new_h) * 0.5
        desired_left = anchor.x() - rel_x * new_w
        desired_top = anchor.y() - rel_y * new_h
        self._pan_offset = QPointF(desired_left - base_x, desired_top - base_y)

        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / 1.25)

    def zoom_actual_size(self) -> None:
        self._fit_mode = False
        self._pan_offset = QPointF(0.0, 0.0)
        self._zoom = 1.0
        self.zoom_changed.emit(self._zoom)
        self.update()

    def _target_rect(self) -> QRectF:
        if self._image is None or self._image.isNull():
            return QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        draw_w = self._image.width() * self._zoom
        draw_h = self._image.height() * self._zoom
        x = (self.width() - draw_w) * 0.5 + self._pan_offset.x()
        y = (self.height() - draw_h) * 0.5 + self._pan_offset.y()
        return QRectF(x, y, draw_w, draw_h)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit_to_window()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.set_zoom(self._zoom * factor, anchor=event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._dragging = True
            self._fit_mode = False
            self._last_mouse = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            delta = event.position() - self._last_mouse
            self._pan_offset += delta
            self._last_mouse = event.position()
            self.update()
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._dragging = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit_to_window()
            event.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in IMAGE_EXTENSIONS:
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.image_dropped.emit(str(path))
                    event.acceptProposedAction()
                    return

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(2, 4, 6))

        if self._image is None or self._image.isNull():
            painter.end()
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        target = self._target_rect()
        painter.drawImage(target, self._image)

        # Subtle dark cyan frame delineating canvas edge against the viewport
        border_pen = QPen(QColor(18, 42, 54), 1.0)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(target)

        # Live active drawing nib indicator (never baked into exported artwork)
        if self._active_cursor_canvas is not None and self._image.width() > 0:
            sx = target.width() / float(self._image.width())
            sy = target.height() / float(self._image.height())
            px = target.left() + self._active_cursor_canvas.x() * sx
            py = target.top() + self._active_cursor_canvas.y() * sy
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(QColor(96, 232, 248, 175), 1.2))
            painter.drawEllipse(QPointF(px, py), 5.5, 5.5)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(186, 250, 255, 220))
            painter.drawEllipse(QPointF(px, py), 2.0, 2.0)

        painter.end()
