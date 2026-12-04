from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


def create_synthetic_portrait(path: Path, size: int = 320) -> Path:
    """Create a deterministic synthetic high-contrast portrait with warm armor and crimson drapery for testing."""
    img = np.full((size, size, 3), (12, 14, 18), dtype=np.uint8)

    # Atmospheric clouds and celestial burst in upper right
    cv2.ellipse(img, (int(size * 0.84), int(size * 0.14)), (int(size * 0.24), int(size * 0.14)), -30, 0, 360, (235, 210, 155), -1)
    cv2.GaussianBlur(img, (21, 21), 8.0, dst=img)

    # Flowing red drapery cape
    cape_pts = np.array(
        [
            [int(size * 0.22), int(size * 0.45)],
            [int(size * 0.78), int(size * 0.48)],
            [int(size * 0.94), int(size * 0.98)],
            [int(size * 0.15), int(size * 0.98)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [cape_pts], (125, 24, 22))
    # Drapery fold highlights
    for offset in (-28, 0, 26, 52):
        cv2.line(
            img,
            (int(size * 0.35) + offset, int(size * 0.50)),
            (int(size * 0.28) + offset, int(size * 0.95)),
            (175, 42, 34),
            5,
        )

    # Golden ornate chestplate armor
    cv2.ellipse(img, (int(size * 0.50), int(size * 0.62)), (int(size * 0.21), int(size * 0.24)), 0, 0, 360, (190, 152, 62), -1)
    cv2.ellipse(img, (int(size * 0.47), int(size * 0.57)), (int(size * 0.09), int(size * 0.11)), -15, 0, 360, (245, 232, 165), -1)
    cv2.circle(img, (int(size * 0.52), int(size * 0.64)), int(size * 0.06), (110, 78, 24), 2)
    cv2.line(img, (int(size * 0.28), int(size * 0.44)), (int(size * 0.22), int(size * 0.14)), (215, 185, 92), 14)

    # Curly hair crown
    cx, cy = int(size * 0.50), int(size * 0.28)
    for angle in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        hx = int(cx + np.cos(angle) * size * 0.12)
        hy = int(cy + np.sin(angle) * size * 0.11)
        cv2.circle(img, (hx, hy), int(size * 0.045), (120, 72, 38), -1)

    # Sculpted rose-peach face with eyes, brow, nose, lips
    cv2.ellipse(img, (cx, cy + int(size * 0.02)), (int(size * 0.09), int(size * 0.11)), 0, 0, 360, (192, 138, 118), -1)
    cv2.circle(img, (cx - int(size * 0.03), cy), int(size * 0.013), (38, 24, 22), -1)
    cv2.circle(img, (cx + int(size * 0.03), cy), int(size * 0.013), (38, 24, 22), -1)
    cv2.line(img, (cx, cy + int(size * 0.01)), (cx, cy + int(size * 0.055)), (120, 72, 62), 2)
    cv2.line(img, (cx - int(size * 0.025), cy + int(size * 0.078)), (cx + int(size * 0.025), cy + int(size * 0.078)), (110, 52, 48), 2)

    Image.fromarray(img, mode="RGB").save(path)
    return path


@pytest.fixture
def sample_image_path(tmp_path: Path) -> Path:
    return create_synthetic_portrait(tmp_path / "synthetic_warrior.png", size=320)


@pytest.fixture(scope="session")
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app
