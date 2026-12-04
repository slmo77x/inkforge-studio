from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from discipline.config import AppConfig, QualityMode
from discipline.generators import GenerativePipeline
from discipline.models import Stage
from discipline.rendering import CanvasCompositor, export_canvas_image


def _qimage_to_rgb(img) -> np.ndarray:
    converted = img.convertToFormat(img.Format.Format_RGB888)
    ptr = converted.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((converted.height(), converted.bytesPerLine()))
    return arr[:, : converted.width() * 3].reshape((converted.height(), converted.width(), 3)).copy()


def test_progressive_drawing_palette_compliance_and_export(qapp, sample_image_path: Path, tmp_path: Path) -> None:
    config = AppConfig()
    pipeline = GenerativePipeline(config)
    program, _ = pipeline.build_program(sample_image_path, quality=QualityMode.FAST)

    compositor = CanvasCompositor()
    compositor.load_program(program)

    # Starts completely blank black
    blank = _qimage_to_rgb(compositor.composite)
    assert int(blank.max()) <= 10

    # Advance stage by stage and confirm real progressive canvas evolution
    prev = blank
    stage_deltas = []
    for stage in Stage:
        compositor.render_until_stage(stage)
        cur = _qimage_to_rgb(compositor.composite)
        delta = float(np.mean(np.abs(cur.astype(np.int16) - prev.astype(np.int16))))
        stage_deltas.append(delta)
        prev = cur

    assert compositor.is_finished
    assert all(d > 0.0 for d in stage_deltas), f"Every stage should visually contribute: {stage_deltas}"

    # Verify final rendered artwork strictly honors dark-background monochromatic cyan/teal/blue palette
    final_rgb = _qimage_to_rgb(compositor.composite)
    lit_mask = final_rgb.max(axis=2) > 45
    assert int(np.count_nonzero(lit_mask)) > 1000
    lit_pixels = final_rgb[lit_mask]
    # Zero red/gold warm leakage from source image (cast to int16 to avoid uint8 wrap on bright cyan)
    warm_leak_ratio = float(np.mean(lit_pixels[:, 0].astype(np.int16) > lit_pixels[:, 2].astype(np.int16) + 8))
    assert warm_leak_ratio < 0.005, f"Detected warm color leakage ratio={warm_leak_ratio:.4f}"

    # Verify black negative space dominates dark regions
    dark_ratio = float(np.mean(final_rgb.max(axis=2) < 28))
    assert dark_ratio > 0.25

    # Verify high-resolution PNG export and DPI metadata
    out_file = tmp_path / "exported_discipline.png"
    saved = export_canvas_image(compositor.composite, out_file, dpi=300)
    assert saved.exists()
    with Image.open(saved) as exported:
        assert exported.size == (compositor.width, compositor.height)
        dpi = exported.info.get("dpi")
        assert dpi is not None and abs(dpi[0] - 300) < 3
