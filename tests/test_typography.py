from __future__ import annotations

import numpy as np

from discipline.analysis import compute_canvas_layout
from discipline.config import AppConfig, QualityMode, get_quality_profile
from discipline.generators.typography import generate_typography_ops
from discipline.models import DrawingProgram, Stage
from discipline.palette import DEFAULT_PALETTE
from discipline.rendering import CanvasCompositor


def _qimage_to_rgb(img) -> np.ndarray:
    converted = img.convertToFormat(img.Format.Format_RGB888)
    ptr = converted.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((converted.height(), converted.bytesPerLine()))
    return arr[:, : converted.width() * 3].reshape((converted.height(), converted.width(), 3)).copy()


def test_discipline_typography_progressively_renders_in_header(qapp) -> None:
    config = AppConfig()
    profile = get_quality_profile(QualityMode.FAST)
    layout = compute_canvas_layout(500, 500, profile, config)

    ops = generate_typography_ops("DISCIPLINE", layout, DEFAULT_PALETTE, profile)
    assert len(ops) > 150
    assert all(op.stage == Stage.TYPOGRAPHY for op in ops)

    program = DrawingProgram(
        layout=layout,
        quality=QualityMode.FAST,
        palette=DEFAULT_PALETTE,
        title_text="DISCIPLINE",
        ops=ops,
        stage_ranges={Stage.TYPOGRAPHY: (0, len(ops))},
    )
    compositor = CanvasCompositor()
    compositor.load_program(program)

    # Verify progressive left-to-right construction: halfway through has fewer bright pixels than finished
    compositor.step(len(ops) // 2)
    mid_rgb = _qimage_to_rgb(compositor.composite)
    mid_lit = int(np.count_nonzero(mid_rgb[: layout.art_y].max(axis=2) > 40))

    compositor.render_all()
    full_rgb = _qimage_to_rgb(compositor.composite)
    header = full_rgb[: layout.art_y]
    artwork_area = full_rgb[layout.art_y :]

    full_lit = int(np.count_nonzero(header.max(axis=2) > 40))
    assert full_lit > mid_lit > 100

    # Artwork area must remain untouched by typography and maintain clean negative space gap above art_y
    assert int(np.count_nonzero(artwork_area.max(axis=2) > 20)) == 0
    gap_band = full_rgb[layout.art_y - 14 : layout.art_y]
    assert int(np.count_nonzero(gap_band.max(axis=2) > 35)) == 0

    # Typography pixels must stay within cyan/turquoise/blue tonal family (B >= G >= R)
    lit_pixels = header[header.max(axis=2) > 65]
    assert len(lit_pixels) > 200
    assert float(np.mean(lit_pixels[:, 2] >= lit_pixels[:, 0])) > 0.98
