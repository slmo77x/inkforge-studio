from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from discipline.analysis import ImageAnalyzer, StyleAnalyzer, compute_canvas_layout
from discipline.config import AppConfig, QualityMode, get_quality_profile


def test_image_loading_and_analysis_outputs(sample_image_path: Path) -> None:
    config = AppConfig()
    profile = get_quality_profile(QualityMode.FAST)
    analyzer = ImageAnalyzer(config)

    rgb = analyzer.load_rgb(sample_image_path)
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert rgb.dtype == np.uint8

    result = analyzer.analyze(rgb, profile)
    h, w = result.luminance.shape
    assert max(h, w) == profile.analysis_long_edge

    # Unit ETF tangent field verification
    norms = np.hypot(result.tangent_x, result.tangent_y)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # FDoG ridges, highlight ridges, and saliency must be bounded in [0, 1] and non-trivial
    for arr in (result.fdog_primary, result.fdog_detail, result.highlight_ridges, result.saliency):
        assert float(arr.min()) >= 0.0
        assert float(arr.max()) <= 1.0
        assert float(arr.mean()) > 0.002

    # Region segmentation detects foreground, face, armor, fabric, clouds, and shadows
    assert float(result.regions.foreground.mean()) > 0.05
    assert float(result.regions.deep_shadow.mean()) > 0.02
    assert result.regions.face_bbox is not None


def test_missing_image_raises_file_not_found() -> None:
    analyzer = ImageAnalyzer(AppConfig())
    with pytest.raises(FileNotFoundError):
        analyzer.load_rgb("/nonexistent/path/missing.png")


def test_canvas_layout_reserves_title_negative_space() -> None:
    config = AppConfig()
    profile = get_quality_profile(QualityMode.NORMAL)
    layout = compute_canvas_layout(600, 600, profile, config)

    assert layout.title_top > 0
    assert layout.title_bottom > layout.title_top
    assert layout.art_y > layout.title_bottom + 20
    assert abs((layout.art_w / layout.art_h) - 1.0) < 0.02


def test_style_analyzer_default_and_custom(tmp_path: Path) -> None:
    analyzer = StyleAnalyzer()
    default_profile = analyzer.analyze(None)
    assert default_profile.palette.background == (2, 4, 6)

    # Synthetic cyan-on-black style reference
    from PIL import Image

    style_img = np.zeros((160, 160, 3), dtype=np.uint8)
    style_img[30:130, 30:130] = (20, 175, 205)
    style_path = tmp_path / "style_cyan.png"
    Image.fromarray(style_img).save(style_path)

    custom = analyzer.analyze(style_path)
    r, g, b = custom.palette.sample_rgb(0.65)
    assert b >= g * 0.85
    assert r < g
