from __future__ import annotations

import numpy as np

from discipline.palette import DEFAULT_PALETTE


def test_palette_is_strictly_monochromatic_cool_cyan_teal_blue() -> None:
    """Verify every tonal stop stays within deep black, blue, teal, turquoise, and luminous cyan (zero warm drift)."""
    for tone in np.linspace(0.0, 1.0, 41):
        r, g, b = DEFAULT_PALETTE.sample_rgb(float(tone))
        assert 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255
        if tone > 0.12:
            assert b >= g >= r, f"Warm or inverted channel ordering at tone={tone:.2f}: {(r, g, b)}"


def test_palette_background_is_deep_black() -> None:
    assert max(DEFAULT_PALETTE.background) <= 10
    assert DEFAULT_PALETTE.ink_black == (0, 0, 0)


def test_palette_lut_and_style_tint_preserve_cool_discipline() -> None:
    tones = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape(10, 10)
    lut = DEFAULT_PALETTE.sample_lut(tones)
    assert lut.shape == (10, 10, 3)
    assert lut.dtype == np.uint8

    # Even if an adversarial warm tint is passed, cool cyan/blue channel dominance is enforced
    tinted = DEFAULT_PALETTE.with_style_tint((240, 120, 30), blend=0.35)
    r, g, b = tinted.sample_rgb(0.65)
    assert b > r and g > r
