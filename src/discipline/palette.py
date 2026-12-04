from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

RGBA = Tuple[int, int, int, int]
RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class InkPalette:
    background: RGB = (2, 4, 6)
    ink_black: RGB = (0, 0, 0)
    shadow_ink: RGB = (3, 10, 16)
    guide_primary: RGB = (22, 92, 114)
    guide_subtle: RGB = (12, 52, 68)
    outline_rim: RGB = (26, 116, 140)
    etch_light: RGB = (36, 148, 174)
    typography_glow: RGB = (18, 108, 132)
    typography_stroke: RGB = (118, 232, 248)
    typography_highlight: RGB = (212, 250, 255)
    tonal_stops: Tuple[Tuple[float, RGB], ...] = (
        (0.00, (0, 0, 0)),
        (0.14, (2, 8, 14)),
        (0.24, (5, 22, 34)),
        (0.36, (8, 42, 60)),
        (0.49, (12, 68, 92)),
        (0.62, (16, 104, 130)),
        (0.74, (24, 148, 176)),
        (0.84, (52, 196, 218)),
        (0.92, (118, 232, 246)),
        (0.97, (176, 246, 255)),
        (1.00, (226, 252, 255)),
    )

    def sample_rgb(self, tone: float) -> RGB:
        t = float(np.clip(tone, 0.0, 1.0))
        stops = self.tonal_stops
        for idx in range(len(stops) - 1):
            t0, c0 = stops[idx]
            t1, c1 = stops[idx + 1]
            if t <= t1:
                u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                return (
                    int(round(c0[0] + (c1[0] - c0[0]) * u)),
                    int(round(c0[1] + (c1[1] - c0[1]) * u)),
                    int(round(c0[2] + (c1[2] - c0[2]) * u)),
                )
        return stops[-1][1]

    def sample_rgba(self, tone: float, alpha: int = 255) -> RGBA:
        r, g, b = self.sample_rgb(tone)
        return (r, g, b, int(np.clip(alpha, 0, 255)))

    def sample_lut(self, tones: np.ndarray) -> np.ndarray:
        clipped = np.clip(tones, 0.0, 1.0).astype(np.float32)
        xp = np.array([s[0] for s in self.tonal_stops], dtype=np.float32)
        out = np.empty(clipped.shape + (3,), dtype=np.uint8)
        for ch in range(3):
            fp = np.array([s[1][ch] for s in self.tonal_stops], dtype=np.float32)
            out[..., ch] = np.clip(np.round(np.interp(clipped, xp, fp)), 0, 255).astype(np.uint8)
        return out

    def tonal_band_color(self, band_index: int, total_bands: int, alpha: int = 220) -> RGBA:
        if total_bands <= 1:
            return self.sample_rgba(0.6, alpha)
        t = 0.18 + 0.78 * (band_index / (total_bands - 1))
        return self.sample_rgba(t, alpha)

    def typography_gradient(self, vertical_t: float, alpha: int = 255) -> RGBA:
        # Bright ice-cyan along upper edges tapering smoothly to rich turquoise-teal at baseline
        u = float(np.clip(vertical_t, 0.0, 1.0))
        tone = 0.96 - 0.42 * (u ** 0.85)
        return self.sample_rgba(tone, alpha)

    def with_style_tint(self, accent_hue_rgb: RGB, blend: float = 0.25) -> "InkPalette":
        """Adapt tonal stops gently toward an extracted style-reference palette while keeping monochromatic ink integrity."""
        b = float(np.clip(blend, 0.0, 0.45))
        if b <= 0.0:
            return self
        accent = np.array(accent_hue_rgb, dtype=np.float32)
        accent_norm = accent / max(float(accent.max()), 1.0)
        # Enforce cyan/teal/blue chromatic dominance (never warm tones)
        accent_norm[0] = min(accent_norm[0], accent_norm[1] * 0.55, accent_norm[2] * 0.55)

        adjusted = []
        for pos, col in self.tonal_stops:
            if pos < 0.16 or pos > 0.95:
                adjusted.append((pos, col))
                continue
            base = np.array(col, dtype=np.float32)
            lum = float(base.max())
            target = accent_norm * lum
            mixed = base * (1.0 - b) + target * b
            adjusted.append(
                (pos, (int(np.clip(mixed[0], 0, 255)), int(np.clip(mixed[1], 0, 255)), int(np.clip(mixed[2], 0, 255))))
            )
        return InkPalette(
            background=self.background,
            ink_black=self.ink_black,
            shadow_ink=self.shadow_ink,
            guide_primary=self.guide_primary,
            guide_subtle=self.guide_subtle,
            outline_rim=self.outline_rim,
            etch_light=self.etch_light,
            typography_glow=self.typography_glow,
            typography_stroke=self.typography_stroke,
            typography_highlight=self.typography_highlight,
            tonal_stops=tuple(adjusted),
        )


DEFAULT_PALETTE = InkPalette()
