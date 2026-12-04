from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from ..palette import DEFAULT_PALETTE, InkPalette, RGB


@dataclass(frozen=True)
class StyleProfile:
    palette: InkPalette
    dark_ratio: float
    contrast_boost: float
    ink_density_scale: float


class StyleAnalyzer:
    """Extracts monochromatic tonal accent and contrast characteristics from an optional style reference."""

    def analyze(self, style_image_path: Optional[Path | str]) -> StyleProfile:
        if style_image_path is None:
            return StyleProfile(
                palette=DEFAULT_PALETTE,
                dark_ratio=0.38,
                contrast_boost=1.0,
                ink_density_scale=1.0,
            )

        path = Path(style_image_path)
        if not path.exists():
            raise FileNotFoundError(f"Style reference image not found: {path}")

        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

        if max(rgb.shape[:2]) > 512:
            scale = 512.0 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        dark_ratio = float(np.mean(lum < 0.16))
        contrast = float(np.percentile(lum, 92) - np.percentile(lum, 10))
        contrast_boost = float(np.clip(contrast / 0.72, 0.85, 1.25))

        # Sample dominant cool chromatic accent from mid-bright pixels (cyan/teal/blue band)
        mid_bright = (hsv[..., 2] > 65) & (hsv[..., 2] < 245) & (hsv[..., 1] > 40)
        cool_hue = (hsv[..., 0] >= 75) & (hsv[..., 0] <= 125)
        mask = mid_bright & cool_hue
        if int(np.count_nonzero(mask)) > 100:
            accent_arr = np.median(rgb[mask], axis=0)
            accent_rgb: RGB = (int(accent_arr[0]), int(accent_arr[1]), int(accent_arr[2]))
            palette = DEFAULT_PALETTE.with_style_tint(accent_rgb, blend=0.30)
        else:
            palette = DEFAULT_PALETTE

        edges = cv2.Canny((lum * 255).astype(np.uint8), 60, 140)
        edge_density = float(np.mean(edges > 0))
        ink_density_scale = float(np.clip(0.85 + edge_density * 2.2, 0.85, 1.30))

        return StyleProfile(
            palette=palette,
            dark_ratio=dark_ratio,
            contrast_boost=contrast_boost,
            ink_density_scale=ink_density_scale,
        )
