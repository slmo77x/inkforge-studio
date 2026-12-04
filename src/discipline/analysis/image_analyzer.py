from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import AppConfig, QualityProfile
from ..models import AnalysisResult, CanvasLayout
from .orientation_field import compute_etf, compute_fdog, compute_highlight_ridges
from .region_segmenter import segment_regions
from .style_analyzer import StyleAnalyzer


def compute_canvas_layout(
    src_w: int,
    src_h: int,
    profile: QualityProfile,
    config: AppConfig,
) -> CanvasLayout:
    """Compute poster canvas geometry with dedicated negative-space header for DISCIPLINE."""
    aspect = src_w / max(float(src_h), 1.0)
    long_edge = profile.canvas_long_edge

    if aspect >= 1.0:
        art_w = int(round(long_edge * (1.0 - 2.0 * config.margin_ratio)))
        art_h = max(64, int(round(art_w / aspect)))
    else:
        art_h = int(round(long_edge * (1.0 - config.title_header_ratio - config.margin_ratio)))
        art_w = max(64, int(round(art_h * aspect)))

    margin_x = max(24, int(round(art_w * config.margin_ratio)))
    margin_bottom = max(24, int(round(art_h * config.margin_ratio)))
    header_h = max(120, int(round(art_h * (config.title_header_ratio / (1.0 - config.title_header_ratio)))))

    canvas_w = art_w + 2 * margin_x
    canvas_h = header_h + art_h + margin_bottom

    # Title sits centered in the upper portion of the header, leaving generous negative space above artwork
    title_top = int(round(header_h * 0.22))
    title_bottom = int(round(header_h * 0.68))

    return CanvasLayout(
        width=canvas_w,
        height=canvas_h,
        art_x=margin_x,
        art_y=header_h,
        art_w=art_w,
        art_h=art_h,
        title_top=title_top,
        title_bottom=title_bottom,
    )


class ImageAnalyzer:
    """Multi-scale computer vision analyzer translating a source image into tonal, vector-flow, and semantic maps."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.style_analyzer = StyleAnalyzer()

    def load_rgb(self, path: Path | str) -> np.ndarray:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Source image not found: {file_path}")
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img)
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    def analyze(
        self,
        source_rgb: np.ndarray,
        profile: QualityProfile,
        style_path: Optional[Path | str] = None,
    ) -> AnalysisResult:
        style_profile = self.style_analyzer.analyze(style_path)

        src_h, src_w = source_rgb.shape[:2]
        scale = profile.analysis_long_edge / float(max(src_h, src_w))
        aw = max(128, int(round(src_w * scale)))
        ah = max(128, int(round(src_h * scale)))

        interp = cv2.INTER_LANCZOS4 if scale >= 1.0 else cv2.INTER_AREA
        resized = cv2.resize(source_rgb, (aw, ah), interpolation=interp)

        # Mild edge-preserving denoise eliminates JPEG compression artifacts without blurring armor/face detail
        clean_rgb = cv2.bilateralFilter(resized, d=5, sigmaColor=24, sigmaSpace=24)

        # Perceptual luminance in CIE Lab plus selective warm-chroma lift so rich crimson drapery folds
        # translate into luminous dark-teal and turquoise tonal structure rather than collapsing to black
        lab = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lum_raw = lab[..., 0] / 255.0

        r_ch = clean_rgb[..., 0].astype(np.float32) / 255.0
        g_ch = clean_rgb[..., 1].astype(np.float32) / 255.0
        b_ch = clean_rgb[..., 2].astype(np.float32) / 255.0
        warm_accent = np.maximum(r_ch - 0.5 * (g_ch + b_ch), 0.0)
        crimson_fold_lift = warm_accent * (1.0 - lum_raw * 0.45)
        lum_balanced = np.clip(lum_raw + 0.34 * crimson_fold_lift, 0.0, 1.0).astype(np.float32)

        # Local contrast enhancement (CLAHE) blended for crisp ornamental, cape fold, and facial modeling
        clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
        lum_clahe = clahe.apply(np.clip(lum_balanced * 255.0, 0, 255).astype(np.uint8)).astype(np.float32) / 255.0
        detail_tone = np.clip(0.52 * lum_balanced + 0.48 * lum_clahe, 0.0, 1.0).astype(np.float32)

        # Dramatic chiaroscuro tone curve with clean shadow separation and preserved drapery midtones
        p03 = float(np.percentile(lum_balanced, 3))
        p985 = float(np.percentile(lum_balanced, 98.5))
        norm_tone = np.clip((lum_balanced - p03) / max(p985 - p03, 0.15), 0.0, 1.0)
        boost = style_profile.contrast_boost
        tone_map = np.clip(
            0.66 * (norm_tone ** (1.06 * boost)) + 0.34 * (detail_tone ** 1.02),
            0.0,
            1.0,
        ).astype(np.float32)

        # Multi-scale edge-preserving tonal decompositions
        tone_u8 = np.clip(tone_map * 255.0, 0, 255).astype(np.uint8)
        coarse_tone = cv2.bilateralFilter(tone_u8, d=15, sigmaColor=42, sigmaSpace=32).astype(np.float32) / 255.0
        medium_tone = cv2.bilateralFilter(tone_u8, d=9, sigmaColor=24, sigmaSpace=14).astype(np.float32) / 255.0

        # Edge Tangent Flow & Structure Tensor orientation field
        tx, ty, coherence, grad_mag = compute_etf(
            medium_tone,
            sigma_tensor=2.0,
            iterations=profile.etf_iterations,
            kernel_radius=4,
        )

        # Coherent FDoG line responses at structural (primary) and fine-detail scales
        fdog_primary = compute_fdog(
            medium_tone,
            tx,
            ty,
            sigma_e=1.25,
            sigma_r=2.25,
            sigma_m=3.6,
            tau=0.982,
            phi=4.0,
        )
        fdog_detail = compute_fdog(
            detail_tone,
            tx,
            ty,
            sigma_e=0.78,
            sigma_r=1.45,
            sigma_m=2.3,
            tau=0.988,
            phi=4.8,
        )
        highlight_ridges = compute_highlight_ridges(detail_tone, tx, ty, sigma_e=0.85, sigma_r=1.9)

        # Semantic region segmentation
        regions = segment_regions(clean_rgb, lum_balanced, tone_map, grad_mag, coherence)

        # Combined perceptual saliency map prioritizing face, armor filigree, hair, and primary contours
        saliency = np.clip(
            0.42 * grad_mag
            + 0.30 * fdog_primary
            + 0.25 * regions.face
            + 0.22 * regions.armor
            + 0.14 * regions.hair
            + 0.12 * highlight_ridges,
            0.0,
            1.0,
        ).astype(np.float32)

        return AnalysisResult(
            source_rgb=clean_rgb,
            luminance=lum_balanced,
            tone_map=tone_map,
            coarse_tone=coarse_tone,
            medium_tone=medium_tone,
            detail_tone=detail_tone,
            grad_mag=grad_mag,
            tangent_x=tx,
            tangent_y=ty,
            coherence=coherence,
            fdog_primary=fdog_primary,
            fdog_detail=fdog_detail,
            highlight_ridges=highlight_ridges,
            saliency=saliency,
            regions=regions,
            style_palette=style_profile.palette,
        )
