from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from ..models import RegionMasks


def _smooth_mask(mask: np.ndarray, sigma: float) -> np.ndarray:
    k = max(3, int(round(sigma * 4)) | 1)
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (k, k), sigma), 0.0, 1.0)


def _detect_face_bbox(rgb: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Optional Haar cascade path for OpenCV 4.x installations
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        gray_eq = cv2.equalizeHist(gray)
        cascade_dir = cv2.data.haarcascades
        candidates: list[Tuple[float, Tuple[int, int, int, int]]] = []
        min_side = max(24, int(min(h, w) * 0.08))
        max_side = int(min(h, w) * 0.52)

        for fname in (
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_frontalface_default.xml",
            "haarcascade_profileface.xml",
        ):
            cascade = cv2.CascadeClassifier(cascade_dir + fname)
            if cascade.empty():
                continue
            for angle in (0.0, -12.0, 12.0):
                if angle == 0.0:
                    rot_gray = gray_eq
                    inv_mat = None
                else:
                    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
                    rot_gray = cv2.warpAffine(gray_eq, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
                    inv_mat = cv2.invertAffineTransform(mat)
                faces = cascade.detectMultiScale(
                    rot_gray,
                    scaleFactor=1.08,
                    minNeighbors=4,
                    minSize=(min_side, min_side),
                    maxSize=(max_side, max_side),
                )
                for (fx, fy, fw, fh) in faces:
                    cx, cy = fx + fw * 0.5, fy + fh * 0.5
                    if inv_mat is not None:
                        nx = inv_mat[0, 0] * cx + inv_mat[0, 1] * cy + inv_mat[0, 2]
                        ny = inv_mat[1, 0] * cx + inv_mat[1, 1] * cy + inv_mat[1, 2]
                        fx = int(np.clip(nx - fw * 0.5, 0, w - 1))
                        fy = int(np.clip(ny - fh * 0.5, 0, h - 1))
                    center_bias = (
                        1.0
                        - 0.6 * abs((fx + fw * 0.5) / w - 0.5)
                        - 0.4 * abs((fy + fh * 0.5) / h - 0.34)
                    )
                    area_score = (fw * fh) / float(w * h)
                    candidates.append((center_bias + 1.5 * area_score, (int(fx), int(fy), int(fw), int(fh))))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

    # Version-independent multi-cue face detector (YCrCb + Lab skin chroma + smoothness + feature contrast)
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    y_ch = ycrcb[..., 0].astype(np.float32)
    cr = ycrcb[..., 1].astype(np.float32)
    cb = ycrcb[..., 2].astype(np.float32)
    a_ch = lab[..., 1].astype(np.float32)
    b_ch = lab[..., 2].astype(np.float32)
    sat = hsv[..., 1].astype(np.float32)

    # Skin sits in the rose-peach chroma band (higher Cr and Lab a*, lower yellow-gold hue),
    # distinguishing human skin from metallic gold/brass armor and dark crimson drapery.
    hue = hsv[..., 0].astype(np.float32)
    skin_hue = (hue <= 14.5) | (hue >= 170.0)
    skin = (
        (y_ch >= 52) & (y_ch <= 242)
        & (cr >= 142) & (cr <= 184)
        & (cb >= 82) & (cb <= 126)
        & (a_ch >= 139) & (a_ch <= 172)
        & (b_ch >= 126) & (b_ch <= 168)
        & (sat >= 28) & (sat <= 210)
        & skin_hue
    ).astype(np.uint8)

    # Portraits place the head in the upper half and away from extreme lateral edges
    skin[int(h * 0.48):, :] = 0
    skin[:int(h * 0.08), :] = 0
    skin[:, :int(w * 0.18)] = 0
    skin[:, int(w * 0.82):] = 0

    k_open = max(3, int(round(min(h, w) * 0.008)) | 1)
    k_close = max(5, int(round(min(h, w) * 0.018)) | 1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    best_score = -1.0
    best_box: Optional[Tuple[int, int, int, int]] = None
    img_area = float(h * w)
    for idx in range(1, num_labels):
        x, y, bw, bh, area = stats[idx]
        frac = area / img_area
        if frac < 0.0025 or frac > 0.22 or bw < 16 or bh < 16:
            continue
        aspect = bw / max(float(bh), 1.0)
        if not (0.38 <= aspect <= 1.80):
            continue
        cx_n = (x + bw * 0.5) / w
        cy_n = (y + bh * 0.5) / h
        roi = gray[y:y + bh, x:x + bw].astype(np.float32) / 255.0
        roi_a = a_ch[y:y + bh, x:x + bw]
        internal_contrast = float(np.percentile(roi, 92) - np.percentile(roi, 12))
        skin_rose_score = float(np.clip((np.median(roi_a) - 138.0) / 14.0, 0.0, 1.0))
        center_score = 1.0 - 0.9 * abs(cx_n - 0.50) - 1.1 * abs(cy_n - 0.28)
        aspect_score = 1.0 - abs(aspect - 0.80) * 0.40
        score = center_score + aspect_score + internal_contrast * 0.9 + skin_rose_score * 0.9 + min(frac * 18.0, 0.9)
        if score > best_score:
            best_score = score
            pad_x = int(bw * 0.16)
            pad_y = int(bh * 0.16)
            bx = max(0, int(x) - pad_x)
            by = max(0, int(y) - pad_y)
            bw2 = min(w - bx, int(bw) + 2 * pad_x)
            bh2 = min(h - by, int(bh) + 2 * pad_y)
            best_box = (bx, by, bw2, bh2)
    return best_box


def segment_regions(
    rgb: np.ndarray,
    luminance: np.ndarray,
    tone_map: np.ndarray,
    grad_mag: np.ndarray,
    coherence: np.ndarray,
) -> RegionMasks:
    """Segment the image into continuous semantic region weight maps.

    Produces soft masks for foreground, face, hair, armor/ornate detail,
    flowing fabric/drapery, celestial light beams, clouds, and deep shadows.
    """
    h, w = luminance.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(float(w - 1), 1.0)
    ny = yy / max(float(h - 1), 1.0)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    # Local high-frequency detail energy (distinguishes ornate armor/hair from smooth clouds)
    blur_small = cv2.GaussianBlur(luminance, (5, 5), 1.1)
    blur_large = cv2.GaussianBlur(luminance, (19, 19), 5.0)
    hf_energy = np.abs(luminance - blur_small)
    hf_density = _smooth_mask(hf_energy / (float(np.percentile(hf_energy, 98)) + 1e-5), sigma=max(3.0, w * 0.008))
    local_contrast = _smooth_mask(
        np.abs(blur_small - blur_large) / (float(np.percentile(np.abs(blur_small - blur_large), 98)) + 1e-5),
        sigma=max(4.0, w * 0.012),
    )

    # Detect border-connected luminous sky/celestial rays before foreground segmentation
    bright_bin = ((luminance > 0.44) & (ny < 0.45)).astype(np.uint8)
    n_cc, cc_labels = cv2.connectedComponents(bright_bin)
    border_bright = np.zeros((h, w), dtype=np.float32)
    top_edge_labels = set(np.unique(cc_labels[0, :])) | set(np.unique(cc_labels[:int(h * 0.30), w - 1]))
    top_edge_labels.discard(0)
    for lbl in top_edge_labels:
        # Exclude small specular weapon tips on top-left by checking low edge density or right/sky area
        comp = cc_labels == lbl
        if int(np.count_nonzero(comp)) > int(h * w * 0.012):
            border_bright[comp] = 1.0
    celestial_mask = _smooth_mask(border_bright * np.clip((luminance - 0.30) / 0.45, 0.0, 1.0), sigma=max(5.0, w * 0.014))

    # 1. Foreground subject mask via GrabCut initialized with multi-cue priors
    fg_prior = (
        0.44 * local_contrast
        + 0.36 * np.clip(sat * 1.45, 0.0, 1.0)
        + 0.25 * _smooth_mask(grad_mag, sigma=max(4.0, w * 0.012))
    ) * (1.0 - celestial_mask * 0.85)
    spatial_prior = np.exp(-(((nx - 0.50) / 0.44) ** 2 + ((ny - 0.58) / 0.50) ** 2))
    fg_score = fg_prior * (0.45 + 0.55 * spatial_prior)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[fg_score > np.percentile(fg_score, 60)] = cv2.GC_PR_FGD
    gc_mask[fg_score > np.percentile(fg_score, 84)] = cv2.GC_FGD
    gc_mask[(fg_score < np.percentile(fg_score, 18)) | (celestial_mask > 0.55)] = cv2.GC_BGD

    gc_scale = min(1.0, 320.0 / max(h, w))
    if gc_scale < 1.0:
        sw, sh = max(32, int(w * gc_scale)), max(32, int(h * gc_scale))
        rgb_small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        mask_small = cv2.resize(gc_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        rgb_small = rgb
        mask_small = gc_mask

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb_small, mask_small, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg_bin = np.where((mask_small == cv2.GC_FGD) | (mask_small == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        if gc_scale < 1.0:
            fg_bin = cv2.resize(fg_bin, (w, h), interpolation=cv2.INTER_LINEAR)
    except cv2.error:
        fg_bin = (fg_score > np.percentile(fg_score, 52)).astype(np.float32)

    foreground = _smooth_mask(
        np.maximum(fg_bin, np.clip((fg_score - 0.50) * 2.2, 0.0, 1.0)) * (1.0 - celestial_mask * 0.9),
        sigma=max(4.0, w * 0.01),
    )

    # 2. Face detection and refined elliptical facial mask
    face_bbox = _detect_face_bbox(rgb)
    face_mask = np.zeros((h, w), dtype=np.float32)
    hair_mask = np.zeros((h, w), dtype=np.float32)

    if face_bbox is not None:
        fx, fy, fw, fh = face_bbox
        fcx = fx + fw * 0.5
        fcy = fy + fh * 0.50
        rx = max(fw * 0.54, 8.0)
        ry = max(fh * 0.58, 8.0)
        ell = (((xx - fcx) / rx) ** 2 + ((yy - fcy) / ry) ** 2) <= 1.0
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        cr, cb = ycrcb[..., 1].astype(np.float32), ycrcb[..., 2].astype(np.float32)
        skin_like = np.exp(-(((cr - 156.0) / 24.0) ** 2 + ((cb - 106.0) / 22.0) ** 2))
        face_raw = ell.astype(np.float32) * (0.45 + 0.55 * skin_like)
        face_mask = _smooth_mask(face_raw, sigma=max(2.5, fw * 0.07))
        foreground = np.maximum(foreground, np.clip(face_mask * 1.4, 0.0, 1.0))

        # 3. Hair halo around upper, lateral, and nape perimeter of face
        outer_ell = (((xx - fcx) / (rx * 1.95)) ** 2 + ((yy - (fcy - ry * 0.14)) / (ry * 1.65)) ** 2) <= 1.0
        inner_core = (((xx - fcx) / (rx * 0.82)) ** 2 + ((yy - (fcy + ry * 0.08)) / (ry * 0.82)) ** 2) <= 1.0
        ring = outer_ell & (~inner_core)
        hair_cue = ring.astype(np.float32) * np.clip(1.0 - np.maximum(luminance - 0.70, 0.0) * 3.5, 0.0, 1.0)
        hair_cue *= (0.45 + 0.55 * np.clip(hf_density + coherence * 0.6, 0.0, 1.0))
        hair_mask = _smooth_mask(hair_cue * (1.0 - face_mask * 0.85) * (1.0 - celestial_mask), sigma=max(2.5, fw * 0.06))
        foreground = np.maximum(foreground, np.clip(hair_mask * 1.2, 0.0, 1.0))

    # 4. Celestial / bright background light regions (supplemented by non-foreground bright clouds)
    bg_weight = np.clip(1.0 - foreground, 0.0, 1.0)
    celestial_mask = np.clip(
        np.maximum(celestial_mask, _smooth_mask(bg_weight * np.clip((luminance - 0.44) / 0.42, 0.0, 1.0), sigma=max(4.0, w * 0.012))),
        0.0,
        1.0,
    )

    # 5. Armor / Ornate metallic details vs Flowing Fabric inside foreground
    non_head_fg = foreground * np.clip(1.0 - np.maximum(face_mask, hair_mask), 0.0, 1.0)
    # Metallic armor exhibits broad specular brightness or intricate high-frequency ornament texture
    armor_cue = np.clip(
        0.50 * hf_density + 0.48 * local_contrast + 0.52 * np.clip((val - 0.34) * 1.8, 0.0, 1.0),
        0.0,
        1.0,
    )
    armor_mask = _smooth_mask(non_head_fg * armor_cue, sigma=max(3.0, w * 0.008))

    # Fabric / drapery occupies deep mid-dark flowing folds in foreground
    fabric_cue = np.clip(1.0 - armor_cue * 0.72, 0.0, 1.0) * (0.45 + 0.55 * np.clip(sat * 1.25 + coherence * 0.5, 0.0, 1.0))
    fabric_mask = _smooth_mask(non_head_fg * fabric_cue, sigma=max(4.0, w * 0.01))

    # 6. Atmospheric clouds (remaining background)
    clouds_mask = _smooth_mask(bg_weight * np.clip(1.0 - celestial_mask * 0.75, 0.0, 1.0), sigma=max(4.0, w * 0.012))

    # 7. Deep shadow regions (clean graphic dark masses, preserving face & bright armor)
    shadow_thresh = float(np.clip(np.percentile(tone_map, 24), 0.11, 0.22))
    shadow_raw = (tone_map < shadow_thresh).astype(np.uint8)
    k_clean = max(3, int(round(min(h, w) * 0.007)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_clean, k_clean))
    shadow_clean = cv2.morphologyEx(shadow_raw, cv2.MORPH_OPEN, se)
    shadow_clean = cv2.morphologyEx(shadow_clean, cv2.MORPH_CLOSE, se)
    deep_shadow = _smooth_mask(shadow_clean.astype(np.float32), sigma=1.6)
    deep_shadow *= np.clip(1.0 - face_mask * np.clip((tone_map - 0.15) * 3.5, 0.0, 1.0), 0.0, 1.0)

    return RegionMasks(
        foreground=foreground.astype(np.float32),
        face=face_mask.astype(np.float32),
        hair=hair_mask.astype(np.float32),
        armor=armor_mask.astype(np.float32),
        fabric=fabric_mask.astype(np.float32),
        clouds=clouds_mask.astype(np.float32),
        celestial=celestial_mask.astype(np.float32),
        deep_shadow=deep_shadow.astype(np.float32),
        face_bbox=face_bbox,
    )
