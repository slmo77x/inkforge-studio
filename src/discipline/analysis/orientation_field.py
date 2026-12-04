from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def compute_etf(
    gray: np.ndarray,
    sigma_tensor: float = 2.0,
    iterations: int = 3,
    kernel_radius: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Edge Tangent Flow (tangent_x, tangent_y, coherence, grad_mag).

    Uses a smoothed structure tensor to initialize tangent vectors perpendicular to
    intensity gradients, then refines tangents iteratively along local neighbors
    with magnitude weighting and sign alignment.
    """
    img = gray.astype(np.float32)
    gx = cv2.Scharr(img, cv2.CV_32F, 1, 0) / 32.0
    gy = cv2.Scharr(img, cv2.CV_32F, 0, 1) / 32.0

    mag = np.hypot(gx, gy)
    mag_max = float(np.percentile(mag, 99.5)) + 1e-6
    mag_norm = np.clip(mag / mag_max, 0.0, 1.0).astype(np.float32)

    ksize = max(3, int(round(sigma_tensor * 4)) | 1)
    jxx = cv2.GaussianBlur(gx * gx, (ksize, ksize), sigma_tensor)
    jyy = cv2.GaussianBlur(gy * gy, (ksize, ksize), sigma_tensor)
    jxy = cv2.GaussianBlur(gx * gy, (ksize, ksize), sigma_tensor)

    diff = jxx - jyy
    disc = np.sqrt(diff * diff + 4.0 * jxy * jxy)
    trace = jxx + jyy + 1e-8
    coherence = np.clip(disc / trace, 0.0, 1.0).astype(np.float32)

    # Minor eigenvector (tangent direction, orthogonal to gradient)
    angle = 0.5 * np.arctan2(2.0 * jxy, diff) + 0.5 * np.pi
    tx = np.cos(angle).astype(np.float32)
    ty = np.sin(angle).astype(np.float32)

    # Vectorized orientation-doubled ETF refinement (handles 180-deg sign ambiguity cleanly)
    smooth_k = max(3, (kernel_radius * 2 + 1) | 1)
    weight_base = (mag_norm + 0.08) * (0.35 + 0.65 * coherence)
    for _ in range(max(1, iterations)):
        # Double-angle representation avoids opposing-vector cancellation
        c2 = tx * tx - ty * ty
        s2 = 2.0 * tx * ty
        wc2 = cv2.GaussianBlur(c2 * weight_base, (smooth_k, smooth_k), kernel_radius * 0.65)
        ws2 = cv2.GaussianBlur(s2 * weight_base, (smooth_k, smooth_k), kernel_radius * 0.65)
        theta = 0.5 * np.arctan2(ws2, wc2)
        tx = np.cos(theta).astype(np.float32)
        ty = np.sin(theta).astype(np.float32)

    return tx, ty, coherence, mag_norm


def compute_fdog(
    gray: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    sigma_e: float = 1.15,
    sigma_r: float = 1.9,
    sigma_m: float = 3.2,
    tau: float = 0.985,
    phi: float = 4.2,
) -> np.ndarray:
    """Compute Flow-Based Difference of Gaussians (FDoG) coherent dark ink lines.

    Samples a 1D DoG kernel perpendicular to the local ETF tangent, then integrates
    a 1D Gaussian along curved tangent streamlines via Euler stepping.
    Returns float32 in [0, 1] where 1 indicates a strong coherent ink ridge.
    """
    h, w = gray.shape
    img = gray.astype(np.float32)

    # Normal direction perpendicular to tangent
    nx = -ty
    ny = tx

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    half_n = max(2, int(np.ceil(sigma_r * 2.5)))
    offsets = np.arange(-half_n, half_n + 1, dtype=np.float32)
    g_e = np.exp(-0.5 * (offsets / sigma_e) ** 2)
    g_e /= g_e.sum()
    g_r = np.exp(-0.5 * (offsets / sigma_r) ** 2)
    g_r /= g_r.sum()
    dog_kernel = g_e - tau * g_r

    dog_resp = np.zeros((h, w), dtype=np.float32)
    for step, weight in zip(offsets, dog_kernel):
        if abs(float(weight)) < 1e-6:
            continue
        sx = np.clip(xx + nx * step, 0.0, w - 1.0)
        sy = np.clip(yy + ny * step, 0.0, h - 1.0)
        sampled = cv2.remap(img, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dog_resp += float(weight) * sampled

    # Integrate 1D Gaussian along curved ETF streamlines (both directions)
    half_m = max(2, int(np.ceil(sigma_m * 2.0)))
    step_len = 1.0
    m_weights = np.exp(-0.5 * (np.arange(0, half_m + 1, dtype=np.float32) / sigma_m) ** 2)

    accum = float(m_weights[0]) * dog_resp
    w_sum = float(m_weights[0])

    for sign in (1.0, -1.0):
        px = xx.copy()
        py = yy.copy()
        prev_tx = tx * sign
        prev_ty = ty * sign
        for k in range(1, half_m + 1):
            cur_tx = cv2.remap(tx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cur_ty = cv2.remap(ty, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dot = cur_tx * prev_tx + cur_ty * prev_ty
            flip = np.where(dot < 0.0, -1.0, 1.0).astype(np.float32)
            cur_tx *= flip
            cur_ty *= flip
            px = np.clip(px + cur_tx * step_len, 0.0, w - 1.0)
            py = np.clip(py + cur_ty * step_len, 0.0, h - 1.0)
            prev_tx, prev_ty = cur_tx, cur_ty

            wt = float(m_weights[k])
            accum += wt * cv2.remap(dog_resp, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_sum += wt

    hg = accum / max(w_sum, 1e-6)

    # Dark ridges produce negative hg; map softly to [0, 1] ink strength
    ink = np.where(hg < 0.0, 1.0 - np.exp(phi * hg * 14.0), 0.0).astype(np.float32)
    p99 = float(np.percentile(ink, 99.2))
    if p99 > 1e-4:
        ink = np.clip(ink / p99, 0.0, 1.0)
    return ink


def compute_highlight_ridges(
    gray: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    sigma_e: float = 0.9,
    sigma_r: float = 2.0,
) -> np.ndarray:
    """Detect luminous bright ridges (metallic specular bevels, hair curl rims, sword edges)."""
    img = gray.astype(np.float32)
    k1 = max(3, int(round(sigma_e * 4)) | 1)
    k2 = max(5, int(round(sigma_r * 4)) | 1)
    g1 = cv2.GaussianBlur(img, (k1, k1), sigma_e)
    g2 = cv2.GaussianBlur(img, (k2, k2), sigma_r)
    bright_dog = np.maximum(g1 - g2, 0.0)

    # Suppress noise in pitch-black shadows; amplify genuine luminous ridges
    lum_gate = np.clip((img - 0.22) / 0.55, 0.0, 1.0)
    ridges = bright_dog * (0.35 + 0.65 * lum_gate)

    # Smooth gently along tangent direction for coherent gleam strokes
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    smoothed = ridges * 0.5
    for step in (-1.5, 1.5):
        sx = np.clip(xx + tx * step, 0.0, w - 1.0)
        sy = np.clip(yy + ty * step, 0.0, h - 1.0)
        smoothed += 0.25 * cv2.remap(ridges, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    p99 = float(np.percentile(smoothed, 99.4))
    if p99 > 1e-5:
        smoothed = np.clip(smoothed / p99, 0.0, 1.0)
    return smoothed.astype(np.float32)
