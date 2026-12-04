from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize

from ..models import CanvasLayout


def analysis_to_canvas(
    pts: np.ndarray,
    aw: int,
    ah: int,
    layout: CanvasLayout,
) -> np.ndarray:
    """Map float32 (N, 2) coordinates from analysis image space to canvas pixel coordinates."""
    out = np.empty_like(pts, dtype=np.float32)
    sx = layout.art_w / max(float(aw - 1), 1.0)
    sy = layout.art_h / max(float(ah - 1), 1.0)
    out[:, 0] = layout.art_x + pts[:, 0] * sx
    out[:, 1] = layout.art_y + pts[:, 1] * sy
    return out


def smooth_polyline(pts: np.ndarray, passes: int = 2) -> np.ndarray:
    """Apply endpoint-preserving Chaikin-like curve smoothing to a polyline."""
    if len(pts) < 3:
        return pts.astype(np.float32)
    cur = pts.astype(np.float32)
    for _ in range(passes):
        if len(cur) < 3:
            break
        nxt = cur.copy()
        nxt[1:-1] = 0.25 * cur[:-2] + 0.50 * cur[1:-1] + 0.25 * cur[2:]
        cur = nxt
    return cur


def resample_polyline(pts: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Resample polyline to approximately uniform arc-length spacing."""
    if len(pts) < 2:
        return pts.astype(np.float32)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total = float(seg_lens.sum())
    if total < step * 1.2:
        return pts.astype(np.float32)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    n_samples = max(2, int(round(total / step)) + 1)
    targets = np.linspace(0.0, total, n_samples, dtype=np.float32)
    x = np.interp(targets, cum, pts[:, 0])
    y = np.interp(targets, cum, pts[:, 1])
    return np.column_stack((x, y)).astype(np.float32)


def tapered_width_profile(
    n_points: int,
    base_width: float,
    weights: Optional[np.ndarray] = None,
    taper_fraction: float = 0.22,
    min_ratio: float = 0.22,
) -> np.ndarray:
    """Generate expressive pressure-modulated ink nib widths along a stroke."""
    if n_points <= 1:
        return np.array([base_width], dtype=np.float32)
    t = np.linspace(0.0, 1.0, n_points, dtype=np.float32)
    tf = max(0.05, min(0.45, taper_fraction))
    taper = np.ones(n_points, dtype=np.float32)
    left = t < tf
    right = t > (1.0 - tf)
    taper[left] = min_ratio + (1.0 - min_ratio) * np.sin((t[left] / tf) * (0.5 * np.pi))
    taper[right] = min_ratio + (1.0 - min_ratio) * np.sin(((1.0 - t[right]) / tf) * (0.5 * np.pi))

    if weights is not None and len(weights) == n_points:
        w_mod = 0.62 + 0.76 * np.clip(weights, 0.0, 1.0)
        return (base_width * taper * w_mod).astype(np.float32)
    return (base_width * taper).astype(np.float32)


def trace_skeleton_paths(
    binary_mask: np.ndarray,
    min_length: int = 8,
    max_turn_cos: float = 0.35,
    max_path_len: int = 180,
) -> List[np.ndarray]:
    """Skeletonize a ridge map and trace connected ordered polylines split at sharp turns."""
    if not np.any(binary_mask):
        return []
    skel = skeletonize(binary_mask.astype(bool))
    ys, xs = np.nonzero(skel)
    if len(xs) == 0:
        return []

    h, w = skel.shape
    visited = np.zeros((h, w), dtype=np.uint8)

    # Precompute neighbor count to prioritize endpoints as chain start points
    skel_u8 = skel.astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel_u8, -1, kernel, borderType=cv2.BORDER_CONSTANT) * skel_u8

    endpoints = np.argwhere(deg == 1)
    others = np.argwhere(deg >= 2)
    if len(endpoints) > 0 and len(others) > 0:
        starts = np.vstack((endpoints, others))
    elif len(endpoints) > 0:
        starts = endpoints
    else:
        starts = others

    neighbors_8 = (
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    )

    paths: List[np.ndarray] = []
    for sy, sx in starts:
        sy_i, sx_i = int(sy), int(sx)
        if visited[sy_i, sx_i]:
            continue
        chain = [(float(sx_i), float(sy_i))]
        visited[sy_i, sx_i] = 1
        cy, cx = sy_i, sx_i
        prev_dx, prev_dy = 0.0, 0.0

        while len(chain) < max_path_len:
            best_pt = None
            best_score = -2.0
            for dy, dx in neighbors_8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and skel_u8[ny, nx] and not visited[ny, nx]:
                    if prev_dx == 0.0 and prev_dy == 0.0:
                        score = 1.0 if (dx == 0 or dy == 0) else 0.9
                    else:
                        inv_len = 1.0 / (1.0 if (dx == 0 or dy == 0) else 1.41421356)
                        score = (dx * prev_dx + dy * prev_dy) * inv_len
                    if score > best_score:
                        best_score = score
                        best_pt = (ny, nx, dx, dy)

            if best_pt is None:
                break
            if (prev_dx != 0.0 or prev_dy != 0.0) and best_score < max_turn_cos:
                break

            ny, nx, dx, dy = best_pt
            visited[ny, nx] = 1
            chain.append((float(nx), float(ny)))
            inv_len = 1.0 / (1.0 if (dx == 0 or dy == 0) else 1.41421356)
            if prev_dx == 0.0 and prev_dy == 0.0:
                prev_dx, prev_dy = dx * inv_len, dy * inv_len
            else:
                # Smooth direction estimate for graceful curve following
                prev_dx = 0.55 * prev_dx + 0.45 * (dx * inv_len)
                prev_dy = 0.55 * prev_dy + 0.45 * (dy * inv_len)
                norm = float(np.hypot(prev_dx, prev_dy)) + 1e-6
                prev_dx /= norm
                prev_dy /= norm
            cy, cx = ny, nx

        if len(chain) >= min_length:
            arr = np.array(chain, dtype=np.float32)
            arr = smooth_polyline(arr, passes=2)
            if len(arr) > 6:
                arr = resample_polyline(arr, step=2.2)
            paths.append(arr)

    return paths


def trace_etf_streamline(
    seed_x: float,
    seed_y: float,
    tx: np.ndarray,
    ty: np.ndarray,
    valid_mask: np.ndarray,
    angle_offset_rad: float = 0.0,
    step_size: float = 2.0,
    max_steps_each_dir: int = 24,
    occupancy: Optional[np.ndarray] = None,
    occ_scale: float = 1.0,
    edge_stop: Optional[np.ndarray] = None,
    edge_threshold: float = 0.55,
) -> Optional[np.ndarray]:
    """Integrate a curved RK2 streamline forward and backward along rotated ETF field."""
    h, w = tx.shape
    cos_a = float(np.cos(angle_offset_rad))
    sin_a = float(np.sin(angle_offset_rad))
    occ_h, occ_w = occupancy.shape if occupancy is not None else (0, 0)

    def sample_dir(px: float, py: float) -> Tuple[float, float]:
        ix = min(max(int(px), 0), w - 1)
        iy = min(max(int(py), 0), h - 1)
        vx = float(tx[iy, ix])
        vy = float(ty[iy, ix])
        rx = vx * cos_a - vy * sin_a
        ry = vx * sin_a + vy * cos_a
        return rx, ry

    def march(sign: float) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        px, py = seed_x, seed_y
        vx0, vy0 = sample_dir(px, py)
        pdx, pdy = vx0 * sign, vy0 * sign
        for step_idx in range(max_steps_each_dir):
            # RK2 midpoint step
            vx1, vy1 = sample_dir(px, py)
            if vx1 * pdx + vy1 * pdy < 0.0:
                vx1, vy1 = -vx1, -vy1
            mx = px + 0.5 * step_size * vx1
            my = py + 0.5 * step_size * vy1
            if not (1.0 <= mx < w - 1.0 and 1.0 <= my < h - 1.0):
                break
            vx2, vy2 = sample_dir(mx, my)
            if vx2 * vx1 + vy2 * vy1 < 0.0:
                vx2, vy2 = -vx2, -vy2
            nx = px + step_size * vx2
            ny = py + step_size * vy2
            if not (1.0 <= nx < w - 1.0 and 1.0 <= ny < h - 1.0):
                break
            ix, iy = int(nx), int(ny)
            if not valid_mask[iy, ix]:
                break
            if edge_stop is not None and step_idx > 1 and edge_stop[iy, ix] > edge_threshold:
                break
            if occupancy is not None and step_idx > 1:
                ox = min(max(int(nx * occ_scale), 0), occ_w - 1)
                oy = min(max(int(ny * occ_scale), 0), occ_h - 1)
                if occupancy[oy, ox]:
                    break
            pts.append((nx, ny))
            px, py = nx, ny
            pdx, pdy = vx2, vy2
        return pts

    fwd = march(1.0)
    bwd = march(-1.0)
    bwd.reverse()
    full = bwd + [(seed_x, seed_y)] + fwd
    if len(full) < 3:
        return None
    return np.array(full, dtype=np.float32)
