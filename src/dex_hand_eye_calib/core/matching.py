"""Sub-pixel 1D normal-edge peak matching and multi-scale gradient pyramid utilities."""
from __future__ import annotations

import cv2
import numpy as np


def bilinear_sample(arr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation of a 2D float image at fractional (u, v)."""
    h, w = arr.shape[:2]
    u0 = np.clip(np.floor(u).astype(np.int32), 0, w - 2)
    v0 = np.clip(np.floor(v).astype(np.int32), 0, h - 2)
    du = u - u0
    dv = v - v0
    return (
        (1.0 - du) * (1.0 - dv) * arr[v0, u0]
        + du * (1.0 - dv) * arr[v0, u0 + 1]
        + (1.0 - du) * dv * arr[v0 + 1, u0]
        + du * dv * arr[v0 + 1, u0 + 1]
    )


def compute_image_gradients(gray: np.ndarray, blur_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gaussian-smoothed Sobel gradients scaled by 1/8 (per-pixel intensity slope)."""
    uf = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), float(blur_sigma))
    gx = cv2.Sobel(uf, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(uf, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    return gx, gy


def precompute_multiscale_gradients(
    grays: list[np.ndarray],
    sigmas: tuple[float, ...] | list[float],
) -> dict[float, tuple[list[np.ndarray], list[np.ndarray]]]:
    """Precompute Sobel gradient pyramids for all unique Gaussian scales."""
    out: dict[float, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for sig in dict.fromkeys(float(s) for s in sigmas):
        gxs: list[np.ndarray] = []
        gys: list[np.ndarray] = []
        for g in grays:
            gx, gy = compute_image_gradients(g, sig)
            gxs.append(gx)
            gys.append(gy)
        out[sig] = (gxs, gys)
    return out


def find_normal_residuals(
    samples: dict[str, np.ndarray],
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    search_radius: int = 8,
    min_grad: float = 6.0,
    min_align_cos: float = 0.65,
    prox_sigma_ratio: float = 1.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-pixel 1D peak search along contour normals with optional gradient polarity enforcement.

    Polarity (`samples["pol"]`):
      0  : unsigned edge (outer silhouette / foreground occluding edge)
      +1 : dark -> bright along outward normal (e.g. matte silicone pad -> aluminum/PC shell)
      -1 : bright -> dark along outward normal
    """
    h, w = gx.shape[:2]
    u = samples["u"]
    v = samples["v"]
    nx = samples["nx"]
    ny = samples["ny"]
    pol = samples["pol"]
    n_pts = u.size
    if n_pts == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)

    offsets = np.arange(-search_radius, search_radius + 1, dtype=np.float64)
    us = u[:, None] + nx[:, None] * offsets[None, :]
    vs = v[:, None] + ny[:, None] * offsets[None, :]
    inb = (us >= 2.0) & (us < w - 3.0) & (vs >= 2.0) & (vs < h - 3.0)

    gxs = bilinear_sample(gx, us, vs)
    gys = bilinear_sample(gy, us, vs)
    g_signed = gxs * nx[:, None] + gys * ny[:, None]
    g_mag = np.hypot(gxs, gys) + 1e-6

    pol_col = pol[:, None]
    g_eff = np.where(
        pol_col == 1,
        np.maximum(g_signed, 0.0),
        np.where(pol_col == -1, np.maximum(-g_signed, 0.0), np.abs(g_signed)),
    )
    align = g_eff / g_mag
    score = np.where(inb & (align > min_align_cos), g_eff * (align ** 2), 0.0)

    prox = np.exp(-0.5 * (offsets / max(search_radius * prox_sigma_ratio, 1.0)) ** 2)
    best_i = np.argmax(score * prox[None, :], axis=1)
    best_sc = score[np.arange(n_pts), best_i]
    valid = (best_sc >= min_grad) & (best_i > 0) & (best_i < len(offsets) - 1)

    res = np.zeros(n_pts, dtype=np.float64)
    idx_v = np.where(valid)[0]
    if idx_v.size:
        bi = best_i[idx_v]
        s_m = score[idx_v, bi - 1]
        s_0 = score[idx_v, bi]
        s_p = score[idx_v, bi + 1]
        denom = s_m - 2.0 * s_0 + s_p
        delta = np.where(np.abs(denom) > 1e-6, 0.5 * (s_m - s_p) / denom, 0.0)
        res[idx_v] = offsets[bi] + np.clip(delta, -0.5, 0.5)
    return res, valid, best_sc
