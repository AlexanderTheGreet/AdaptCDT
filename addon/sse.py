"""Step 0 math: screen-space error, LOD clustering, fade distances (ARCHITECTURE §4–5).

Pure NumPy. No `bpy` import, so it can be unit-tested outside Blender.
"""
from __future__ import annotations

import numpy as np

# ARCHITECTURE §5.1 table: LOD0..LOD2 activation thresholds (D_px) and CDT tolerance (px).
DEFAULT_THRESHOLDS_PX = (12.0, 4.0, 1.5)
DEFAULT_EPS_PX = (0.5, 1.5, 4.0)
HUGE_EPS_M = 1.0e3


def ppm_perspective(focal_mm, sensor_w_mm, res_x_px, dist):
    """Pixels per meter at distance `dist` (m) from the camera plane:  F*Rx / (Ws*d)."""
    dist = np.maximum(np.asarray(dist, dtype=np.float64), 1e-9)
    return (focal_mm * res_x_px) / (sensor_w_mm * dist)


def grazing_weight(normals, view_dirs, k):
    """W_angle = 1 + k * (1 - |N.V|).  Both arrays are (N, 3) unit vectors."""
    ndv = np.abs(np.einsum("ij,ij->i", normals, view_dirs))
    return 1.0 + k * (1.0 - np.clip(ndv, 0.0, 1.0))


def effective_ppm(ppm, w_angle, priority):
    """Combined per-point 'pixels per meter' used for epsilon, D_px and tiering."""
    return ppm * w_angle * priority


def target_epsilon(tolerance_px, eff_ppm, huge=HUGE_EPS_M):
    """epsilon(P) = Tol_px / (PPM_max * W_angle * Priority)   [meters]."""
    eff = np.asarray(eff_ppm, dtype=np.float64)
    with np.errstate(divide="ignore"):
        eps = np.where(eff > 1e-12, tolerance_px / np.maximum(eff, 1e-12), huge)
    return np.minimum(eps, huge).astype(np.float32)


def displacement_px(eff_ppm, height_m):
    """D_px = PPM * H_disp."""
    return np.asarray(eff_ppm, dtype=np.float64) * height_m


def fade_distance(focal_mm, res_x_px, height_m, sensor_w_mm, d_px, priority=1.0):
    """Distance (m) at which the displacement is `d_px` pixels tall:
    d = F * Rx * H * priority / (Ws * D_px)."""
    return focal_mm * res_x_px * height_m * priority / (sensor_w_mm * max(d_px, 1e-9))


def tier_table(max_tiers):
    """(thresholds_px, eps_px) for `max_tiers` LOD levels. The last tier is Base (no CDT).

    max_tiers == 4 reproduces the ARCHITECTURE §5.1 table exactly; other counts are spaced
    logarithmically between the same Hero (12 px) and Base (1.5 px) limits.
    """
    max_tiers = int(max(2, max_tiers))
    if max_tiers == 4:
        return list(DEFAULT_THRESHOLDS_PX), list(DEFAULT_EPS_PX)
    n_thr = max_tiers - 1
    thr = list(np.geomspace(12.0, 1.5, n_thr)) if n_thr > 1 else [4.0]
    eps = list(np.geomspace(0.5, 4.0, n_thr)) if n_thr > 1 else [1.0]
    return [float(t) for t in thr], [float(e) for e in eps]


def tier_from_dpx(dpx, thresholds):
    """LOD index (0 = Hero ... len(thresholds) = Base) for a D_px value."""
    for i, t in enumerate(thresholds):
        if dpx >= t:
            return i
    return len(thresholds)


def tiers_with_hysteresis(dpx_series, thresholds, hysteresis=0.15, max_lod_index=-1):
    """Per-frame LOD index with a hysteresis band against flicker.

    The tier only changes once D_px has moved `hysteresis` (fractional) past the threshold it
    would cross: going finer needs dpx >= t*(1+h), going coarser needs dpx < t*(1-h).
    `max_lod_index >= 0` clamps the coarsest allowed tier (`force_min_detail`).
    """
    out = []
    cur = None
    for dpx in dpx_series:
        if cur is None:
            cur = tier_from_dpx(dpx, thresholds)
        else:
            while cur > 0 and dpx >= thresholds[cur - 1] * (1.0 + hysteresis):
                cur -= 1
            while cur < len(thresholds) and dpx < thresholds[cur] * (1.0 - hysteresis):
                cur += 1
        out.append(cur)
    if max_lod_index >= 0:
        out = [min(t, max_lod_index) for t in out]
    return out


def constant_runs(frames, values, tol=0.0):
    """Reduce a sampled series to its change points: [(frame, value), ...].
    A value is kept when it differs from the previous kept value by more than `tol`."""
    keys = []
    for f, v in zip(frames, values):
        if not keys or abs(v - keys[-1][1]) > tol:
            keys.append((f, v))
    return keys


def nearest_present(tier, present):
    """Map a tier to the nearest generated tier (prefer coarser on ties)."""
    present = sorted(present)
    return min(present, key=lambda p: (abs(p - tier), -p))
