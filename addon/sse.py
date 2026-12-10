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


def detail_target_local(detail_cm, metres_per_world_unit, max_world_stretch):
    """Physical soft target -> mesh-local length, independent of UI units.

    Use the largest sampled linear stretch across the mesh instances. For
    shared/animated objects this is conservative: no instance is assigned
    a larger nominal physical target merely because another is smaller.
    This is a preference, not the heightfield error tolerance or a hard
    lower edge-length bound.
    """
    values = np.asarray([detail_cm,metres_per_world_unit,max_world_stretch],dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values<=0.0):
        raise ValueError("detail target, scene unit scale and object stretch must be finite and positive")
    result = float(values[0]*0.01/(values[1]*values[2]))
    if not np.isfinite(result) or result<=0.0:
        raise ValueError("invalid mesh-local detail target")
    return result


def local_aabb(points):
    """Bounds of the undisplaced SOURCE mesh, calculated once per mesh."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if len(points) == 0:
        return None
    if not np.isfinite(points).all():
        raise ValueError("non-finite SOURCE positions")
    return points.min(axis=0), points.max(axis=0)


def world_aabb(bounds, matrix):
    """Conservative world-space AABB of a transformed local AABB.

    Exact for the transformed box, conservative for the mesh. Handles rotation,
    negative scale and shear without transforming every vertex every frame.
    """
    if bounds is None:
        return None
    lo, hi = bounds
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError("invalid object transform")
    center = m[:3, :3] @ ((lo + hi) * 0.5) + m[:3, 3]
    extent = np.abs(m[:3, :3]) @ ((hi - lo) * 0.5)
    return center - extent, center + extent


def frame_bounds(frame, ortho, rx, ry):
    """Camera-local bounds and conservative pixels/unit from Blender view_frame.

    Perspective bounds are on the unit-depth plane; orthographic bounds
    are in camera-local length units. Lens shift and aspect are already
    present in view_frame, so don't apply them a second time.
    """
    points = np.asarray(frame, dtype=np.float64)
    if points.shape != (4, 3) or not np.isfinite(points).all():
        raise ValueError("invalid camera view frame")
    xy = points[:, :2]
    if not ortho:
        depth = -points[:, 2]
        if np.any(depth <= 0):
            raise ValueError("perspective camera frame must be in front of camera")
        xy = xy / depth[:, None]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    width, height = hi - lo
    if width <= 0 or height <= 0 or rx <= 0 or ry <= 0:
        raise ValueError("invalid camera frame or render dimensions")
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])), float(max(rx / width, ry / height))


def frustum_planes(cam, margin=0.0):
    """Camera-local half-spaces, inside when dot(n,p)+offset >= 0."""
    near = float(cam["clip_start"])
    far = float(cam["clip_end"])
    if not (np.isfinite(near) and np.isfinite(far) and 0 < near < far):
        raise ValueError("invalid camera clip range")
    frame = cam["bounds"]
    if frame is None:
        # Panoramic/unsupported projection: there is no planar side frustum
        # that safely bounds it. The caller treats it conservatively visible.
        return None
    l, r, b, t = frame
    if not (np.isfinite(frame).all() and l < r and b < t):
        raise ValueError("invalid camera frame bounds")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("invalid frustum margin")
    dx, dy = (r - l) * margin * 0.5, (t - b) * margin * 0.5
    l, r, b, t = l - dx, r + dx, b - dy, t + dy
    if cam["ortho"]:
        side = [(1., 0., 0., -l), (-1., 0., 0., r),
                (0., 1., 0., -b), (0., -1., 0., t)]
    else:
        side = [(1., 0., l, 0.), (-1., 0., -r, 0.),
                (0., 1., b, 0.), (0., -1., -t, 0.)]
    return np.asarray(side + [(0., 0., -1., -near), (0., 0., 1., far)],
                      dtype=np.float64)


def aabb_intersects_frustum(bounds, cam, margin=0.0):
    """Conservative world AABB vs camera frustum test.

    Reject only if the entire AABB is strictly outside one of the six
    frustum planes. This is a conservative broad phase, not an exact SAT:
    false positives are allowed; a wall covering the view cannot disappear
    simply because none of its corners is inside the view.
    """
    if bounds is None:
        return False
    planes = frustum_planes(cam, margin)
    if planes is None:
        return True
    lo, hi = bounds
    center = (lo + hi) * 0.5
    extent = (hi - lo) * 0.5
    inv = np.asarray(cam["inv"], dtype=np.float64)
    center_cam = inv[:3, :3] @ center + inv[:3, 3]
    normals = planes[:, :3]
    normal_world = normals @ inv[:3, :3]
    support = np.abs(normal_world) @ extent
    signed = normals @ center_cam + planes[:, 3]
    # Scale the round-off allowance by the operands, including large world
    # translations which may cancel in the local-center calculation.
    magnitude = (np.abs(normal_world) @ np.abs(center)
                 + np.abs(normals) @ np.abs(inv[:3, 3])
                 + np.abs(planes[:, 3]) + support)
    pad = 32 * np.finfo(np.float64).eps * np.maximum(1.0, magnitude)
    return bool(np.all(signed + support >= -pad))


def closest_aabb_distance(bounds, position):
    """Euclidean distance to the closest point of a world-space AABB."""
    lo, hi = bounds
    pos = np.asarray(position, dtype=np.float64)
    return float(np.linalg.norm(pos - np.clip(pos, lo, hi)))


def object_camera_sample(bounds, cams, grazing_k=0.0, margin=0.0, outside_min_ppm=0.0):
    """One scalar effective PPM for an object/frame, max-pooled across cameras.

    Keep the historical grazing control as a conservative object-wide upper
    bound (1+k), rather than sampling normals/vertices. No density gradient
    can result. A visible AABB touching the camera's clip distance forces
    the finest tier independently of displacement amplitude/hysteresis.
    """
    best = 0.0
    closest = None
    visible_cameras = []
    near_clip = False
    if bounds is not None:
        boost = 1.0 + max(float(grazing_k), 0.0)
        floor = max(float(outside_min_ppm), 0.0)
        for cam in cams:
            if not aabb_intersects_frustum(bounds, cam, margin):
                best = max(best, floor)
                continue
            visible_cameras.append(cam["name"])
            distance = closest_aabb_distance(bounds, cam["pos"])
            clip = float(cam["clip_start"])
            safe = max(distance, clip)
            closest = safe if closest is None else min(closest, safe)
            near_clip = near_clip or distance <= clip
            ppm = float(cam["pxu"]) if cam["ortho"] else float(cam["pxu"]) / safe
            best = max(best, ppm * boost)
    return {"ppm": best, "visible": bool(visible_cameras),
            "visible_cameras": visible_cameras, "distance_m": closest,
            "near_clip": near_clip}


def uniform_epsilon(tolerance_px, effective_local_ppm, vertex_count):
    """One tolerance in mesh-local units, broadcast only at the Rust API boundary."""
    epsilon = float(target_epsilon(tolerance_px, effective_local_ppm))
    return np.full(vertex_count, epsilon, dtype=np.float32)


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


def tiers_with_hysteresis(dpx_series, thresholds, hysteresis=0.15, max_lod_index=-1, force_lod0=None):
    """Per-frame LOD index with a hysteresis band against flicker.

    The tier only changes once D_px has moved `hysteresis` (fractional) past the threshold it
    would cross: going finer needs dpx >= t*(1+h), going coarser needs dpx < t*(1-h).
    `max_lod_index >= 0` clamps the coarsest allowed tier (`force_min_detail`).
    `force_lod0` marks near-clip frames; those bypass hysteresis and set its state to LOD0.
    """
    out = []
    cur = None
    dpx_series = list(dpx_series)
    force_lod0 = [False] * len(dpx_series) if force_lod0 is None else list(force_lod0)
    if len(force_lod0) != len(dpx_series):
        raise ValueError("force_lod0 must match the sampled timeline")
    for dpx, force in zip(dpx_series, force_lod0):
        if force:
            cur = 0
        elif cur is None:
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
