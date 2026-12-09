"""Scene scanning for Step 0: cameras, timeline sampling, per-vertex effective PPM."""
from __future__ import annotations

import numpy as np

from . import sse


def frame_list(scene, use_timeline: bool, step: int):
    if not use_timeline:
        return [scene.frame_current]
    frames = list(range(scene.frame_start, scene.frame_end + 1, max(1, step)))
    if frames[-1] != scene.frame_end:
        frames.append(scene.frame_end)
    return frames


def _cam_snapshot(scene, cam_obj):
    cd = cam_obj.data
    r = scene.render
    rx = r.resolution_x * r.resolution_percentage / 100.0
    ry = r.resolution_y * r.resolution_percentage / 100.0
    fit = cd.sensor_fit
    if fit == "VERTICAL":
        dim_px, sensor_mm = ry, cd.sensor_height
    elif fit == "HORIZONTAL" or rx >= ry:
        dim_px, sensor_mm = rx, cd.sensor_width
    else:  # AUTO, portrait: sensor width spans the larger (vertical) dimension
        dim_px, sensor_mm = ry, cd.sensor_width
    ortho = cd.type == "ORTHO"
    mw = np.array(cam_obj.matrix_world, dtype=np.float64)
    return {
        "name": cam_obj.name,
        "inv": np.linalg.inv(mw),
        "pos": mw[:3, 3].copy(),
        "forward": -mw[:3, 2] / max(np.linalg.norm(mw[:3, 2]), 1e-12),
        "rx": rx, "ry": ry,
        "ortho": ortho,
        # pixels per unit at unit distance (perspective) or pixels per unit (orthographic)
        "pxu": (dim_px / cd.ortho_scale) if ortho else cd.lens * dim_px / sensor_mm,
        "lens": cd.lens, "dim_px": dim_px, "sensor_mm": sensor_mm,
        "shift_px": (cd.shift_x * max(rx, ry), cd.shift_y * max(rx, ry)),
    }


def snapshot_scene(scene, frames, objects, camera_mode, view_layer=None):
    """Step through `frames` and record camera + object matrices (no rendering).
    Restores the original current frame."""
    original = scene.frame_current
    out = []
    try:
        for f in frames:
            scene.frame_set(f)
            if camera_mode == "ACTIVE":
                cams = [scene.camera] if scene.camera else []
            elif camera_mode == "SELECTED":
                cams = [o for o in scene.objects if o.type == "CAMERA" and o.select_get()]
            else:
                cams = [o for o in scene.objects if o.type == "CAMERA"]
            out.append({
                "frame": f,
                "cams": [_cam_snapshot(scene, c) for c in cams],
                "active": _cam_snapshot(scene, scene.camera) if scene.camera else None,
                "mats": {o.name: np.array(o.matrix_world, dtype=np.float64) for o in objects},
            })
    finally:
        scene.frame_set(original)
    return out


def effective_ppm(local_pts, local_normals, obj_matrix, cams, grazing_k, margin, outside_min_ppm):
    """Max-pooled (over `cams`) per-vertex  PPM * W_angle   (priority applied by the caller)."""
    n = len(local_pts)
    best = np.zeros(n, np.float64)
    if n == 0:
        return best
    m3 = obj_matrix[:3, :3]
    world = local_pts.astype(np.float64) @ m3.T + obj_matrix[:3, 3]
    nmat = np.linalg.inv(m3).T
    wn = local_normals.astype(np.float64) @ nmat.T
    ln = np.linalg.norm(wn, axis=1, keepdims=True)
    wn = wn / np.maximum(ln, 1e-12)
    floor = max(outside_min_ppm, 0.0)
    for c in cams:
        loc = world @ c["inv"][:3, :3].T + c["inv"][:3, 3]
        depth = -loc[:, 2]
        if c["ortho"]:
            ppm = np.full(n, c["pxu"])
            vdir = np.tile(-c["forward"], (n, 1))
            inside_depth = depth > 0.0
            px = loc[:, 0] * c["pxu"]
            py = loc[:, 1] * c["pxu"]
        else:
            safe = np.maximum(depth, 1e-9)
            ppm = sse.ppm_perspective(c["lens"], c["sensor_mm"], c["dim_px"], safe)
            vv = c["pos"] - world
            vdir = vv / np.maximum(np.linalg.norm(vv, axis=1, keepdims=True), 1e-12)
            inside_depth = depth > 1e-6
            px = loc[:, 0] / safe * c["pxu"]
            py = loc[:, 1] / safe * c["pxu"]
        px = px - c["shift_px"][0]
        py = py - c["shift_px"][1]
        inside = inside_depth & (np.abs(px) <= c["rx"] * 0.5 * (1.0 + margin)) \
            & (np.abs(py) <= c["ry"] * 0.5 * (1.0 + margin))
        w = sse.grazing_weight(wn, vdir, grazing_k)
        eff = np.where(inside, ppm * w, floor)
        best = np.maximum(best, eff)
    return best


def fade_distances(cam, height_m, priority, start_px, end_px):
    """(fade_start_m, fade_end_m) for one camera snapshot (world meters)."""
    if cam is None or cam["ortho"]:
        return 1.0e6, 2.0e6  # orthographic: no distance fade
    f = lambda px: sse.fade_distance(cam["lens"], cam["dim_px"], height_m, cam["sensor_mm"], px, priority)
    return f(start_px), f(end_px)
