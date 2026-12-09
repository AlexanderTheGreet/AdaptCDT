"""Scene scanning for Step 0: cameras, timeline sampling, object-level conservative AABB camera analysis."""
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
    ortho = cd.type == "ORTHO"
    # Camera object scaling does not change Blender's optical projection.
    mw = cam_obj.matrix_world
    pos = np.array(mw.translation, dtype=np.float64)
    rotation = np.array(mw.to_quaternion().to_matrix(), dtype=np.float64)
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rotation.T
    inv[:3, 3] = -rotation.T @ pos
    if cd.type in {"PERSP", "ORTHO"}:
        bounds, pxu = sse.frame_bounds([tuple(v) for v in cd.view_frame(scene=scene)],
                                       ortho, rx, ry)
    else:
        # No planar culling for e.g. panoramic cameras. Retain all objects
        # conservatively with an approximate perspective density.
        bounds = None
        pxu = cd.lens * max(rx, ry) / max(cd.sensor_width, 1e-9)
    return {
        "name": cam_obj.name,
        "type": cd.type,
        "inv": inv,
        "pos": pos,
        "ortho": ortho,
        "bounds": bounds,
        "clip_start": float(cd.clip_start),
        "clip_end": float(cd.clip_end),
        "pxu": float(pxu),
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


def object_sample(source_bounds, obj_matrix, cams, grazing_k, margin, outside_min_ppm):
    """One scalar PPM and visibility diagnostic for this object at this frame."""
    world = sse.world_aabb(source_bounds, obj_matrix)
    return sse.object_camera_sample(world, cams, grazing_k, margin, outside_min_ppm)


def fade_distances(cam, height_m, priority, start_px, end_px):
    """(fade_start_m, fade_end_m) for one camera snapshot (world meters)."""
    if cam is None or cam["ortho"]:
        return 1.0e6, 2.0e6  # orthographic: no distance fade
    # Same perspective focal factor as the object-level SSE (world meters).
    f = lambda px: cam["pxu"] * height_m * priority / max(px, 1e-9)
    return f(start_px), f(end_px)
