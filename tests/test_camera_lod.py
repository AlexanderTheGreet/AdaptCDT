"""Pure NumPy regression tests for object-level Step 0, without importing bpy."""
import importlib.util
import pathlib

import numpy as np

_path = pathlib.Path(__file__).resolve().parents[1] / "addon" / "sse.py"
_spec = importlib.util.spec_from_file_location("adaptcdt_camera_sse", _path)
sse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sse)


def camera(name="camera", pos=(0., 0., 0.), ortho=False, frame=(-0.5, 0.5, -0.5, 0.5),
           near=0.125, far=100.0, pxu=1000.0, rotation=None):
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    inv = np.eye(4)
    inv[:3, :3] = rotation.T
    inv[:3, 3] = -rotation.T @ pos
    return {"name": name, "pos": pos, "inv": inv, "ortho": ortho,
            "bounds": frame, "clip_start": near, "clip_end": far, "pxu": pxu}


def box(lo, hi):
    return np.array(lo, dtype=np.float64), np.array(hi, dtype=np.float64)


def corners(bounds):
    lo, hi = bounds
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def old_corner_visibility(bounds, cam):
    p = corners(bounds) @ cam["inv"][:3, :3].T + cam["inv"][:3, 3]
    planes = sse.frustum_planes(cam)
    return np.all(p @ planes[:, :3].T + planes[:, 3] >= 0.0, axis=1)


def test_large_wall_visible_without_any_visible_corner_and_outside_control():
    cam = camera()
    wall = box((-8., -8., -0.25), (8., 8., -0.25))
    outside = box((40., -8., -0.25), (56., 8., -0.25))
    assert not old_corner_visibility(wall, cam).any()
    assert not old_corner_visibility(outside, cam).any()
    assert sse.aabb_intersects_frustum(wall, cam)
    assert not sse.aabb_intersects_frustum(outside, cam)
    visible = sse.object_camera_sample(wall, [cam])
    hidden = sse.object_camera_sample(outside, [cam])
    assert visible["visible"] and visible["distance_m"] == 0.25
    assert visible["ppm"] == 4000.0 and visible["visible_cameras"] == ["camera"]
    assert sse.tier_from_dpx(visible["ppm"] * 0.1, [12., 4., 1.5]) == 0
    assert not hidden["visible"] and hidden["ppm"] == 0.0 and hidden["distance_m"] is None
    assert sse.tier_from_dpx(hidden["ppm"] * 0.1, [12., 4., 1.5]) == 3


def test_camera_inside_box_and_near_clip_override_hysteresis():
    cam = camera()
    enclosing = box((-2., -2., -1.), (2., 2., 1.))
    assert not old_corner_visibility(enclosing, cam).any()
    s = sse.object_camera_sample(enclosing, [cam])
    assert s["visible"] and s["near_clip"]
    assert s["distance_m"] == cam["clip_start"]
    assert s["ppm"] == cam["pxu"] / cam["clip_start"]
    # Near-clip frames force LOD0 even for tiny projected displacement and
    # after a preceding Base frame. The subsequent hysteresis state is LOD0.
    assert sse.tiers_with_hysteresis([0.1, 0.1, 11., 0.1], [12., 4., 1.5],
                                     force_lod0=[False, True, False, False]) == [3, 0, 0, 3]
    assert not sse.aabb_intersects_frustum(box((-1., -1., 0.1), (1., 1., 2.)), cam)
    assert not sse.aabb_intersects_frustum(box((-1., -1., -120.), (1., 1., -110.)), cam)
    assert not sse.aabb_intersects_frustum(box((-1., -1., -0.05), (1., 1., -0.01)), cam)
    # Touching the near plane is inclusive.
    assert sse.aabb_intersects_frustum(box((-1., -1., -0.125), (1., 1., -0.125)), cam)


def test_offscreen_floor_and_multi_camera_max_pooling():
    wall = box((-1., -1., -5.), (1., 1., -5.))
    a = camera("A", pxu=1000.)
    b = camera("B", pos=(0., 0., -3.), pxu=1000.)
    c = camera("C", pos=(100., 0., 0.))
    sample = sse.object_camera_sample(wall, [a, b, c], grazing_k=0.5, outside_min_ppm=20.)
    assert sample["visible_cameras"] == ["A", "B"]
    assert sample["distance_m"] == 2.0
    assert sample["ppm"] == 750.0
    outside = sse.object_camera_sample(wall, [c], outside_min_ppm=20.)
    assert not outside["visible"] and outside["ppm"] == 20.0
    assert sse.object_camera_sample(wall, [], outside_min_ppm=20.)["ppm"] == 0.0


def test_shifted_perspective_and_orthographic_planes_and_margin():
    shifted = camera(frame=(0.2, 0.8, -0.5, 0.5))
    center = box((-0.01, -0.01, -1.), (0.01, 0.01, -1.))
    right = box((0.3, -0.1, -1.), (0.4, 0.1, -1.))
    assert not sse.aabb_intersects_frustum(center, shifted)
    assert sse.aabb_intersects_frustum(right, shifted)
    assert sse.aabb_intersects_frustum(center, shifted, margin=1.0)
    ortho = camera(ortho=True, frame=(1., 3., -2., 2.), pxu=500.)
    near = box((1.5, -1., -1.), (2.5, 1., -1.))
    far = box((1.5, -1., -90.), (2.5, 1., -90.))
    assert sse.object_camera_sample(near, [ortho])["ppm"] == 500.0
    assert sse.object_camera_sample(far, [ortho])["ppm"] == 500.0
    assert not sse.aabb_intersects_frustum(center, ortho)


def test_rotated_camera_and_transformed_source_aabb():
    # Camera points along -X instead of -Z.
    rot = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    cam = camera(pos=(5., 0., 0.), rotation=rot)
    local = box((-1., -2., -0.5), (1., 2., 0.5))
    matrix = np.array([[0., -2., 0.5, 0.],
                       [1., 0., 0., 0.],
                       [0., 0., -3., 0.],
                       [0., 0., 0., 1.]])
    bounds = sse.world_aabb(local, matrix)
    transformed = corners(local) @ matrix[:3, :3].T + matrix[:3, 3]
    assert np.allclose(bounds[0], transformed.min(axis=0))
    assert np.allclose(bounds[1], transformed.max(axis=0))
    assert sse.aabb_intersects_frustum(bounds, cam)
    assert sse.closest_aabb_distance(bounds, cam["pos"]) == 0.75
    matrix[0, 3] = 20.
    assert not sse.aabb_intersects_frustum(sse.world_aabb(local, matrix), cam)


def test_actual_frame_bounds_and_uniform_epsilon():
    # Lens shift is encoded in the frame coordinates. Divide by depth for
    # perspective, retain lengths for orthographic; aspect enters both.
    frame = [[-0.8, -0.5, -2.], [1.2, -0.5, -2.],
             [1.2, 0.5, -2.], [-0.8, 0.5, -2.]]
    bounds, pxu = sse.frame_bounds(frame, False, 1200., 600.)
    assert np.allclose(bounds, (-0.4, 0.6, -0.25, 0.25))
    assert pxu == 1200.
    bounds, pxu = sse.frame_bounds(frame, True, 1200., 600.)
    assert np.allclose(bounds, (-0.8, 1.2, -0.5, 0.5))
    assert pxu == 600.
    for n in (1, 4, 10000):
        eps = sse.uniform_epsilon(0.5, 4000., n)
        assert eps.shape == (n,) and eps.dtype == np.float32
        assert np.all(eps == np.float32(0.000125))
    assert np.all(sse.uniform_epsilon(0.5, 0.0, 4) == sse.HUGE_EPS_M)


def test_unsupported_projection_is_conservative_not_culled():
    pano = camera(frame=None)
    bounds = box((-1., -1., 4.), (1., 1., 5.))
    s = sse.object_camera_sample(bounds, [pano])
    assert s["visible"] and s["ppm"] > 0.0
