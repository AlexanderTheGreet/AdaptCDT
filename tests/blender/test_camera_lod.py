"""Headless camera/AABB regression with the actual Generate/QEM path.

blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_camera_lod.py
"""
import os
import sys
import faulthandler
from pathlib import Path
from tempfile import TemporaryDirectory

faulthandler.dump_traceback_later(180, exit=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.environ.get("ADAPTCDT_TEST_SITE"):
    sys.path.insert(0, os.environ["ADAPTCDT_TEST_SITE"])

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
import addon
from addon import generate, scan, sse, gn

addon.register()
sc = bpy.context.scene
st = sc.adaptcdt
sc.render.resolution_x = sc.render.resolution_y = 1000
sc.render.resolution_percentage = 100
sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
st.remesh_engine = "QEM"
st.use_timeline = False
st.camera_mode = "ACTIVE"
st.frustum_margin = 0.0
st.grazing_k = 0.0
st.outside_min_ppm = 0.0
st.generate_normal_maps = False
st.blur_sigma_px = 0.0


def camera(name, position):
    data = bpy.data.cameras.new(name)
    data.lens = data.sensor_width = 36.0
    data.sensor_fit = "HORIZONTAL"
    data.clip_start = 0.125
    data.clip_end = 200.0
    obj = bpy.data.objects.new(name, data)
    sc.collection.objects.link(obj)
    obj.location = position
    return obj


def wall(name, x, image):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-8,-8,0),(8,-8,0),(8,8,0),(-8,8,0)], [], [(0,1,2,3)])
    mesh.materials.append(bpy.data.materials.new(name + "_mat"))
    mesh.uv_layers.new(name="UVMap").uv.foreach_set(
        "vector", np.array([0,0,1,0,1,1,0,1],np.float32))
    mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    sc.collection.objects.link(obj)
    obj.location.x = x
    obj.adaptcdt.disp_image = image
    obj.adaptcdt.disp_height_m = 0.1
    return obj


def image(directory):
    n = 24
    heights = np.ones((n,n),np.float32)
    heights[:,7:9] = 0.0
    rgba = np.ones((n,n,4),np.float32)
    rgba[...,:3] = heights[...,None]
    im = bpy.data.images.new("Camera_groove",n,n,alpha=False,float_buffer=True,is_data=True)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(Path(directory)/"camera_groove.exr")
    im.file_format = "OPEN_EXR"
    im.save()
    im.reload()
    assert np.allclose(generate.image_to_array(im),heights)
    return im


def select(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.context.view_layer.update()


def bounds(obj):
    pts = np.array([tuple(v.co) for v in obj.data.vertices],np.float64)
    return sse.local_aabb(pts)


def no_corner_visible(obj, cam):
    for v in obj.data.vertices:
        p = world_to_camera_view(sc,cam,obj.matrix_world @ v.co)
        assert not (0 <= p.x <= 1 and 0 <= p.y <= 1 and cam.data.clip_start <= p.z <= cam.data.clip_end)


def run(directory):
    im = image(directory)
    a = camera("Primary",(0,0,0.25))
    b = camera("Secondary",(48,0,0.25))
    sc.camera = a
    near = wall("Large_wall",0,im)
    outside = wall("Outside_wall",48,im)
    select(near,outside)
    no_corner_visible(near,a)
    no_corner_visible(outside,a)

    # Spy on the public Rust call, without replacing the real native engine.
    # This proves the outgoing vertex_epsilon buffer has exactly one value.
    native = generate.core()
    seen = []
    class Spy:
        Params = native.Params
        @staticmethod
        def process_mesh(**kwargs):
            e = kwargs["vert_epsilon"]
            assert e.dtype == np.float32 and len(e) == len(kwargs["positions"])
            assert len(e) > 0 and np.all(e == e[0])
            seen.append(float(e[0]))
            return native.process_mesh(**kwargs)

    original_core = generate.core
    generate.core = lambda: Spy()
    try:
        reports = generate.generate(bpy.context,list(bpy.context.selected_objects))
    finally:
        generate.core = original_core
    by_object = {r["objects"][0]:r for r in reports}
    hit = by_object[near.name]
    miss = by_object[outside.name]
    print("AABB VISIBLE REPORT",hit,flush=True)
    print("AABB OUTSIDE REPORT",miss,flush=True)
    assert hit["camera_analysis"][near.name][0]["visible"]
    assert hit["camera_analysis"][near.name][0]["distance_m"] == 0.25
    assert np.isclose(hit["camera_analysis"][near.name][0]["ppm"],4000.)
    assert hit["tiers_present"] == [0] and hit["skip_reason"] is None
    stats = hit["engine_stats"][0]
    assert stats["engine"] == "qem" and not stats["fallback_unrefined"]
    assert stats["qem_tiles_built"] == 1 and stats["tris_out"] > 2
    assert len(near.data.polygons) == stats["tris_out"]
    assert len(seen) == 1 and np.isclose(seen[0],0.000125)
    assert seen[0] == hit["epsilon_local_by_tier"][0] == stats["qem_epsilon_m"]
    assert not miss["camera_analysis"][outside.name][0]["visible"]
    assert miss["camera_analysis"][outside.name][0]["ppm"] == 0.0
    assert miss["tiers_present"] == [3] and miss["engine_stats"] == {}
    assert miss["skip_reason"] and len(outside.data.polygons) == 1
    generate.restore(bpy,[near,outside])
    assert len(near.data.polygons) == len(outside.data.polygons) == 1
    assert near.modifiers.get(gn.MODIFIER_NAME) is None

    # Actual Blender camera snapshots: max-pooling across active/selected/all,
    # including a second camera seeing only the off-screen control.
    select(near,outside,a,b)
    for mode in ("ACTIVE","SELECTED","ALL"):
        snap = scan.snapshot_scene(sc,[sc.frame_current],[near,outside],mode)[0]
        aa = scan.object_sample(bounds(near),snap["mats"][near.name],snap["cams"],0,0,0)
        bb = scan.object_sample(bounds(outside),snap["mats"][outside.name],snap["cams"],0,0,0)
        assert aa["visible"] and np.isclose(aa["ppm"],4000.)
        assert bb["visible"] == (mode != "ACTIVE")
        if mode != "ACTIVE":
            assert b.name in bb["visible_cameras"] and np.isclose(bb["ppm"],4000.)

    # Verify perspective projection with lens shift, and orthographic bounds
    # using the actual Blender view frame rather than a synthetic camera.
    a.data.shift_x = 0.25
    a.data.shift_y = -0.125
    sc.render.resolution_x = 1600
    sc.render.resolution_y = 900
    bpy.context.view_layer.update()
    for kind in ("PERSP","ORTHO"):
        a.data.type = kind
        a.data.ortho_scale = 2.
        cam = scan._cam_snapshot(sc,a)
        for x,y,z in ((0.,0.,-2.),(4.,0.,-2.),(-4.,0.,-2.),(0.,3.,-2.),(0.,-3.,-2.)):
            p = Vector((x,y,z))
            ndc = world_to_camera_view(sc,a,p)
            expected = 0 <= ndc.x <= 1 and 0 <= ndc.y <= 1 and a.data.clip_start <= ndc.z <= a.data.clip_end
            point = np.array(tuple(p),np.float64)
            assert sse.aabb_intersects_frustum((point,point),cam) == expected
        if kind == "ORTHO":
            assert scan.fade_distances(cam,0.1,1.0,3.0,1.0) == (1e6,2e6)
        else:
            start,end = scan.fade_distances(cam,0.1,1.0,3.0,1.0)
            assert np.isclose(cam["pxu"]*0.1/start,3.0)
            assert np.isclose(cam["pxu"]*0.1/end,1.0)

    # Active camera markers still change the sampled camera, and the original
    # frame is restored. The object visible in one camera is hidden in the other.
    a.data.type = "PERSP"
    a.data.shift_x = a.data.shift_y = 0.
    sc.render.resolution_x = sc.render.resolution_y = 1000
    sc.frame_start,sc.frame_end = 1,11
    sc.timeline_markers.clear()
    sc.timeline_markers.new("first",frame=1).camera = a
    sc.timeline_markers.new("second",frame=11).camera = b
    sc.frame_set(5)
    frames = scan.frame_list(sc,True,10)
    snaps = scan.snapshot_scene(sc,frames,[near,outside],"ACTIVE")
    assert sc.frame_current == 5
    assert [s["active"]["name"] for s in snaps] == [a.name,b.name]
    vis = [scan.object_sample(bounds(near),s["mats"][near.name],s["cams"],0,0,0) for s in snaps]
    assert [s["visible"] for s in vis] == [True,False]
    tiers = sse.tiers_with_hysteresis([s["ppm"]*0.1 for s in vis],[12.,4.,1.5])
    assert tiers == [0,3]
    print("RESULT CAMERA LOD ALL PASSED",flush=True)


with TemporaryDirectory(prefix="adaptcdt_camera_") as directory:
    run(directory)
faulthandler.cancel_dump_traceback_later()
