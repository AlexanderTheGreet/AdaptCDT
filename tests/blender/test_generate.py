"""Headless Blender integration test: blender --factory-startup -b --python tests/blender/test_generate.py"""
import sys, os, traceback, faulthandler, functools, builtins, tempfile
from pathlib import Path
faulthandler.dump_traceback_later(60, exit=True)
print = functools.partial(builtins.print, flush=True)
import numpy as np
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.environ.get("ADAPTCDT_TEST_SITE"):
    sys.path.insert(0, os.environ["ADAPTCDT_TEST_SITE"])
_tmp = tempfile.TemporaryDirectory(prefix="adaptcdt_legacy_")
import addon
addon.register()
from addon import generate, gn, mesh_io

def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        global failed
        failed = True
failed = False

def groove_image():
    n = 64
    x = (np.arange(n) / n)[None, :].repeat(n, 0)
    h = np.where(np.abs(x - 0.5) < 0.04, 0.0, 1.0).astype(np.float32)
    img = bpy.data.images.new("groove", n, n, alpha=False, float_buffer=True, is_data=True)
    rgba = np.ones((n, n, 4), np.float32); rgba[..., :3] = h[..., None]
    img.colorspace_settings.name = "Non-Color"; img.pixels.foreach_set(rgba.ravel()); img.filepath_raw = str(Path(_tmp.name) / "groove.exr"); img.file_format = "OPEN_EXR"; img.save(); img.reload()
    chk = np.empty(n*n*4, np.float32); img.pixels.foreach_get(chk); print("IMG readback max", chk.max())
    return img

def make_plane(name, loc):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)], [], [(0,1,2,3)])
    uv = me.uv_layers.new(name="UVMap")
    uv.uv.foreach_set("vector", np.array([0,0, 1,0, 1,1, 0,1], np.float32))
    mat = bpy.data.materials.new("mat_" + name); me.materials.append(mat)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    return ob

def setup_cam(loc, rot):
    cd = bpy.data.cameras.new("cam"); cd.lens = 50
    co = bpy.data.objects.new("cam", cd); bpy.context.scene.collection.objects.link(co)
    co.location = loc; co.rotation_euler = rot
    bpy.context.scene.camera = co
    return co

try:
    sc = bpy.context.scene
    sc.adaptcdt.remesh_engine = "CDT"
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    img = groove_image()
    plane = make_plane("Wall", (0, 0, 0))
    cam = setup_cam((0, -3, 1.5), (1.2, 0, 0))
    plane.adaptcdt.disp_image = img
    plane.adaptcdt.disp_height_m = 0.05
    sc.adaptcdt.use_timeline = False
    sc.adaptcdt.mask_falloff_m = 0.05
    bpy.ops.object.select_all(action="DESELECT"); plane.select_set(True)
    bpy.context.view_layer.objects.active = plane

    print("PRE", img.name, img.source, img.filepath_raw, plane.adaptcdt.disp_image == img, generate.image_to_array(img).max(), generate.image_to_array(plane.adaptcdt.disp_image).max())
    reps = generate.generate(bpy.context, [plane])
    print("REPORT", reps)
    me = plane.data
    check(len(me.polygons) > 2, f"mesh refined in place ({len(me.polygons)} tris)")
    check(plane.adaptcdt.source_mesh is not None and len(plane.adaptcdt.source_mesh.polygons) == 1, "SOURCE backup intact (1 quad)")
    check(plane.adaptcdt.source_mesh.use_fake_user, "SOURCE has fake user")
    check(mesh_io.MASK_ATTR in me.attributes, "disp_mask attribute present")
    check(len(me.materials) == 1, "material slot preserved")
    check(plane.modifiers.get(gn.MODIFIER_NAME) is not None, "GN modifier added")
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
    check(np.allclose(co.reshape(-1, 3)[:, 2], 0), "stored geometry is planar")

    dg = bpy.context.evaluated_depsgraph_get()
    ev = plane.evaluated_get(dg); em = ev.to_mesh()
    z = np.empty(len(em.vertices) * 3, np.float32); em.vertices.foreach_get("co", z); z = z.reshape(-1, 3)[:, 2]
    print("EVAL z range", z.min(), z.max(), "verts", len(em.vertices))
    check(z.max() - z.min() > 0.01, "geometry nodes displace the surface")
    check("disp_fade" in em.attributes, "disp_fade stored for the shader")
    fade = np.empty(len(em.vertices), np.float32); em.attributes["disp_fade"].data.foreach_get("value", fade)
    check(fade.max() <= 1.0 and fade.min() >= 0.0, f"fade in range ({fade.min():.2f}..{fade.max():.2f})")
    # edge verts (mask 0) must stay at z == 0 => watertight borders
    xy = np.empty(len(em.vertices) * 3, np.float32); em.vertices.foreach_get("co", xy); xy = xy.reshape(-1, 3)
    edge = (np.abs(np.abs(xy[:, 0]) - 1) < 1e-4) | (np.abs(np.abs(xy[:, 1]) - 1) < 1e-4)
    check(np.allclose(xy[edge, 2], 0, atol=1e-6), "locked border vertices not displaced")
    ev.to_mesh_clear()
    check(bpy.data.images.get("groove_FullN") is not None and bpy.data.images.get("groove_ResidualN") is not None, "normal map images generated")
    check(bpy.data.node_groups.get("AdaptCDT_Normal_Blend") is not None, "shader blend group created")

    # re-run is idempotent and non-destructive
    n_before = len(me.polygons)
    generate.generate(bpy.context, [plane])
    check(len(plane.data.polygons) == n_before and len(plane.adaptcdt.source_mesh.polygons) == 1, "re-run recomputes from SOURCE")

    # animated camera (dolly away) + LOD slots + fade
    sc.frame_start, sc.frame_end = 1, 60
    cam.location = (0, -3, 1.5); cam.keyframe_insert("location", frame=1)
    cam.location = (0, -120, 1.5); cam.keyframe_insert("location", frame=60)
    sc.adaptcdt.use_timeline = True; sc.adaptcdt.frame_step = 5
    generate.generate(bpy.context, [plane])
    mod = plane.modifiers[gn.MODIFIER_NAME]
    ids = gn.socket_ids(mod.node_group)
    ad = plane.animation_data
    check(ad is not None and ad.action is not None, "animation data created for LOD slots / fade")
    from addon import anim
    coll = anim._fcurve_collection(plane)
    paths = [fc.data_path for fc in coll]
    print("FCURVES", paths)
    check(any(ids["LOD_Slot"] in p for p in paths), "LOD slot keyed (animated tiers)")
    check(any(gn.MODIFIER_NAME in p and ids["Fade_Start"] in p for p in paths) or not any(ids["Fade_Start"] in p for p in paths), "fade consistent")
    helpers = [o.name for o in bpy.data.objects if o.name.startswith("Wall_LOD")]
    print("HELPERS", helpers, "tris", [len(m.polygons) for m in bpy.data.meshes])
    check(len(helpers) >= 1, "helper LOD objects created")
    sc.frame_set(60)
    ev = plane.evaluated_get(bpy.context.evaluated_depsgraph_get()); em = ev.to_mesh()
    z = np.empty(len(em.vertices) * 3, np.float32); em.vertices.foreach_get("co", z); z = z.reshape(-1, 3)[:, 2]
    check(np.abs(z).max() < 1e-4, f"displacement fully faded at distance (max |z| = {np.abs(z).max():.2e})")
    ev.to_mesh_clear()
    sc.frame_set(1)
    ev = plane.evaluated_get(bpy.context.evaluated_depsgraph_get()); em = ev.to_mesh()
    z = np.empty(len(em.vertices) * 3, np.float32); em.vertices.foreach_get("co", z); z = z.reshape(-1, 3)[:, 2]
    check(np.abs(z).max() > 0.01, f"displacement present when close (max |z| = {np.abs(z).max():.3f})")
    ev.to_mesh_clear()

    # restore
    generate.restore(bpy, [plane])
    check(len(plane.data.polygons) == 1 and not plane.modifiers and plane.adaptcdt.source_mesh is None, "restore brings back the original quad")
except Exception:
    traceback.print_exc(); failed = True
print("RESULT", "FAILED" if failed else "ALL PASSED")
faulthandler.cancel_dump_traceback_later()
if failed:
    raise RuntimeError("legacy Blender integration test failed")
_tmp.cleanup()




