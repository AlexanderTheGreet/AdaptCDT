"""Headless end-to-end QEM milestone. Use a freshly built native wheel.

blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate_qem.py

Optional ADAPTCDT_TEST_SITE: directory containing the installed native wheel.
All geometry passes through addon.generate.generate, the same path used by
the Generate operator. A legacy or Base-only path is a hard test failure.
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter, defaultdict
import faulthandler

faulthandler.dump_traceback_later(180, exit=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if os.environ.get("ADAPTCDT_TEST_SITE"):
    sys.path.insert(0, os.environ["ADAPTCDT_TEST_SITE"])
import bpy
import numpy as np
import addon
from addon import generate, gn

addon.register()
sc = bpy.context.scene
st = sc.adaptcdt
st.remesh_engine = "QEM"
st.use_timeline = False
st.grazing_k = 0.0
st.blur_sigma_px = 0.0
st.min_edge_len_m = 0.005
st.mask_falloff_m = 0.02
sc.render.resolution_x = sc.render.resolution_y = 1000
sc.render.resolution_percentage = 100

cd = bpy.data.cameras.new("QEM_camera")
cd.lens = cd.sensor_width = 36.0
cd.sensor_fit = "HORIZONTAL"
cam = bpy.data.objects.new("QEM_camera", cd)
sc.collection.objects.link(cam)
sc.camera = cam


def groove_image(directory):
    n = 24
    h = np.ones((n, n), dtype=np.float32)
    h[:, 7:9] = 0.0
    im = bpy.data.images.new("QEM_groove", n, n, alpha=False, float_buffer=True, is_data=True)
    rgba = np.ones((n, n, 4), dtype=np.float32)
    rgba[..., :3] = h[..., None]
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = str(Path(directory) / "groove.exr")
    im.file_format = "OPEN_EXR"
    im.save()
    im.reload()
    assert np.allclose(generate.image_to_array(im), h)
    return im


def make_mesh(name, quads, image):
    verts, faces, loops, mat_ids = [], [], [], []
    for x0, x1, y0, y1, du, dv, mat in quads:
        start = len(verts)
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            verts.append((x, y, 0.0))
            loops.append((x + du, y + dv))
        faces.append(tuple(range(start, start+4)))
        mat_ids.append(mat)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    for i in range(max(mat_ids)+1):
        mesh.materials.append(bpy.data.materials.new(name + "_mat" + str(i)))
    mesh.polygons.foreach_set("material_index", np.array(mat_ids, dtype=np.int32))
    layer = mesh.uv_layers.new(name="UVMap")
    layer.uv.foreach_set("vector", np.array(loops, dtype=np.float32).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    sc.collection.objects.link(obj)
    obj.adaptcdt.disp_image = image
    obj.adaptcdt.disp_height_m = 0.1
    return obj


def select(obj, x, y):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    cam.location = (x, y, 4.0)
    bpy.context.view_layer.update()


def generate_qem(obj, region_count):
    report = generate.generate(bpy.context, list(bpy.context.selected_objects))[0]
    print("QEM REPORT", obj.name, report, flush=True)
    assert report["objects"] == [obj.name]
    assert report["engine_requested"] == "qem"
    assert report["skip_reason"] is None
    assert report["engine_stats"], "Base-only is not an end-to-end QEM pass"
    for stats in report["engine_stats"].values():
        assert stats["engine"] == "qem"
        assert not stats["fallback_unrefined"]
        assert stats["qem_regions"] == region_count
        assert stats["qem_tiles_built"] == 1
        assert stats["qem_stamps"] >= region_count
    return report


def coords(mesh):
    a = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def rectangle_edge(a, b, x0, x1, y0, y1):
    return any(abs(a[k]-v) < 1e-6 and abs(b[k]-v) < 1e-6
               for k, v in ((0, x0), (0, x1), (1, y0), (1, y1)))


def validate_mesh(obj, area, external):
    mesh = obj.data
    p = coords(mesh)
    assert np.all(p[:, 2] == 0.0)
    assert "disp_mask" in mesh.attributes
    mask = np.empty(len(p), np.float32)
    mesh.attributes["disp_mask"].data.foreach_get("value", mask)
    assert np.all((mask >= 0.0) & (mask <= 1.0))
    counts = Counter()
    directions = Counter()
    actual_area = 0.0
    for f in mesh.polygons:
        ids = tuple(f.vertices)
        assert len(ids) == 3 and len(set(ids)) == 3
        a, b, c = p[list(ids)].astype(np.float64)
        z = np.cross(b-a, c-a)[2]
        assert z > 0.0
        actual_area += z/2
        for i, a in enumerate(ids):
            b = ids[(i+1)%3]
            e = tuple(sorted((a,b)))
            counts[e] += 1
            directions[e] += 1 if a < b else -1
    assert abs(actual_area-area) < 1e-5, (actual_area, area)
    for (a, b), n in counts.items():
        assert ((n == 2 and directions[(a,b)] == 0)
                or (n == 1 and external(p[a],p[b]))), (a,b,n,p[a],p[b])
        if n == 1:
            assert mask[a] == mask[b] == 0.0
    return p, mask


def eval_gn(obj, expect_disp):
    assert obj.modifiers.get(gn.MODIFIER_NAME) is not None
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    try:
        p = coords(mesh)
        assert "disp_fade" in mesh.attributes
        fade = np.empty(len(p), np.float32)
        mesh.attributes["disp_fade"].data.foreach_get("value", fade)
        assert np.all((fade >= 0.0) & (fade <= 1.0))
        if expect_disp:
            assert np.ptp(p[:, 2]) > 0.01, np.ptp(p[:, 2])
            mask = np.empty(len(p), np.float32)
            mesh.attributes["disp_mask"].data.foreach_get("value", mask)
            assert np.allclose(p[mask == 0.0, 2], 0.0, atol=1e-6)
        else:
            assert np.max(np.abs(p[:, 2])) < 1e-5
    finally:
        ev.to_mesh_clear()


def restore(obj, original_polys, original_pos):
    generate.restore(bpy, [obj])
    assert len(obj.data.polygons) == original_polys
    assert np.array_equal(coords(obj.data), original_pos)
    assert obj.adaptcdt.source_mesh is None
    assert obj.modifiers.get(gn.MODIFIER_NAME) is None


def main(directory):
    image = groove_image(directory)
    obj = make_mesh("QEM_Plane", [(0,1,0,1,0,0,0)], image)
    original_mesh = obj.data
    original_pos = coords(obj.data)
    select(obj, 0.5, 0.5)
    rep = generate_qem(obj, 1)
    assert obj.data == original_mesh
    assert obj.adaptcdt.source_mesh.use_fake_user
    assert len(obj.adaptcdt.source_mesh.polygons) == 1
    s = rep["engine_stats"][0]
    assert 2 < s["qem_tile_triangles"] < 2*24*24
    p, mask = validate_mesh(obj, 1.0, lambda a,b: rectangle_edge(a,b,0,1,0,1))
    heights = generate.image_to_array(image)
    # Interior vertices must sample both the narrow crevice and its plateau.
    from_uv = p[mask > 0.99, :2]
    assert len(from_uv) > 0
    u = np.floor((from_uv[:, 0] % 1.0)*24).astype(int).clip(0,23)
    assert (heights[0, u] < 0.1).any() and (heights[0, u] > 0.9).any()
    eval_gn(obj, True)
    assert bpy.data.images.get(image.name + "_FullN") is not None
    assert bpy.data.images.get(image.name + "_ResidualN") is not None
    n = len(obj.data.polygons)
    generate_qem(obj, 1)
    assert len(obj.data.polygons) == n
    assert len(obj.adaptcdt.source_mesh.polygons) == 1

    # Existing camera/timeline LOD and native fade also remain connected.
    sc.frame_start, sc.frame_end = 1, 31
    sc.frame_set(1)
    cam.location = (0.5,0.5,4.0)
    cam.keyframe_insert("location", frame=1)
    cam.location = (0.5,0.5,150.0)
    cam.keyframe_insert("location", frame=31)
    sc.frame_set(1)
    st.use_timeline = True
    st.frame_step = 5
    rep = generate_qem(obj, 1)
    assert len(rep["tiers_present"]) > 1
    assert obj.animation_data is not None
    sc.frame_set(31)
    eval_gn(obj, False)
    sc.frame_set(1)
    eval_gn(obj, True)
    restore(obj, 1, original_pos)
    cam.animation_data_clear()
    st.use_timeline = False

    seam = make_mesh("QEM_Seam", [(-1,0,0,1,0.234375,0.109375,0),
                     (0,1,0,1,0.609375,0.421875,1)], image)
    original_pos = coords(seam.data)
    select(seam, 0, 0.5)
    rep = generate_qem(seam, 2)
    s = rep["engine_stats"][0]
    assert s["qem_shared_edges"] == 1 and s["qem_inserted_boundary_samples"] > 0
    p, mask = validate_mesh(seam, 2.0, lambda a,b: rectangle_edge(a,b,-1,1,0,1))
    uv = np.empty(len(seam.data.loops)*2,np.float32)
    seam.data.uv_layers["UVMap"].uv.foreach_get("vector",uv)
    uv = uv.reshape(-1,2)
    shared = defaultdict(dict)
    for f in seam.data.polygons:
        for i in f.loop_indices:
            v = seam.data.loops[i].vertex_index
            if p[v,0] == 0.0:
                assert mask[v] == 0.0
                shared[v][f.material_index] = uv[i].copy()
    assert len(shared) > 2
    for charts in shared.values():
        assert set(charts) == {0,1}
        assert np.linalg.norm(charts[0]-charts[1]) > 0.1
    eval_gn(seam, True)
    restore(seam, 2, original_pos)

    xs = [-2.40625,-1.703125,-1.109375,-0.40625]
    ys = [-1.59375,-0.90625,-0.296875,0.40625]
    quads = [(xs[x],xs[x+1],ys[y],ys[y+1],0,0,0)
             for y in range(3) for x in range(3) if (x,y)!=(1,1)]
    wall = make_mesh("QEM_Window", quads, image)
    original_pos = coords(wall.data)
    select(wall, (xs[0]+xs[3])/2, (ys[0]+ys[3])/2)
    rep = generate_qem(wall, 1)
    assert rep["engine_stats"][0]["qem_stamps"] > 1
    hole_area = (xs[2]-xs[1])*(ys[2]-ys[1])
    def external(a,b):
        if rectangle_edge(a,b,xs[0],xs[3],ys[0],ys[3]):
            return True
        def in_hole_bounds(p):
            return xs[1]-1e-6 <= p[0] <= xs[2]+1e-6 and ys[1]-1e-6 <= p[1] <= ys[2]+1e-6
        return in_hole_bounds(a) and in_hole_bounds(b) and rectangle_edge(a,b,xs[1],xs[2],ys[1],ys[2])
    p, _ = validate_mesh(wall, 4.0-hole_area, external)
    for f in wall.data.polygons:
        a,b,c = p[list(f.vertices)].astype(np.float64)
        for i in range(1,10):
            for j in range(1,10-i):
                q = (a*i+b*j+c*(10-i-j))/10.0
                assert not (xs[1]+1e-7 < q[0] < xs[2]-1e-7 and ys[1]+1e-7 < q[1] < ys[2]-1e-7)
    eval_gn(wall, True)
    restore(wall, 8, original_pos)

    # QEM failure must propagate through the actual Generate operator.
    invalid = make_mesh("QEM_Invalid", [(0,1,0,1,0,0,0)], image)
    invalid.data.uv_layers.active.uv.foreach_set("vector", np.zeros(8,np.float32))
    select(invalid, 0.5, 0.5)
    before = coords(invalid.data)
    try:
        generate.generate(bpy.context, [invalid])
    except RuntimeError as exc:
        assert "QEM:" in str(exc) and "nondegenerate" in str(exc), exc
    else:
        raise AssertionError("QEM invalid UV silently succeeded")
    assert len(invalid.data.polygons) == 1 and np.array_equal(coords(invalid.data), before)
    assert invalid.modifiers.get(gn.MODIFIER_NAME) is None
    print("RESULT QEM ALL PASSED", flush=True)


with TemporaryDirectory(prefix="adaptcdt_qem_") as directory:
    main(directory)
faulthandler.cancel_dump_traceback_later()
