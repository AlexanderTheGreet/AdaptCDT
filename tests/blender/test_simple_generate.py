"""Headless default workflow: actual selection, soft target, native QEM and Restore.

blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_simple_generate.py
"""
import os
import sys
import faulthandler
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

faulthandler.dump_traceback_later(180,exit=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.environ.get("ADAPTCDT_TEST_SITE"):
    sys.path.insert(0,os.environ["ADAPTCDT_TEST_SITE"])
import bpy
import addon
from addon import generate,gn,operators

addon.register()
sc=bpy.context.scene
st=sc.adaptcdt
assert st.remesh_engine=="QEM"
assert st.target_detail_cm==0.5
assert "DEFAULT_CLOSED" in operators.ADAPTCDT_PT_advanced.bl_options
assert operators.ADAPTCDT_PT_advanced.bl_parent_id==operators.ADAPTCDT_PT_panel.bl_idname
st.use_timeline=False
st.grazing_k=0.0
st.blur_sigma_px=0.0
st.generate_normal_maps=False
sc.unit_settings.system="METRIC"
sc.unit_settings.scale_length=0.25
sc.render.resolution_x=sc.render.resolution_y=1000
sc.render.resolution_percentage=100
cd=bpy.data.cameras.new("Simple_camera")
cd.lens=cd.sensor_width=36.0
cd.sensor_fit="HORIZONTAL"
cam=bpy.data.objects.new("Simple_camera",cd)
sc.collection.objects.link(cam)
sc.camera=cam
cam.location=(1,1,8)


def make_image(directory):
    n=24
    h=np.ones((n,n),np.float32)
    h[:,7:9]=0.0
    rgba=np.ones((n,n,4),np.float32)
    rgba[...,:3]=h[...,None]
    im=bpy.data.images.new("Simple_groove",n,n,alpha=False,float_buffer=True,is_data=True)
    im.colorspace_settings.name="Non-Color"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw=str(Path(directory)/"simple.exr")
    im.file_format="OPEN_EXR"
    im.save()
    im.reload()
    np.testing.assert_array_equal(generate.image_to_array(im),h)
    return im


def make_material(image):
    mat=bpy.data.materials.new("Simple_original")
    mat.use_nodes=True
    t=mat.node_tree
    out=next(n for n in t.nodes if n.bl_idname=="ShaderNodeOutputMaterial")
    tex=t.nodes.new("ShaderNodeTexImage")
    tex.image=image
    tex.extension="REPEAT"
    tex.interpolation="Linear"
    disp=t.nodes.new("ShaderNodeDisplacement")
    disp.space="OBJECT"
    disp.inputs["Scale"].default_value=0.1
    disp.inputs["Midlevel"].default_value=0.5
    t.links.new(tex.outputs["Color"],disp.inputs["Height"])
    t.links.new(disp.outputs["Displacement"],out.inputs["Displacement"])
    return mat


def make_obj(name,mat,x=0):
    m=bpy.data.meshes.new(name)
    m.from_pydata([(0,0,0),(1,0,0),(1,1,0),(0,1,0)],[],[(0,1,2,3)])
    m.materials.append(mat)
    layer=m.uv_layers.new(name="UVMap")
    layer.uv.foreach_set("vector",np.array([0,0,1,0,1,1,0,1],np.float32))
    layer.active_render=True
    m.update()
    ob=bpy.data.objects.new(name,m)
    sc.collection.objects.link(ob)
    ob.scale=(2,2,2)
    ob.location.x=x
    return ob


def select(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active=objects[0] if objects else None
    bpy.context.view_layer.update()


def positions(mesh):
    p=np.empty(len(mesh.vertices)*3,np.float32)
    mesh.vertices.foreach_get("co",p)
    return p.reshape(-1,3)


def run(directory):
    mat=make_material(make_image(directory))
    a=make_obj("Simple_selected",mat)
    b=make_obj("Simple_unselected",mat,3)
    original_a,original_b=positions(a.data),positions(b.data)
    old_b=b.data
    select()
    assert not bpy.ops.adaptcdt.generate.poll()
    assert not bpy.ops.adaptcdt.restore.poll()
    select(a)
    assert bpy.ops.adaptcdt.generate.poll()
    assert not bpy.ops.adaptcdt.restore.poll()
    assert a.adaptcdt.disp_image is None

    native=generate.core()
    seen=[]
    class Spy:
        Params=native.Params
        @staticmethod
        def process_mesh(**kw):
            assert kw["params"].use_qem
            seen.append(float(kw["params"].min_edge_len_m))
            return native.process_mesh(**kw)
    original_core=generate.core
    generate.core=lambda:Spy()
    try:
        # Passing an explicit unselected object must not expand selection.
        reports=generate.generate(bpy.context,[a,b,a])
        by_name={r["objects"][0]:r for r in reports}
        assert len(reports)==2
        hit,miss=by_name[a.name],by_name[b.name]
        assert hit["status"]=="generated" and hit["displacement"]["mode"]=="auto"
        assert miss["status"]=="skipped" and "not selected" in miss["skip_reason"]
        assert miss["engine_stats"]=={}
        assert hit["target_detail_cm"]==0.5
        np.testing.assert_allclose(hit["target_detail_local"],0.01,rtol=1e-6,atol=0)
        assert seen
        np.testing.assert_allclose(seen,0.01,rtol=1e-6,atol=0)
        for stats in hit["engine_stats"].values():
            assert stats["engine"]=="qem" and not stats["fallback_unrefined"]
            np.testing.assert_allclose(stats["qem_target_detail_local"],0.01,rtol=1e-6,atol=0)
        assert len(a.data.polygons)>2
        assert np.all(positions(a.data)[:,2]==0.0)
        assert b.data==old_b and np.array_equal(positions(b.data),original_b)
        assert b.adaptcdt.source_mesh is None and b.modifiers.get(gn.MODIFIER_NAME) is None
        assert b.data.materials[0]==mat
        # The second value is actually delivered to the Rust engine, not
        # merely stored in a UI property. The operator uses selection only.
        st.target_detail_cm=0.25
        seen.clear()
        assert bpy.ops.adaptcdt.generate()=={"FINISHED"}
        assert seen
        np.testing.assert_allclose(seen,0.005,rtol=1e-6,atol=0)
    finally:
        generate.core=original_core

    # Restore a now-unselected generated object must be refused.
    select(b)
    assert not bpy.ops.adaptcdt.restore.poll()
    assert generate.restore(bpy,[a])==0
    assert a.adaptcdt.source_mesh is not None and len(a.data.polygons)>2
    select(a)
    assert bpy.ops.adaptcdt.restore.poll()
    assert bpy.ops.adaptcdt.restore()=={"FINISHED"}
    assert np.array_equal(positions(a.data),original_a)
    assert a.data.materials[0]==mat and a.adaptcdt.source_mesh is None
    assert a.modifiers.get(gn.MODIFIER_NAME) is None
    assert b.data==old_b and np.array_equal(positions(b.data),original_b)
    assert b.data.materials[0]==mat
    print("RESULT SIMPLE WORKFLOW ALL PASSED",flush=True)


with TemporaryDirectory(prefix="adaptcdt_simple_") as directory:
    run(directory)
faulthandler.cancel_dump_traceback_later()
