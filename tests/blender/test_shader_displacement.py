"""Headless shader-discovery milestone, real Blender nodes + native QEM.

blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_shader_displacement.py
"""
import os
import sys
import faulthandler
from pathlib import Path
from tempfile import TemporaryDirectory

faulthandler.dump_traceback_later(180,exit=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.environ.get("ADAPTCDT_TEST_SITE"):
    sys.path.insert(0,os.environ["ADAPTCDT_TEST_SITE"])

import bpy
import numpy as np
import addon
from addon import displacement,generate,gn

addon.register()
sc=bpy.context.scene
st=sc.adaptcdt
st.remesh_engine="QEM"
st.use_timeline=False
st.grazing_k=0.0
st.blur_sigma_px=0.0
st.min_edge_len_m=0.005
st.mask_falloff_m=0.02
st.generate_normal_maps=True
sc.render.resolution_x=sc.render.resolution_y=1000
sc.render.resolution_percentage=100
cd=bpy.data.cameras.new("Shader_camera")
cd.lens=cd.sensor_width=36.0
cd.sensor_fit="HORIZONTAL"
cd.clip_end=500.0
cam=bpy.data.objects.new("Shader_camera",cd)
sc.collection.objects.link(cam)
sc.camera=cam


def make_image(directory,name,groove=7):
    n=24
    h=np.ones((n,n),np.float32)
    h[:,groove:groove+2]=0.0
    im=bpy.data.images.new(name,n,n,alpha=False,float_buffer=True,is_data=True)
    pixels=np.ones((n,n,4),np.float32)
    pixels[...,:3]=h[...,None]
    im.colorspace_settings.name="Non-Color"
    im.pixels.foreach_set(pixels.ravel())
    im.filepath_raw=str(Path(directory)/(name+".exr"))
    im.file_format="OPEN_EXR"
    im.save()
    im.reload()
    assert np.allclose(generate.image_to_array(im),h)
    return im


def make_material(name,image,chain="direct"):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    tree=mat.node_tree
    tree.nodes.clear()
    out=tree.nodes.new("ShaderNodeOutputMaterial")
    out.is_active_output=True
    surface=tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(surface.outputs["BSDF"],out.inputs["Surface"])
    disp=tree.nodes.new("ShaderNodeDisplacement")
    disp.space="OBJECT"
    disp.inputs["Scale"].default_value=0.5
    disp.inputs["Midlevel"].default_value=0.5
    tree.links.new(disp.outputs["Displacement"],out.inputs["Displacement"])
    tex=tree.nodes.new("ShaderNodeTexImage")
    tex.image=image
    tex.interpolation="Linear"
    tex.extension="REPEAT"
    uv=tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map="UVMap"
    tree.links.new(uv.outputs["UV"],tex.inputs["Vector"])
    last=tex.outputs["Color"]
    if chain == "affine":
        reroute=tree.nodes.new("NodeReroute")
        tree.links.new(last,reroute.inputs[0])
        bw=tree.nodes.new("ShaderNodeRGBToBW")
        tree.links.new(reroute.outputs[0],bw.inputs[0])
        mul=tree.nodes.new("ShaderNodeMath")
        mul.operation="MULTIPLY"
        mul.inputs[1].default_value=0.5
        tree.links.new(bw.outputs[0],mul.inputs[0])
        mr=tree.nodes.new("ShaderNodeMapRange")
        mr.data_type="FLOAT"
        mr.interpolation_type="LINEAR"
        mr.clamp=True
        for n,v in (("From Min",0.),("From Max",0.5),("To Min",0.125),("To Max",0.625)):
            mr.inputs[n].default_value=v
        tree.links.new(mul.outputs[0],mr.inputs["Value"])
        ramp=tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation="LINEAR"
        ramp.color_ramp.elements[0].color=(0.25,0.25,0.25,1.)
        ramp.color_ramp.elements[1].color=(0.75,0.75,0.75,1.)
        tree.links.new(mr.outputs["Result"],ramp.inputs["Fac"])
        last=ramp.outputs["Color"]
        # h = 0.25 * original + 0.3125
    elif chain == "negative":
        math=tree.nodes.new("ShaderNodeMath")
        math.operation="SUBTRACT"
        math.inputs[0].default_value=1.0
        tree.links.new(last,math.inputs[1])
        last=math.outputs[0]
    elif chain == "nonlinear":
        math=tree.nodes.new("ShaderNodeMath")
        math.operation="POWER"
        math.inputs[1].default_value=2.
        tree.links.new(last,math.inputs[0])
        last=math.outputs[0]
    elif chain == "clamped":
        mr=tree.nodes.new("ShaderNodeMapRange")
        mr.clamp=True
        mr.inputs["From Min"].default_value=0.25
        mr.inputs["From Max"].default_value=0.75
        tree.links.new(last,mr.inputs["Value"])
        last=mr.outputs["Result"]
    elif chain == "mapping":
        mapping=tree.nodes.new("ShaderNodeMapping")
        tree.links.new(uv.outputs["UV"],mapping.inputs["Vector"])
        tree.links.new(mapping.outputs["Vector"],tex.inputs["Vector"])
    tree.links.new(last,disp.inputs["Height"])
    return mat


def mesh_object(name,materials,location=(0,0,0)):
    verts,faces,uvs=[],[],[]
    for i,mat in enumerate(materials):
        start=len(verts)
        for x,y in ((i,0),(i+1,0),(i+1,1),(i,1)):
            verts.append((x,y,0.))
            uvs.append((x,y))
        faces.append(tuple(range(start,start+4)))
    me=bpy.data.meshes.new(name)
    me.from_pydata(verts,[],faces)
    for m in materials:
        me.materials.append(m)
    me.polygons.foreach_set("material_index",np.arange(len(faces),dtype=np.int32))
    me.uv_layers.new(name="UVMap").uv.foreach_set("vector",np.asarray(uvs,np.float32).ravel())
    me.update()
    ob=bpy.data.objects.new(name,me)
    sc.collection.objects.link(ob)
    ob.location=location
    return ob


def select(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]
    cam.location=(objects[0].location.x+0.5,objects[0].location.y+0.5,4.)
    bpy.context.view_layer.update()


def coords(mesh):
    p=np.empty(len(mesh.vertices)*3,np.float32)
    mesh.vertices.foreach_get("co",p)
    return p.reshape(-1,3)


def linked(mat):
    return any(n.inputs["Displacement"].is_linked for n in mat.node_tree.nodes
               if n.bl_idname=="ShaderNodeOutputMaterial")


def run_generate(obj):
    report=generate.generate(bpy.context,[obj])[0]
    print("SHADER REPORT",obj.name,report,flush=True)
    return report


def assert_skip(obj,reason):
    old=obj.data
    original=coords(old)
    slots=list(old.materials)
    report=run_generate(obj)
    assert report["status"]=="skipped" and reason in report["skip_reason"],report
    assert report["engine_stats"]=={}
    assert obj.data==old and np.array_equal(coords(old),original)
    assert list(old.materials)==slots
    assert obj.adaptcdt.source_mesh is None and obj.modifiers.get(gn.MODIFIER_NAME) is None


def assert_qem(report,mode):
    assert report["status"]=="generated" and report["skip_reason"] is None,report
    assert report["displacement"]["mode"]==mode,report
    assert report["engine_stats"]
    for s in report["engine_stats"].values():
        assert s["engine"]=="qem" and not s["fallback_unrefined"] and s["qem_tiles_built"]==1


def sample_height(gray,uv):
    h,w=gray.shape
    x=(uv[:,0]%1.0)*w-0.5
    y=(uv[:,1]%1.0)*h-0.5
    ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
    tx,ty=x-ix,y-iy
    return ((1-tx)*(1-ty)*gray[iy%h,ix%w]+tx*(1-ty)*gray[iy%h,(ix+1)%w]
            +(1-tx)*ty*gray[(iy+1)%h,ix%w]+tx*ty*gray[(iy+1)%h,(ix+1)%w])


def assert_native_height(obj,img,a,b,mid,strength):
    stored=coords(obj.data)
    assert np.all(stored[:,2]==0.0)
    bpy.context.view_layer.update()
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    evaluated=ev.to_mesh()
    try:
        p=coords(evaluated)
        assert np.allclose(p[:,:2],stored[:,:2],atol=1e-6)
        mask=np.empty(len(p),np.float32)
        fade=np.empty(len(p),np.float32)
        evaluated.attributes["disp_mask"].data.foreach_get("value",mask)
        evaluated.attributes["disp_fade"].data.foreach_get("value",fade)
        assert np.all((fade>=0.) & (fade<=1.))
        want=(a*sample_height(generate.image_to_array(img),stored[:,:2])+b-mid)*strength*mask*fade
        # Compare actual native GN values, not just the affine parameters.
        assert np.max(np.abs(p[:,2]-want))<2e-5,(p[:,2],want)
        assert np.ptp(p[:,2])>0.01
        assert np.allclose(p[mask==0.,2],0.,atol=1e-6)
    finally:
        ev.to_mesh_clear()


def run(directory):
    img=make_image(directory,"Auto_groove")
    img2=make_image(directory,"Other_groove",13)
    shared=make_material("Shared_original",img,"affine")
    obj=mesh_object("Auto_wall",[shared])
    untouched=mesh_object("Unselected_wall",[shared],(3,0,0))
    original_mesh=obj.data
    original_pos=coords(original_mesh)
    untouched_pos=coords(untouched.data)
    select(obj)
    assert obj.adaptcdt.disp_image is None
    discovered=displacement.discover_object(obj,obj.data,{})
    assert discovered.height.image==img and discovered.height.uv_name=="UVMap"
    assert discovered.height.a==0.25 and discovered.height.b==0.3125
    assert discovered.scale==0.5 and discovered.midlevel==0.5
    assert discovered.local_strength(2.)==0.5
    assert discovered.world_height(2.)==0.25

    # Assert transformed heights actually reach the native Rust pipeline.
    native=generate.core()
    seen=[]
    class Spy:
        Params=native.Params
        @staticmethod
        def process_mesh(**kwargs):
            np.testing.assert_allclose(kwargs["disp_map"],
                generate.image_to_array(img)*0.25+0.3125,atol=1e-7)
            assert kwargs["disp_height_m"]==0.5 and kwargs["midlevel"]==0.5
            seen.append(True)
            return native.process_mesh(**kwargs)
    original_core=generate.core
    generate.core=lambda:Spy()
    try:
        rep=run_generate(obj)
    finally:
        generate.core=original_core
    assert seen
    assert_qem(rep,"auto")
    assert obj.data==original_mesh
    assert obj.adaptcdt.source_mesh.materials[0]==shared
    assert obj.adaptcdt.source_mesh.use_fake_user
    private=obj.data.materials[0]
    assert private!=shared and private.get(displacement.COPY_TAG)
    assert not linked(private) and linked(shared)
    assert untouched.data.materials[0]==shared and np.array_equal(coords(untouched.data),untouched_pos)
    assert untouched.modifiers.get(gn.MODIFIER_NAME) is None
    assert_native_height(obj,img,0.25,0.3125,0.5,0.5)

    # Re-run discovers from SOURCE rather than its disconnected copy.
    assert_qem(run_generate(obj),"auto")
    assert linked(shared) and not linked(obj.data.materials[0])
    assert_native_height(obj,img,0.25,0.3125,0.5,0.5)

    # LOD helper material slots, including Base, must also be disconnected,
    # while the original fake-user source material remains untouched.
    sc.frame_start,sc.frame_end=1,31
    sc.frame_set(1)
    cam.location=(0.5,0.5,4.)
    cam.keyframe_insert("location",frame=1)
    cam.location=(0.5,0.5,300.)
    cam.keyframe_insert("location",frame=31)
    sc.frame_set(1)
    st.use_timeline=True
    st.frame_step=10
    rep=run_generate(obj)
    assert_qem(rep,"auto")
    assert len(rep["tiers_present"])>1 and 3 in rep["tiers_present"]
    helpers=[o for o in bpy.data.objects if o.name.startswith("Auto_wall_LOD")]
    assert helpers and any(o.name.endswith("_LOD3") for o in helpers)
    for helper in helpers:
        assert helper.data!=obj.adaptcdt.source_mesh
        assert not linked(helper.data.materials[0])
    assert linked(shared)
    sc.frame_set(31)
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    m=ev.to_mesh()
    try:
        assert np.max(np.abs(coords(m)[:,2]))<1e-5
    finally:
        ev.to_mesh_clear()
    sc.frame_set(1)
    assert_native_height(obj,img,0.25,0.3125,0.5,0.5)
    assert bpy.ops.adaptcdt.restore()=={"FINISHED"}
    assert obj.data.materials[0]==shared and linked(shared)
    assert np.array_equal(coords(obj.data),original_pos)
    assert obj.adaptcdt.source_mesh is None and obj.modifiers.get(gn.MODIFIER_NAME) is None
    assert untouched.data.materials[0]==shared and np.array_equal(coords(untouched.data),untouched_pos)
    cam.animation_data_clear()
    st.use_timeline=False

    # Supported negative affine slope and World space; do not infer a
    # positive slope merely from finding an image.
    negative=make_material("Negative",img,"negative")
    other=mesh_object("Negative_wall",[negative],(5,0,0))
    select(other)
    spec=displacement.discover_object(other,other.data,{})
    assert spec.height.a==-1.0 and spec.height.b==1.0
    dn=next(n for n in negative.node_tree.nodes if n.bl_idname=="ShaderNodeDisplacement")
    dn.space="WORLD"
    spec=displacement.discover_object(other,other.data,{})
    assert spec.local_strength(2.)==0.25 and spec.world_height(2.)==0.5

    # Explicit, non-destructive skips for unsupported chains and a
    # heterogeneous material set. Original links must survive every skip.
    for chain,reason in (("nonlinear","non-affine Math"),("clamped","clamp is active"),
                         ("mapping","unsupported Vector source")):
        mat=make_material("Unsupported_"+chain,img,chain)
        bad=mesh_object("Bad_"+chain,[mat],(8,0,0))
        select(bad)
        assert_skip(bad,reason)
        assert linked(mat)
    no_disp=bpy.data.materials.new("No_displacement")
    no_disp.use_nodes=True
    bad=mesh_object("No_disp",[no_disp])
    select(bad)
    assert_skip(bad,"no displacement connection")

    different=make_material("Different_image",img2)
    mixed=mesh_object("Mixed",[shared,different])
    select(mixed)
    # The legacy engine still cannot handle heterogeneous maps.
    # The new QEM route has its own end-to-end multi-material test.
    st.remesh_engine="CDT"
    try:
        assert_skip(mixed,"different displacement image, UV or transform")
    finally:
        st.remesh_engine="QEM"
    assert linked(shared) and linked(different)

    # Explicit image assignment is a manual override of all used slots;
    # automatic detection never silently applies this common map.
    mixed.adaptcdt.disp_image=img
    mixed.adaptcdt.disp_height_m=0.1
    assert_qem(run_generate(mixed),"manual")
    assert all(not linked(m) for m in mixed.data.materials)
    assert linked(shared) and linked(different)
    generate.restore(bpy,[mixed])
    assert list(mixed.data.materials)==[shared,different]

    # Different material IDs are permitted if their whole displacement
    # specifications agree. They keep separate copied material slots.
    identical=make_material("Equivalent",img,"affine")
    same=mesh_object("Same_spec",[shared,identical])
    select(same)
    assert_qem(run_generate(same),"auto")
    assert len(same.data.materials)==2 and same.data.materials[0]!=same.data.materials[1]
    assert all(not linked(m) for m in same.data.materials)
    generate.restore(bpy,[same])
    assert list(same.data.materials)==[shared,identical]

    # An unselected object sharing actual mesh data must not be changed.
    linked_obj=mesh_object("Linked_mesh",[shared])
    twin=bpy.data.objects.new("Linked_unselected",linked_obj.data)
    sc.collection.objects.link(twin)
    select(linked_obj)
    assert_skip(linked_obj,"shared mesh has unselected")
    assert twin.data==linked_obj.data and linked(twin.data.materials[0])

    # No generated LOD: keep the original material links and avoid
    # creating a backup or modifier simply because discovery succeeded.
    base=mesh_object("Base_only",[shared],(100,0,0))
    select(base)
    cam.location=(0.5,0.5,4.)
    bpy.context.view_layer.update()
    rep=run_generate(base)
    assert rep["status"]=="base" and rep["engine_stats"]=={}
    assert base.adaptcdt.source_mesh is None and linked(base.data.materials[0])
    assert base.modifiers.get(gn.MODIFIER_NAME) is None
    print("RESULT SHADER DISPLACEMENT ALL PASSED",flush=True)


with TemporaryDirectory(prefix="adaptcdt_shader_") as directory:
    run(directory)
faulthandler.cancel_dump_traceback_later()
