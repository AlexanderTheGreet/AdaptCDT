"""Real multi-material QEM -> native GN, independent images/UVs and Restore.

blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_material_displacement.py
"""
import os
import sys
import faulthandler
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter, defaultdict

faulthandler.dump_traceback_later(180,exit=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.environ.get("ADAPTCDT_TEST_SITE"):
    sys.path.insert(0,os.environ["ADAPTCDT_TEST_SITE"])

import bpy
import numpy as np
import addon
from addon import displacement,generate,gn,mesh_io

addon.register()
sc=bpy.context.scene
st=sc.adaptcdt
st.remesh_engine="QEM"
st.use_timeline=False
st.grazing_k=0.0
st.blur_sigma_px=0.0
st.min_edge_len_m=0.005
st.mask_falloff_m=0.04
st.generate_normal_maps=True
sc.render.resolution_x=sc.render.resolution_y=1000
sc.render.resolution_percentage=100
cd=bpy.data.cameras.new("Multi_camera")
cd.lens=cd.sensor_width=36.0
cd.sensor_fit="HORIZONTAL"
cam=bpy.data.objects.new("Multi_camera",cd)
sc.collection.objects.link(cam)
sc.camera=cam
cam.location=(0,1,8)


def image(directory,name,n,axis,groove):
    gray=np.ones((n,n),np.float32)
    if axis==0:
        gray[groove:groove+2,:]=0.0
    else:
        gray[:,groove:groove+2]=0.0
    im=bpy.data.images.new(name,n,n,alpha=False,float_buffer=True,is_data=True)
    pixels=np.ones((n,n,4),np.float32)
    pixels[...,:3]=gray[...,None]
    im.colorspace_settings.name="Non-Color"
    im.pixels.foreach_set(pixels.ravel())
    im.filepath_raw=str(Path(directory)/(name+".exr"))
    im.file_format="OPEN_EXR"
    im.save()
    im.reload()
    np.testing.assert_array_equal(generate.image_to_array(im),gray)
    return im


def material(name,img,uv,a,b,scale,mid,space):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    t=mat.node_tree
    t.nodes.clear()
    out=t.nodes.new("ShaderNodeOutputMaterial")
    out.is_active_output=True
    surface=t.nodes.new("ShaderNodeBsdfPrincipled")
    t.links.new(surface.outputs["BSDF"],out.inputs["Surface"])
    tex=t.nodes.new("ShaderNodeTexImage")
    tex.image=img
    tex.extension="REPEAT"
    tex.interpolation="Linear"
    uv_node=t.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map=uv
    t.links.new(uv_node.outputs["UV"],tex.inputs["Vector"])
    math=t.nodes.new("ShaderNodeMath")
    math.operation="MULTIPLY_ADD"
    math.inputs[1].default_value=a
    math.inputs[2].default_value=b
    t.links.new(tex.outputs["Color"],math.inputs[0])
    disp=t.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Scale"].default_value=scale
    disp.inputs["Midlevel"].default_value=mid
    disp.space=space
    t.links.new(math.outputs[0],disp.inputs["Height"])
    t.links.new(disp.outputs["Displacement"],out.inputs["Displacement"])
    return mat


def original_uvs(xy,face_slots):
    return {"UV_A":xy+np.array([0.234375,0.109375],np.float32),
            "UV_B":xy+np.array([0.609375,0.421875],np.float32),
            "UV_Shading":np.stack((xy[:,0]*0.5+(face_slots==2),xy[:,1]*2),axis=1).astype(np.float32)}


def make_obj(name,mat_a,mat_b,non_affine=False,location=(0,0,0)):
    # Split source vertices, sparse material slots, three named UV maps.
    verts=[(-1,0,0),(0,0,0),(0,1,0),(-1,1,0),(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
    faces=[(0,1,2,3),(4,5,6,7)]
    me=bpy.data.meshes.new(name)
    me.from_pydata(verts,[],faces)
    me.materials.append(mat_a)
    me.materials.append(bpy.data.materials.new(name+"_unused"))
    me.materials.append(mat_b)
    me.polygons.foreach_set("material_index",np.array([0,2],np.int32))
    uvs=original_uvs(np.array(verts,np.float32)[:,:2],np.repeat([0,2],4))
    if non_affine:
        uvs["UV_Shading"][2,0]+=0.25
    for name_,uv in uvs.items():
        me.uv_layers.new(name=name_).uv.foreach_set("vector",uv.ravel())
    me.uv_layers.active_index=1
    me.uv_layers["UV_A"].active_render=True
    me.update()
    ob=bpy.data.objects.new(name,me)
    sc.collection.objects.link(ob)
    ob.location=location
    ob.scale=(2,2,2)
    return ob


def select(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj
    bpy.context.view_layer.update()


def coords(mesh):
    p=np.empty(len(mesh.vertices)*3,np.float32)
    mesh.vertices.foreach_get("co",p)
    return p.reshape(-1,3)


def uvs(mesh):
    result={}
    for layer in mesh.uv_layers:
        a=np.empty(len(mesh.loops)*2,np.float32)
        layer.uv.foreach_get("vector",a)
        result[layer.name]=a.reshape(-1,2)
    return result


def linked(mat):
    return any(n.inputs["Displacement"].is_linked for n in mat.node_tree.nodes
               if n.bl_idname=="ShaderNodeOutputMaterial")


def samples(gray,uv):
    h,w=gray.shape
    x=(uv[:,0]%1.0)*w-0.5
    y=(uv[:,1]%1.0)*h-0.5
    ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
    tx,ty=x-ix,y-iy
    return ((1-tx)*(1-ty)*gray[iy%h,ix%w]+tx*(1-ty)*gray[iy%h,(ix+1)%w]
            +(1-tx)*ty*gray[(iy+1)%h,ix%w]+tx*ty*gray[(iy+1)%h,(ix+1)%w])


def check_edges(mesh,base):
    incidence=Counter()
    directions=Counter()
    areas=defaultdict(float)
    owners=defaultdict(set)
    for face in mesh.polygons:
        ids=tuple(face.vertices)
        assert len(ids)==len(set(ids))==3
        a,b,c=base[list(ids)].astype(np.float64)
        area=np.cross(b-a,c-a)[2]/2
        assert area>0.
        areas[face.material_index]+=area
        for i,v in enumerate(ids):
            owners[v].add(face.material_index)
            w=ids[(i+1)%3]
            key=tuple(sorted((v,w)))
            incidence[key]+=1
            directions[key]+=1 if v<w else -1
    assert set(areas)=={0,2}
    assert all(abs(area-1.)<1e-5 for area in areas.values())
    seam_edges=0
    for (v,w),n in incidence.items():
        a,b=base[[v,w]]
        outside=any(abs(a[k]-x)<1e-6 and abs(b[k]-x)<1e-6
                    for k,x in ((0,-1),(0,1),(1,0),(1,1)))
        assert (n==2 and directions[(v,w)]==0) or (n==1 and outside),(v,w,n)
        if a[0]==b[0]==0.:
            assert n==2
            seam_edges+=1
    assert seam_edges>1
    shared={v for v,m in owners.items() if len(m)==2}
    assert len(shared)>2 and all(base[v,0]==0. for v in shared)
    return owners,shared


def assert_native(obj,img_a,img_b):
    stored=coords(obj.data)
    assert np.all(stored[:,2]==0.)
    owners,shared=check_edges(obj.data,stored)
    mask=np.empty(len(stored),np.float32)
    route=np.empty(len(stored),np.int32)
    obj.data.attributes["disp_mask"].data.foreach_get("value",mask)
    obj.data.attributes[mesh_io.MATERIAL_ROUTE_ATTR].data.foreach_get("value",route)
    assert np.all(mask[list(shared)]==0.) and np.all(route[list(shared)]==2)
    assert set(uvs(obj.data))=={"UV_A","UV_B","UV_Shading"}
    assert obj.data.uv_layers.active.name=="UV_B"
    assert obj.data.uv_layers["UV_A"].active_render
    # Compare every original named loop UV on both material charts.
    loops=np.empty(len(obj.data.loops),np.int32)
    obj.data.loops.foreach_get("vertex_index",loops)
    face_slots=np.repeat([p.material_index for p in obj.data.polygons],3)
    expected=original_uvs(stored[loops,:2],face_slots)
    for name,actual in uvs(obj.data).items():
        np.testing.assert_allclose(actual,expected[name],atol=2e-6,rtol=0.)
    bpy.context.view_layer.update()
    ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me=ev.to_mesh()
    try:
        p=coords(me)
        np.testing.assert_allclose(p[:,:2],stored[:,:2],atol=1e-6,rtol=0.)
        check_edges(me,stored)
        fade=np.empty(len(p),np.float32)
        me.attributes["disp_fade"].data.foreach_get("value",fade)
        assert np.all((fade>=0.) & (fade<=1.))
        assert np.allclose(p[list(shared),2],0.,atol=1e-7)
        assert np.allclose(p[mask==0.,2],0.,atol=1e-7)
        # OBJECT scale 0.125; WORLD scale 0.5 / object scale 2.
        for slot,img,uv_name,a,b,mid,strength in (
                (0,img_a,"UV_A",1.,0.,0.5,0.125),
                (2,img_b,"UV_B",0.5,0.125,0.25,0.25)):
            ids=np.array([v for v,m in owners.items() if m=={slot} and mask[v]>0.99],dtype=np.int64)
            assert len(ids)>2
            assert np.all(route[ids]==(0 if slot==0 else 1))
            uv=original_uvs(stored[ids,:2],np.full(len(ids),slot))[uv_name]
            want=(a*samples(generate.image_to_array(img),uv)+b-mid)*strength*mask[ids]*fade[ids]
            np.testing.assert_allclose(p[ids,2],want,atol=3e-5,rtol=0.)
            assert np.ptp(p[ids,2])>0.02,("missing height variation",slot)
            # A common map or the wrong UV cannot satisfy this fixture.
            wrong=img_b if slot==0 else img_a
            wrong_uv=original_uvs(stored[ids,:2],np.full(len(ids),slot))["UV_B" if slot==0 else "UV_A"]
            wrong_z=(a*samples(generate.image_to_array(wrong),wrong_uv)+b-mid)*strength*mask[ids]*fade[ids]
            assert np.max(np.abs(want-wrong_z))>0.02
    finally:
        ev.to_mesh_clear()


def run(directory):
    img_a=image(directory,"Material_A",24,1,7)
    img_b=image(directory,"Material_B",16,0,9)
    mat_a=material("Original_A",img_a,"UV_A",1.,0.,0.125,0.5,"OBJECT")
    mat_b=material("Original_B",img_b,"UV_B",0.5,0.125,0.5,0.25,"WORLD")
    obj=make_obj("Multi_wall",mat_a,mat_b)
    other=make_obj("Multi_unselected",mat_a,mat_b,location=(40,0,0))
    original_mesh=obj.data
    original_pos=coords(obj.data)
    original_layers=uvs(obj.data)
    original_slots=list(obj.data.materials)
    other_pos=coords(other.data)
    other_layers=uvs(other.data)
    other_slots=list(other.data.materials)
    select(obj)
    assert obj.adaptcdt.disp_image is None
    discovered=displacement.discover_object(obj,obj.data,{},allow_multi=True)
    assert discovered.mode=="auto_multi" and set(discovered.materials)=={0,2}
    assert discovered.materials[0].height.uv_name=="UV_A"
    assert discovered.materials[2].height.uv_name=="UV_B"

    native=generate.core()
    seen=[]
    class Spy:
        Params=native.Params
        process_mesh=staticmethod(native.process_mesh)
        @staticmethod
        def process_mesh_materials(**kw):
            maps={i:(g,s) for i,g,s in kw["material_maps"]}
            assert set(maps)=={0,2}
            np.testing.assert_array_equal(maps[0][0],generate.image_to_array(img_a))
            np.testing.assert_array_equal(maps[2][0],generate.image_to_array(img_b)*0.5+0.125)
            np.testing.assert_allclose([maps[0][1],maps[2][1]],[0.125,0.25],rtol=1e-6,atol=0.0)
            np.testing.assert_array_equal(kw["loop_uvs"][:4],original_layers["UV_A"][:4])
            np.testing.assert_array_equal(kw["loop_uvs"][4:],original_layers["UV_B"][4:])
            assert len(kw["uv_layers"])==3
            seen.append(True)
            return native.process_mesh_materials(**kw)
    original_core=generate.core
    generate.core=lambda:Spy()
    try:
        rep=generate.generate(bpy.context,[obj])[0]
    finally:
        generate.core=original_core
    print("MULTI MATERIAL REPORT",rep,flush=True)
    assert seen and rep["status"]=="generated" and rep["skip_reason"] is None
    assert rep["displacement"]["mode"]=="auto_multi"
    for s in rep["engine_stats"].values():
        assert s["engine"]=="qem" and not s["fallback_unrefined"]
        assert s["qem_tiles_built"]==2 and s["qem_regions"]==2 and s["qem_shared_edges"]==1
        assert set(s["qem_materials"])=={0,2}
        assert s["qem_materials"][0]["image_shape"]==(24,24)
        assert s["qem_materials"][2]["image_shape"]==(16,16)
    assert obj.data==original_mesh
    assert obj.adaptcdt.source_mesh.use_fake_user
    assert list(obj.adaptcdt.source_mesh.materials)==original_slots
    assert obj.data.materials[0]!=mat_a and obj.data.materials[2]!=mat_b
    assert obj.data.materials[1]==original_slots[1] # unused slot unchanged
    assert not linked(obj.data.materials[0]) and not linked(obj.data.materials[2])
    assert linked(mat_a) and linked(mat_b)
    assert_native(obj,img_a,img_b)
    assert bpy.data.images.get(obj.data.name+"_AdaptCDT_mat0_FullN") is not None
    assert bpy.data.images.get(obj.data.name+"_AdaptCDT_mat2_ResidualN") is not None

    # Repeated Generate uses the original material/UV data; the group is
    # reconfigured rather than accumulating additional displacement branches.
    n=len(obj.data.polygons)
    rep=generate.generate(bpy.context,[obj])[0]
    assert rep["status"]=="generated" and len(obj.data.polygons)==n
    assert_native(obj,img_a,img_b)
    assert bpy.ops.adaptcdt.restore()=={"FINISHED"}
    assert np.array_equal(coords(obj.data),original_pos)
    assert list(obj.data.materials)==original_slots
    for name,uv in uvs(obj.data).items():
        np.testing.assert_array_equal(uv,original_layers[name])
    assert obj.data.uv_layers.active.name=="UV_B" and obj.data.uv_layers["UV_A"].active_render
    assert obj.adaptcdt.source_mesh is None and obj.modifiers.get(gn.MODIFIER_NAME) is None
    assert list(other.data.materials)==other_slots and np.array_equal(coords(other.data),other_pos)
    for name,uv in uvs(other.data).items():
        np.testing.assert_array_equal(uv,other_layers[name])
    assert other.adaptcdt.source_mesh is None and other.modifiers.get(gn.MODIFIER_NAME) is None
    assert linked(mat_a) and linked(mat_b)

    # A true auxiliary UV seam incompatible with the merged displacement
    # chart must be skipped before any material copy, backup or mesh write.
    bad=make_obj("Multi_non_affine",mat_a,mat_b,non_affine=True)
    select(bad)
    before=coords(bad.data)
    before_uv=uvs(bad.data)
    rep=generate.generate(bpy.context,[bad])[0]
    assert rep["status"]=="skipped" and "unsupported auxiliary UV layer" in rep["skip_reason"],rep
    assert rep["engine_stats"]=={} and np.array_equal(coords(bad.data),before)
    for name,uv in uvs(bad.data).items():
        np.testing.assert_array_equal(uv,before_uv[name])
    assert bad.adaptcdt.source_mesh is None and bad.modifiers.get(gn.MODIFIER_NAME) is None
    assert bad.data.materials[0]==mat_a and bad.data.materials[2]==mat_b
    assert linked(mat_a) and linked(mat_b)
    print("RESULT MATERIAL DISPLACEMENT ALL PASSED",flush=True)


with TemporaryDirectory(prefix="adaptcdt_materials_") as directory:
    run(directory)
faulthandler.cancel_dump_traceback_later()
