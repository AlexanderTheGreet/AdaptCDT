"""Native `Adaptive_LOD_Switch` Geometry Nodes group (ARCHITECTURE §5.2).

Index Switch (LOD) -> Set Position (Normal * (map - mid) * Strength * fade * disp_mask)
-> Store Named Attribute `disp_fade` (single source of truth for the shader).
"""
from __future__ import annotations

GROUP_NAME = "Adaptive_LOD_Switch"
MODIFIER_NAME = "Adaptive_LOD_Switch"
MAX_SLOTS = 6                 # slot 0 = the object's own mesh, slots 1..5 = helper LOD objects
FADE_ATTR = "disp_fade"


def _sock(iface, name, kind, default=None, mn=None, mx=None, in_out="INPUT"):
    s = iface.new_socket(name=name, in_out=in_out, socket_type=kind)
    if default is not None:
        s.default_value = default
    if mn is not None:
        s.min_value = mn
    if mx is not None:
        s.max_value = mx
    return s


def build_group(bpy, name=GROUP_NAME):
    """Image and LOD-object references live on the nodes (not as group sockets): Blender 5.3
    hangs when ID-pointer *modifier inputs* are assigned, and node-level references are the
    most portable representation anyway. One group copy therefore exists per source mesh."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.use_fake_user = True
    iface = ng.interface
    _sock(iface, "Geometry", "NodeSocketGeometry")
    _sock(iface, "LOD_Slot", "NodeSocketInt", 0, 0, MAX_SLOTS - 1)
    _sock(iface, "Strength", "NodeSocketFloat", 0.05)
    _sock(iface, "Midlevel", "NodeSocketFloat", 0.5, 0.0, 1.0)
    _sock(iface, "Fade_Start", "NodeSocketFloat", 20.0, 0.0)
    _sock(iface, "Fade_End", "NodeSocketFloat", 60.0, 0.0)
    _sock(iface, "Min_Fade_Floor", "NodeSocketFloat", 0.0, 0.0, 1.0)
    _sock(iface, "Displacement_Enabled", "NodeSocketBool", True)
    _sock(iface, "Geometry", "NodeSocketGeometry", in_out="OUTPUT")

    nodes, links = ng.nodes, ng.links
    N = lambda t, x, y: _node(nodes, t, x, y)
    gin = N("NodeGroupInput", -1400, 0)
    gout = N("NodeGroupOutput", 1200, 0)

    # ── LOD switch ──
    sw = N("GeometryNodeIndexSwitch", -700, 300)
    sw.data_type = "GEOMETRY"
    while len(sw.index_switch_items) < MAX_SLOTS:
        sw.index_switch_items.new()
    links.new(gin.outputs["LOD_Slot"], sw.inputs[0])
    links.new(gin.outputs["Geometry"], sw.inputs[1])
    for i in range(1, MAX_SLOTS):
        oi = N("GeometryNodeObjectInfo", -1000, 600 - i * 170)
        oi.transform_space = "ORIGINAL"
        oi.name = f"LOD_Info_{i}"
        links.new(oi.outputs["Geometry"], sw.inputs[1 + i])

    # ── distance fade ──
    cam = N("GeometryNodeInputActiveCamera", -1300, -300)
    cam_info = N("GeometryNodeObjectInfo", -1100, -300)
    cam_info.transform_space = "RELATIVE"   # camera location in the modifier object's local space
    links.new(cam.outputs["Active Camera"], cam_info.inputs["Object"])
    pos = N("GeometryNodeInputPosition", -1100, -500)
    dist = N("ShaderNodeVectorMath", -900, -400)
    dist.operation = "DISTANCE"
    links.new(pos.outputs["Position"], dist.inputs[0])
    links.new(cam_info.outputs["Location"], dist.inputs[1])
    selfo = N("GeometryNodeSelfObject", -1100, -700)
    self_info = N("GeometryNodeObjectInfo", -900, -700)
    self_info.transform_space = "ORIGINAL"
    links.new(selfo.outputs["Self Object"], self_info.inputs["Object"])
    sx = N("ShaderNodeSeparateXYZ", -700, -700)
    links.new(self_info.outputs["Scale"], sx.inputs[0])
    dist_w = N("ShaderNodeMath", -500, -400)
    dist_w.operation = "MULTIPLY"
    links.new(dist.outputs["Value"], dist_w.inputs[0])
    links.new(sx.outputs["X"], dist_w.inputs[1])
    mr = N("ShaderNodeMapRange", -300, -400)
    mr.data_type = "FLOAT"
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    links.new(dist_w.outputs[0], mr.inputs["Value"])
    links.new(gin.outputs["Fade_Start"], mr.inputs["From Min"])
    links.new(gin.outputs["Fade_End"], mr.inputs["From Max"])
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    fade = N("ShaderNodeMath", -100, -400)
    fade.operation = "MAXIMUM"
    links.new(mr.outputs["Result"], fade.inputs[0])
    links.new(gin.outputs["Min_Fade_Floor"], fade.inputs[1])

    # ── displacement ──
    uv = N("GeometryNodeInputNamedAttribute", -1100, 100)
    uv.data_type = "FLOAT_VECTOR"
    uv.name = "UV_Attribute"
    tex = N("GeometryNodeImageTexture", -900, 100)
    tex.interpolation = "Linear"
    tex.extension = "REPEAT"
    tex.name = "Displacement_Texture"
    links.new(uv.outputs["Attribute"], tex.inputs["Vector"])
    sep = N("FunctionNodeSeparateColor", -700, 100)
    sep.name = "Height_Channels"
    links.new(tex.outputs["Color"], sep.inputs[0])
    sub = N("ShaderNodeMath", -500, 100)
    sub.name = "Height_Midlevel"
    sub.operation = "SUBTRACT"
    links.new(sep.outputs["Red"], sub.inputs[0])
    links.new(gin.outputs["Midlevel"], sub.inputs[1])
    mul_s = N("ShaderNodeMath", -300, 100)
    mul_s.operation = "MULTIPLY"
    links.new(sub.outputs[0], mul_s.inputs[0])
    links.new(gin.outputs["Strength"], mul_s.inputs[1])
    mul_f = N("ShaderNodeMath", -100, 100)
    mul_f.name = "Height_Fade"
    mul_f.operation = "MULTIPLY"
    links.new(mul_s.outputs[0], mul_f.inputs[0])
    links.new(fade.outputs[0], mul_f.inputs[1])
    mask = N("GeometryNodeInputNamedAttribute", -300, -100)
    mask.data_type = "FLOAT"
    mask.inputs["Name"].default_value = "disp_mask"
    mul_m = N("ShaderNodeMath", 100, 100)
    mul_m.operation = "MULTIPLY"
    links.new(mul_f.outputs[0], mul_m.inputs[0])
    links.new(mask.outputs["Attribute"], mul_m.inputs[1])
    normal = N("GeometryNodeInputNormal", 100, -100)
    off = N("ShaderNodeVectorMath", 300, 100)
    off.operation = "SCALE"
    links.new(normal.outputs["Normal"], off.inputs[0])
    links.new(mul_m.outputs[0], off.inputs["Scale"])

    sp = N("GeometryNodeSetPosition", 550, 250)
    links.new(sw.outputs[0], sp.inputs["Geometry"])
    links.new(gin.outputs["Displacement_Enabled"], sp.inputs["Selection"])
    links.new(off.outputs["Vector"], sp.inputs["Offset"])

    store = N("GeometryNodeStoreNamedAttribute", 850, 250)
    store.data_type = "FLOAT"
    store.domain = "POINT"
    store.inputs["Name"].default_value = FADE_ATTR
    links.new(sp.outputs["Geometry"], store.inputs["Geometry"])
    links.new(fade.outputs[0], store.inputs["Value"])
    links.new(store.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _node(nodes, idname, x, y):
    n = nodes.new(idname)
    n.location = (x, y)
    return n


def ensure_group(bpy, name=GROUP_NAME):
    return bpy.data.node_groups.get(name) or build_group(bpy, name)


def configure_group(ng, image, slot_objects, uv_name="UVMap", height_a=1.0, height_b=0.0):
    """Assign the displacement image and helper LOD objects (slot -> object) on the nodes."""
    ng.nodes["Displacement_Texture"].inputs["Image"].default_value = image
    ng.nodes["UV_Attribute"].inputs["Name"].default_value = uv_name
    # A per-mesh native affine stage, shared by every LOD. Existing .blend
    # groups remain usable: discover the old Separate Color/Subtract chain
    # instead of replacing its sockets (which would break keyed inputs).
    affine = ng.nodes.get("Height_Affine")
    if affine is None and (height_a != 1.0 or height_b != 0.0):
        sep = ng.nodes.get("Height_Channels")
        if sep is None:
            tex = ng.nodes["Displacement_Texture"]
            sep = next((l.to_node for l in tex.outputs["Color"].links
                        if l.to_node.bl_idname == "FunctionNodeSeparateColor"), None)
        if sep is None:
            raise RuntimeError("AdaptCDT GN height channel node missing")
        sub = ng.nodes.get("Height_Midlevel")
        if sub is None:
            sub = next((l.to_node for l in sep.outputs["Red"].links
                        if l.to_node.bl_idname == "ShaderNodeMath" and l.to_node.operation == "SUBTRACT"), None)
        if sub is None:
            raise RuntimeError("AdaptCDT GN height subtraction node missing")
        affine = ng.nodes.new("ShaderNodeMath")
        affine.name = "Height_Affine"
        affine.label = "Shader height: a × image + b"
        affine.operation = "MULTIPLY_ADD"
        affine.location = (-600, -50)
        ng.links.new(sep.outputs["Red"], affine.inputs[0])
        ng.links.new(affine.outputs[0], sub.inputs[0])
    if affine is not None:
        affine.inputs[1].default_value = float(height_a)
        affine.inputs[2].default_value = float(height_b)
    for i in range(1, MAX_SLOTS):
        ng.nodes[f"LOD_Info_{i}"].inputs["Object"].default_value = slot_objects.get(i)


def configure_material_group(ng,specs,slot_objects,route_attr):
    """Native float Index Switch on an explicit point attribute.

    Each branch samples its own named UV layer and image and evaluates the
    detected affine height/midlevel/scale. The shared Strength input is
    inverse object scale for WORLD branches only. Mixed-material vertices
    and Base geometry produce zero displacement (mask also enforces this).
    """
    nodes,links = ng.nodes,ng.links
    prefix = "AC_Material_"
    for n in list(nodes):
        if n.name.startswith(prefix):
            nodes.remove(n)
    gin = next(n for n in nodes if n.bl_idname=="NodeGroupInput")
    fade = nodes["Height_Fade"]
    def node(kind,name,x,y):
        n = nodes.new(kind)
        n.name = prefix+name
        n.location = (x,y)
        return n
    route = node("GeometryNodeInputNamedAttribute","Route",-1400,800)
    route.data_type = "INT"
    route.inputs["Name"].default_value = route_attr
    sw = node("GeometryNodeIndexSwitch","Switch",-300,750)
    sw.data_type = "FLOAT"
    slots = sorted(specs)
    # Final slot is always zero (mixed/ambiguous welded material vertex).
    while len(sw.index_switch_items)<len(slots)+1:
        sw.index_switch_items.new()
    links.new(route.outputs["Attribute"],sw.inputs[0])
    sw.inputs[len(slots)+1].default_value = 0.0
    for i,slot in enumerate(slots):
        s = specs[slot]
        y = 1100-i*250
        uv = node("GeometryNodeInputNamedAttribute",f"{slot}_UV",-1500,y)
        uv.data_type = "FLOAT_VECTOR"
        uv.inputs["Name"].default_value = s.height.uv_name
        tex = node("GeometryNodeImageTexture",f"{slot}_Image",-1300,y)
        tex.interpolation = "Linear"
        tex.extension = "REPEAT"
        tex.inputs["Image"].default_value = s.height.image
        links.new(uv.outputs["Attribute"],tex.inputs["Vector"])
        sep = node("FunctionNodeSeparateColor",f"{slot}_Channels",-1100,y)
        links.new(tex.outputs["Color"],sep.inputs[0])
        transform = node("ShaderNodeMath",f"{slot}_Height",-900,y)
        transform.operation = "MULTIPLY_ADD"
        links.new(sep.outputs["Red"],transform.inputs[0])
        transform.inputs[1].default_value = s.height.a
        transform.inputs[2].default_value = s.height.b-s.midlevel
        strength = node("ShaderNodeMath",f"{slot}_Scale",-700,y)
        strength.operation = "MULTIPLY"
        links.new(transform.outputs[0],strength.inputs[0])
        strength.inputs[1].default_value = s.scale
        result = strength.outputs[0]
        if s.space=="WORLD":
            convert = node("ShaderNodeMath",f"{slot}_World",-500,y)
            convert.operation = "MULTIPLY"
            links.new(result,convert.inputs[0])
            links.new(gin.outputs["Strength"],convert.inputs[1])
            result = convert.outputs[0]
        links.new(result,sw.inputs[i+1])
    links.new(sw.outputs[0],fade.inputs[0])
    for i in range(1,MAX_SLOTS):
        nodes[f"LOD_Info_{i}"].inputs["Object"].default_value = slot_objects.get(i)


def socket_ids(ng):
    """name -> identifier for the group's input sockets (used as modifier keys)."""
    out = {}
    for item in ng.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT":
            out[item.name] = item.identifier
    return out


def ensure_modifier(obj, ng):
    mod = obj.modifiers.get(MODIFIER_NAME)
    if mod is None:
        mod = obj.modifiers.new(MODIFIER_NAME, "NODES")
    if mod.node_group != ng:   # re-assigning resets all modifier inputs
        mod.node_group = ng
    return mod



# -- modifier input access --
# Blender 5.x: `mod.properties.inputs[id]` is an ID-property group {value, type, attribute_name}
# for value sockets; older versions expose `mod[id]` directly.
def _inputs(mod):
    props = getattr(mod, "properties", None)
    return props.inputs if props is not None and hasattr(props, "inputs") else None


def set_input(mod, identifier, value):
    inp = _inputs(mod)
    if inp is None:
        mod[identifier] = value
        return
    cur = inp[identifier]
    if hasattr(cur, "keys") and "value" in cur.keys():
        cur["value"] = value
    else:
        inp[identifier] = value


def get_input(mod, identifier):
    inp = _inputs(mod)
    if inp is None:
        return mod[identifier]
    cur = inp[identifier]
    return cur["value"] if hasattr(cur, "keys") and "value" in cur.keys() else cur


def input_path(mod_name, identifier, new_api=True):
    if new_api:
        return f'modifiers["{mod_name}"].properties.inputs["{identifier}"]["value"]'
    return f'modifiers["{mod_name}"]["{identifier}"]'


def uses_new_api(mod):
    return _inputs(mod) is not None