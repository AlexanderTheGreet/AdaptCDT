"""Conservative shader displacement discovery.

The native GN path can reproduce affine scalar transformations of one
linearly sampled periodic grayscale image exactly (up to float precision).
Do not silently approximate nonlinear, procedural, animated or unsupported
texture-coordinate chains. Discovery is read-only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


class UnsupportedDisplacement(ValueError):
    """A material/object cannot be represented by this milestone."""


@dataclass(frozen=True)
class Height:
    image: object
    uv_name: str
    a: float
    b: float
    lo: float
    hi: float

    def range(self):
        x, y = self.a*self.lo+self.b, self.a*self.hi+self.b
        return min(x,y), max(x,y)

    def affine(self, a, b):
        a, b = float(a), float(b)
        if not math.isfinite(a) or not math.isfinite(b):
            raise UnsupportedDisplacement("non-finite height transform")
        return Height(self.image,self.uv_name,a*self.a,a*self.b+b,self.lo,self.hi)


@dataclass(frozen=True)
class Displacement:
    height: Height
    scale: float
    midlevel: float
    space: str
    mode: str

    def signature(self):
        h = self.height
        return (h.image.as_pointer(), h.uv_name, h.a, h.b,
                self.scale, self.midlevel, self.space, self.mode)

    def describe(self):
        h = self.height
        return {"mode": self.mode, "image": h.image.name, "uv_map": h.uv_name,
                "height_a": h.a, "height_b": h.b, "scale": self.scale,
                "midlevel": self.midlevel, "space": self.space}

    def world_height(self, object_scale):
        # Preserve the existing manual meaning (meters). For automatic
        # analysis consider both peak displacement and height variation.
        if self.mode == "manual":
            return abs(self.scale)
        lo, hi = self.height.range()
        amplitude = max(hi-lo,abs(lo-self.midlevel),abs(hi-self.midlevel))
        return abs(self.scale)*amplitude*(object_scale if self.space == "OBJECT" else 1.0)

    def local_strength(self, object_scale):
        return self.scale if self.space == "OBJECT" else self.scale/object_scale


def _error(node, message):
    return UnsupportedDisplacement(f"{node.name} ({node.bl_idname}): {message}")


def _source(socket):
    links = list(socket.links)
    if not links:
        return None
    if len(links) != 1:
        raise UnsupportedDisplacement("ambiguous socket links")
    link = links[0]
    if not link.is_valid or getattr(link,"is_muted",False):
        raise UnsupportedDisplacement("invalid or muted socket link")
    return link.from_socket


def _unreroute(socket, seen=None):
    seen = set() if seen is None else seen
    out = _source(socket)
    while out is not None and out.node.bl_idname == "NodeReroute":
        node = out.node
        key = node.as_pointer()
        if key in seen or len(seen) >= 128:
            raise _error(node,"cyclic or excessively deep reroute chain")
        seen.add(key)
        out = _source(node.inputs[0])
        if out is None:
            raise _error(node,"unconnected reroute")
    return out


def _constant(socket):
    if socket.is_linked:
        raise UnsupportedDisplacement(f"linked {socket.name} is not a static scalar")
    try:
        v = float(socket.default_value)
    except (TypeError,ValueError,AttributeError) as e:
        raise UnsupportedDisplacement(f"{socket.name} is not a static scalar") from e
    if not math.isfinite(v):
        raise UnsupportedDisplacement(f"non-finite {socket.name}")
    return v


def _uv_name(node,mesh):
    render = next((uv.name for uv in mesh.uv_layers if uv.active_render),None)
    if render is None and mesh.uv_layers.active:
        render = mesh.uv_layers.active.name
    out = _unreroute(node.inputs["Vector"])
    if out is None:
        name = render
    elif out.node.bl_idname == "ShaderNodeUVMap" and not out.node.mute:
        if getattr(out.node,"from_instancer",False):
            raise _error(out.node,"instancer UVs are unsupported")
        name = out.node.uv_map or render
    elif out.node.bl_idname == "ShaderNodeTexCoord" and out.name == "UV" and not out.node.mute:
        if getattr(out.node,"from_instancer",False):
            raise _error(out.node,"instancer UVs are unsupported")
        name = render
    else:
        raise _error(node,"unsupported Vector source; use direct UV or UV Map")
    if not name or mesh.uv_layers.get(name) is None:
        raise _error(node,"required UV map is missing")
    return name


def _image_range(img,cache):
    key = img.as_pointer()
    if key in cache:
        return cache[key]
    if img.source not in {"FILE","GENERATED"} or img.type != "IMAGE":
        raise UnsupportedDisplacement(f"{img.name}: unsupported image source (UDIM/movie/sequence/etc.)")
    if img.colorspace_settings.name != "Non-Color":
        raise UnsupportedDisplacement(f"{img.name}: height image must use Non-Color")
    w,h = img.size
    if w <= 0 or h <= 0:
        raise UnsupportedDisplacement(f"{img.name}: missing image pixels")
    rgba = np.empty(w*h*4,np.float32)
    img.pixels.foreach_get(rgba)
    rgba = rgba.reshape(-1,4)
    if not np.isfinite(rgba).all():
        raise UnsupportedDisplacement(f"{img.name}: non-finite image pixels")
    # RGB->scalar conversion is renderer/color-management dependent for
    # colored images. Equal RGB components make it unambiguous. Reject
    # transparency as well (premultiplication differs across image modes).
    if not (np.all(rgba[:,0] == rgba[:,1]) and np.all(rgba[:,0] == rgba[:,2])
            and np.all(rgba[:,3] == 1.0)):
        raise UnsupportedDisplacement(f"{img.name}: automatic height requires opaque grayscale RGB")
    lo,hi = float(rgba[:,0].min()),float(rgba[:,0].max())
    cache[key]=(lo,hi)
    return lo,hi


def _height(socket,mesh,cache,seen=None):
    seen = set() if seen is None else set(seen)
    out = _unreroute(socket,seen)
    if out is None:
        raise UnsupportedDisplacement(f"{socket.name}: no height texture connection")
    node = out.node
    key = node.as_pointer()
    if key in seen or len(seen) >= 128:
        raise _error(node,"cyclic or excessively deep height chain")
    seen.add(key)
    if node.mute:
        raise _error(node,"muted nodes are unsupported")
    kind = node.bl_idname
    read = lambda sock: _height(sock,mesh,cache,seen)
    if kind == "ShaderNodeTexImage":
        if out.name != "Color" or node.image is None:
            raise _error(node,"requires Image Texture Color output")
        if node.projection != "FLAT" or node.extension != "REPEAT" or node.interpolation != "Linear":
            raise _error(node,"requires Flat / Repeat / Linear image sampling")
        lo,hi = _image_range(node.image,cache)
        return Height(node.image,_uv_name(node,mesh),1.,0.,lo,hi)
    if kind == "ShaderNodeRGBToBW":
        return read(node.inputs[0])
    if kind == "ShaderNodeMath":
        op = node.operation
        count = {"ADD":2,"SUBTRACT":2,"MULTIPLY":2,"DIVIDE":2,"MULTIPLY_ADD":3}.get(op)
        if count is None:
            raise _error(node,f"non-affine Math operation {op}")
        inputs = list(node.inputs)[:count]
        linked = [i for i,s in enumerate(inputs) if s.is_linked]
        if len(linked) != 1:
            raise _error(node,"requires exactly one texture-dependent Math input")
        i = linked[0]
        h = read(inputs[i])
        vals = [None if j == i else _constant(s) for j,s in enumerate(inputs)]
        if op == "ADD":
            h = h.affine(1.,vals[1-i])
        elif op == "SUBTRACT":
            h = h.affine(1.,-vals[1]) if i == 0 else h.affine(-1.,vals[0])
        elif op == "MULTIPLY":
            h = h.affine(vals[1-i],0.)
        elif op == "DIVIDE":
            if i != 0 or vals[1] == 0.0:
                raise _error(node,"division requires a nonzero constant denominator")
            h = h.affine(1./vals[1],0.)
        else:
            if i == 0:
                h = h.affine(vals[1],vals[2])
            elif i == 1:
                h = h.affine(vals[0],vals[2])
            else:
                h = h.affine(1.,vals[0]*vals[1])
        if node.use_clamp:
            lo,hi = h.range()
            if lo < 0.0 or hi > 1.0:
                raise _error(node,"Math clamp is active over image range (non-affine)")
        return h
    if kind == "ShaderNodeMapRange":
        if node.data_type != "FLOAT" or node.interpolation_type != "LINEAR":
            raise _error(node,"requires scalar linear Map Range")
        h = read(node.inputs["Value"])
        f0,f1,t0,t1 = (_constant(node.inputs[n]) for n in ("From Min","From Max","To Min","To Max"))
        if f0 == f1:
            raise _error(node,"zero Map Range input interval")
        lo,hi = h.range()
        if node.clamp and (lo < min(f0,f1) or hi > max(f0,f1)):
            raise _error(node,"Map Range clamp is active over image range (non-affine)")
        a = (t1-t0)/(f1-f0)
        return h.affine(a,t0-a*f0)
    if kind == "ShaderNodeValToRGB":
        ramp = node.color_ramp
        if out.name != "Color" or ramp.interpolation != "LINEAR" or ramp.color_mode != "RGB" or len(ramp.elements) != 2:
            raise _error(node,"requires two-stop linear RGB Color Ramp")
        e0,e1 = ramp.elements
        c0,c1 = tuple(e0.color),tuple(e1.color)
        if not (c0[0] == c0[1] == c0[2] and c1[0] == c1[1] == c1[2] and c0[3] == c1[3] == 1.0):
            raise _error(node,"Color Ramp stops must be opaque grayscale")
        h = read(node.inputs["Fac"])
        lo,hi = h.range()
        if e1.position <= e0.position or lo < e0.position or hi > e1.position:
            raise _error(node,"Color Ramp extrapolation/clamping is non-affine")
        a = (c1[0]-c0[0])/(e1.position-e0.position)
        return h.affine(a,c0[0]-a*e0.position)
    raise _error(node,"unsupported height node")


def discover_material(mat,mesh,cache=None):
    cache = {} if cache is None else cache
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        raise UnsupportedDisplacement("no node material")
    tree = mat.node_tree
    if tree.animation_data and (tree.animation_data.action or len(tree.animation_data.drivers)
                                or len(tree.animation_data.nla_tracks)):
        raise UnsupportedDisplacement("animated/driven material node tree")
    active = [n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output]
    if len(active) != 1:
        raise UnsupportedDisplacement("requires exactly one active Material Output; renderer-specific outputs unsupported")
    node = active[0]
    out = _unreroute(node.inputs["Displacement"])
    if out is None:
        raise UnsupportedDisplacement("active Material Output has no displacement connection")
    disp = out.node
    if disp.bl_idname != "ShaderNodeDisplacement" or disp.mute or out.name != "Displacement":
        raise _error(disp,"requires scalar Displacement node")
    if disp.inputs["Normal"].is_linked:
        raise _error(disp,"custom displacement normal unsupported")
    scale = _constant(disp.inputs["Scale"])
    mid = _constant(disp.inputs["Midlevel"])
    if scale == 0.0 or not 0.0 <= mid <= 1.0 or disp.space not in {"OBJECT","WORLD"}:
        raise _error(disp,"requires nonzero scale, midlevel in [0,1], Object or World space")
    h = _height(disp.inputs["Height"],mesh,cache)
    if h.a == 0.0 or h.lo == h.hi or not all(math.isfinite(v) for v in (h.a,h.b,*h.range())):
        raise _error(disp,"constant or non-finite displacement height")
    return Displacement(h,scale,mid,disp.space,"auto")


@dataclass(frozen=True)
class MaterialDisplacements:
    """Heterogeneous, independently validated shader specs, by material slot."""
    materials: dict
    mode = "auto_multi"

    def signature(self):
        return tuple((i,s.signature()) for i,s in sorted(self.materials.items()))

    def describe(self):
        return {"mode":self.mode,"materials":{i:s.describe() for i,s in sorted(self.materials.items())}}

    def world_height(self,object_scale):
        return max(s.world_height(object_scale) for s in self.materials.values())


def discover_object(obj,mesh,cache,allow_multi=False):
    settings = obj.adaptcdt
    if any(slot.link != "DATA" for slot in obj.material_slots):
        raise UnsupportedDisplacement("object-linked material slots require separate handling")
    used = sorted({p.material_index for p in mesh.polygons})
    if not used:
        raise UnsupportedDisplacement("mesh has no polygons")
    if settings.disp_image is not None:
        # Assigning a manual image is the explicit, legacy-compatible override.
        # It intentionally applies one map to ALL used slots, including
        # different materials; this is reported, not an automatic fallback.
        layer = mesh.uv_layers.get(settings.uv_map) if settings.uv_map else mesh.uv_layers.active
        if layer is None:
            raise UnsupportedDisplacement("manual override UV map is missing")
        h = Height(settings.disp_image,layer.name,1.,0.,0.,1.)
        return Displacement(h,float(settings.disp_height_m),float(settings.midlevel),"WORLD","manual")
    found = []
    failures = []
    for i in used:
        mat = mesh.materials[i] if i < len(mesh.materials) else None
        label = f"slot {i} ({mat.name if mat else 'empty'})"
        try:
            found.append((i,discover_material(mat,mesh,cache)))
        except UnsupportedDisplacement as e:
            failures.append(f"{label}: {e}")
    if failures:
        raise UnsupportedDisplacement("; ".join(failures))
    first = found[0][1]
    if settings.uv_map and any(settings.uv_map != s.height.uv_name for _,s in found):
        raise UnsupportedDisplacement("manual UV override differs from shader UV; assign manual displacement image to override")
    if any(s.signature() != first.signature() for _,s in found[1:]):
        if not allow_multi:
            raise UnsupportedDisplacement("different displacement image, UV or transform across used material slots; "
                                          "per-material displacement requires QEM")
        if len(found)>64:
            raise UnsupportedDisplacement("more than 64 used material slots in multi-material displacement")
        if any(i>65535 for i,_ in found):
            raise UnsupportedDisplacement("material slot outside native uint16 range")
        return MaterialDisplacements(dict(found))
    return first


def uniform_object_scale(matrix):
    sv = np.linalg.svd(np.asarray(matrix,dtype=np.float64)[:3,:3],compute_uv=False)
    if sv[-1] <= 0.0 or sv[0]-sv[-1] > 1e-5*sv[0]:
        raise UnsupportedDisplacement("automatic shader displacement requires uniform nonzero object scale")
    if np.linalg.det(np.asarray(matrix)[:3,:3]) <= 0:
        raise UnsupportedDisplacement("automatic shader displacement requires non-mirrored object transform")
    return float(sv.mean())


COPY_TAG = "_adaptcdt_displacement_copy"


def disabled_materials(source, used):
    """Return original slots with private copies of used linked materials.
    Only copies are disconnected. The original source slots and links are
    never modified, even when the material has other scene users.
    """
    materials = list(source.materials)
    copies = {}
    for i in sorted(used):
        if i >= len(materials):
            continue
        mat = materials[i]
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        if not any(n.bl_idname == "ShaderNodeOutputMaterial" and n.inputs["Displacement"].is_linked
                   for n in mat.node_tree.nodes):
            continue
        key = mat.as_pointer()
        if key not in copies:
            copy = mat.copy()
            if copy.node_tree is None or copy.node_tree == mat.node_tree:
                raise RuntimeError("material copy did not isolate its node tree")
            copy.name = mat.name + "_AdaptCDT"
            copy.use_fake_user = False
            copy[COPY_TAG] = True
            for n in copy.node_tree.nodes:
                if n.bl_idname == "ShaderNodeOutputMaterial":
                    for link in list(n.inputs["Displacement"].links):
                        copy.node_tree.links.remove(link)
            copies[key] = copy
        materials[i] = copies[key]
    return materials


def assign_materials(mesh,materials):
    if len(mesh.materials) != len(materials):
        raise RuntimeError("AdaptCDT material slot count changed")
    for i,mat in enumerate(materials):
        if mesh.materials[i] != mat:
            mesh.materials[i] = mat


def cleanup_copies(bpy, candidates):
    for mat in candidates:
        if mat is not None and mat.users == 0 and mat.get(COPY_TAG,False):
            bpy.data.materials.remove(mat)
