"""Mesh <-> NumPy transfer, SOURCE backup and in-place replacement (ARCHITECTURE §7)."""
from __future__ import annotations

import numpy as np

MASK_ATTR = "disp_mask"
MATERIAL_ROUTE_ATTR = "_adaptcdt_material_route"


def source_name(mesh_name: str) -> str:
    return mesh_name + "_SOURCE"


def base_name(name: str) -> str:
    return name[:-len("_SOURCE")] if name.endswith("_SOURCE") else name


def ensure_source(bpy, objects):
    """Return the shared SOURCE mesh for objects that share one mesh; create it if missing.
    The SOURCE is a hidden-by-fake-user copy and is pointed to by every object's settings."""
    existing = next((o.adaptcdt.source_mesh for o in objects if o.adaptcdt.source_mesh), None)
    if existing is not None:
        source = existing
    else:
        data = objects[0].data
        source = data.copy()
        source.name = source_name(data.name)
        source.use_fake_user = True
    for o in objects:
        o.adaptcdt.source_mesh = source
    return source


def uv_layer_of(mesh, name: str = ""):
    layer = mesh.uv_layers.get(name) if name else mesh.uv_layers.active
    return layer


def read_arrays(mesh, uv_name: str = ""):
    """Flat NumPy arrays in the ENGINE_SPEC §2 layout (no BMesh)."""
    layer = uv_layer_of(mesh, uv_name)
    if layer is None:
        raise ValueError(f"mesh '{mesh.name}' has no UV map")
    n, l, p = len(mesh.vertices), len(mesh.loops), len(mesh.polygons)
    pos = np.empty(n * 3, np.float32)
    mesh.vertices.foreach_get("co", pos)
    nrm = np.empty(n * 3, np.float32)
    mesh.vertex_normals.foreach_get("vector", nrm)
    lv = np.empty(l, np.int32)
    mesh.loops.foreach_get("vertex_index", lv)
    uv = np.empty(l * 2, np.float32)
    try:
        layer.uv.foreach_get("vector", uv)
    except Exception:  # pragma: no cover  (older API)
        layer.data.foreach_get("uv", uv)
    starts = np.empty(p, np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    totals = np.diff(np.append(starts, l)).astype(np.uint32) if p else np.zeros(0, np.uint32)
    mats = np.empty(p, np.int32)
    mesh.polygons.foreach_get("material_index", mats)
    return dict(
        positions=pos.reshape(n, 3),
        normals=nrm.reshape(n, 3),
        loop_verts=lv.astype(np.uint32),
        loop_uvs=uv.reshape(l, 2),
        poly_starts=starts.astype(np.uint32),
        poly_totals=totals,
        poly_mat_ids=mats.clip(0, 65535).astype(np.uint16),
    )


def read_material_arrays(mesh,specs):
    """Use each polygon's shader UV for QEM, retain every named UV layer.

    The native engine validates whether the auxiliary layers can be
    reconstructed affinely in each merged region, before changing Blender.
    """
    names = {i:s.height.uv_name for i,s in specs.items()}
    arrays = read_arrays(mesh,next(iter(names.values())))
    layers = {}
    for layer in mesh.uv_layers:
        uv = np.empty(len(mesh.loops)*2,np.float32)
        try:
            layer.uv.foreach_get("vector",uv)
        except Exception:
            layer.data.foreach_get("uv",uv)
        layers[layer.name] = uv.reshape(-1,2)
    if MATERIAL_ROUTE_ATTR in mesh.attributes:
        raise ValueError(f"SOURCE already contains reserved attribute {MATERIAL_ROUTE_ATTR}")
    if any(p.material_index>65535 for p in mesh.polygons):
        raise ValueError("material slot outside native uint16 range")
    loop_mats = np.repeat(arrays["poly_mat_ids"],arrays["poly_totals"].astype(np.int64))
    selected = np.empty_like(arrays["loop_uvs"])
    for i,name in names.items():
        pick = loop_mats==i
        selected[pick] = layers[name][pick]
    if set(int(i) for i in np.unique(loop_mats))!=set(names):
        raise ValueError("displacement material/face mismatch")
    arrays["loop_uvs"] = selected
    return arrays,layers


def material_route(out,slots):
    """Explicit point-domain routing. Mixed-material welded points use the
    final (zero displacement) switch slot; do not average integer indices.
    """
    n = len(out["out_positions"])
    lv = np.asarray(out["out_loop_verts"],dtype=np.int64)
    mats = np.asarray(out["out_poly_mat_ids"],dtype=np.int64)
    keys = np.asarray(slots,dtype=np.int64)
    route = np.searchsorted(keys,mats)
    if np.any(route>=len(keys)) or np.any(keys[route]!=mats):
        raise ValueError("unknown material index in native output")
    low = np.full(n,len(keys),np.int32)
    high = np.full(n,-1,np.int32)
    per_loop = np.repeat(route,3)
    np.minimum.at(low,lv,per_loop)
    np.maximum.at(high,lv,per_loop)
    if np.any(high<0):
        raise ValueError("unreferenced vertex in native material output")
    mixed = low!=high
    if np.any(np.asarray(out["out_disp_mask"])[mixed]!=0.0):
        raise ValueError("mixed material vertex was not locked by native core")
    low[mixed] = len(keys)
    return low


def source_is_flat_shaded(mesh) -> bool:
    attr = mesh.attributes.get("sharp_face")
    if attr is None or len(mesh.polygons) == 0:
        return False
    v = np.empty(len(mesh.polygons), np.bool_)
    attr.data.foreach_get("value", v)
    return bool(v.all())


def write_geometry(mesh, out: dict, uv_name: str, flat: bool = False):
    """Replace the geometry of `mesh` in place (keeps materials, name, users, custom props)."""
    pos = np.ascontiguousarray(out["out_positions"], np.float32)
    lv = np.ascontiguousarray(out["out_loop_verts"], np.int32)
    uvs = np.ascontiguousarray(out["out_loop_uvs"], np.float32)
    mats = np.ascontiguousarray(out["out_poly_mat_ids"], np.int32)
    mask = np.ascontiguousarray(out["out_disp_mask"], np.float32)
    nv, nl, nt = len(pos), len(lv), len(mats)

    mesh.clear_geometry()
    mesh.vertices.add(nv)
    mesh.vertices.foreach_set("co", pos.ravel())
    mesh.loops.add(nl)
    mesh.loops.foreach_set("vertex_index", lv)
    mesh.polygons.add(nt)
    mesh.polygons.foreach_set("loop_start", np.arange(0, nl, 3, dtype=np.int32))
    mesh.polygons.foreach_set("material_index", mats)

    layers = out.get("_named_uv_layers",{uv_name or "UVMap":uvs})
    for name,values in layers.items():
        layer = mesh.uv_layers.new(name=name)
        values = np.ascontiguousarray(values,np.float32)
        try:
            layer.uv.foreach_set("vector",values.ravel())
        except Exception:
            layer.data.foreach_set("uv",values.ravel())
    if "_active_uv" in out and out["_active_uv"] in layers:
        mesh.uv_layers.active_index = list(layers).index(out["_active_uv"])
    if "_render_uv" in out and out["_render_uv"] in layers:
        mesh.uv_layers[out["_render_uv"]].active_render = True
    if "_material_route" in out:
        route = mesh.attributes.new(MATERIAL_ROUTE_ATTR,"INT","POINT")
        route.data.foreach_set("value",np.ascontiguousarray(out["_material_route"],np.int32))

    attr = mesh.attributes.new(MASK_ATTR, "FLOAT", "POINT")
    attr.data.foreach_set("value", mask)

    mesh.update(calc_edges=True)
    if flat:
        sharp = mesh.attributes.new("sharp_face", "BOOLEAN", "FACE")
        sharp.data.foreach_set("value", np.ones(nt, np.bool_))
    mesh.update()


def new_lod_mesh(bpy, name: str, source_mesh, out: dict, uv_name: str, flat: bool):
    existing = bpy.data.meshes.get(name)
    mesh = existing if existing else bpy.data.meshes.new(name)
    if not existing:
        for m in source_mesh.materials:
            mesh.materials.append(m)
    write_geometry(mesh, out, uv_name, flat)
    return mesh
