"""Mesh <-> NumPy transfer, SOURCE backup and in-place replacement (ARCHITECTURE §7)."""
from __future__ import annotations

import numpy as np

MASK_ATTR = "disp_mask"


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

    layer = mesh.uv_layers.new(name=uv_name or "UVMap")
    try:
        layer.uv.foreach_set("vector", uvs.ravel())
    except Exception:  # pragma: no cover
        layer.data.foreach_set("uv", uvs.ravel())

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
