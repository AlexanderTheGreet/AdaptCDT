"""Orchestration: Step 0 (SSE / LOD / fade) -> engine -> in-place mesh swap -> Geometry Nodes."""
from __future__ import annotations

import numpy as np

from . import anim, gn, mesh_io, scan, shader, sse

LOD_COLLECTION = "AdaptCDT_LODs"


def core():
    try:
        import adaptcdt_core
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("adaptcdt_core (compiled engine) is not installed in Blender's Python. "
                           "See README: install the wheel or use the packaged extension.") from e
    return adaptcdt_core


def image_to_array(img) -> np.ndarray:
    """[H, W] float32 height map (red channel; row 0 = v 0 = bottom, Blender pixel order)."""
    w, h = img.size
    buf = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(buf)
    return np.ascontiguousarray(buf.reshape(h, w, 4)[:, :, 0])


def _scale_of(matrix) -> float:
    m3 = matrix[:3, :3]
    return float(max(abs(np.linalg.det(m3)), 1e-18) ** (1.0 / 3.0))


def _lod_collection(bpy, scene):
    coll = bpy.data.collections.get(LOD_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(LOD_COLLECTION)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def _helper_object(bpy, scene, name, mesh):
    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, mesh)
        _lod_collection(bpy, scene).objects.link(obj)
    else:
        obj.data = mesh
    obj.hide_render = True
    obj.hide_viewport = False
    obj.hide_set(True)          # hidden in the viewport, still evaluated for Object Info
    return obj


def restore(bpy, objects):
    """Put the untouched SOURCE mesh back, remove modifiers and helper LOD data."""
    done = set()
    for o in objects:
        src = o.adaptcdt.source_mesh
        if src is None:
            continue
        mod = o.modifiers.get(gn.MODIFIER_NAME)
        if mod:
            o.modifiers.remove(mod)
        if src.name in done:
            continue
        done.add(src.name)
        base = mesh_io.base_name(src.name)
        users = [x for x in bpy.data.objects if x.type == "MESH" and x.adaptcdt.source_mesh == src]
        current = users[0].data
        restored = src.copy()
        current.name = current.name + ".adaptcdt_old"
        restored.name = base
        restored.use_fake_user = False
        for u in users:
            u.data = restored
            u.adaptcdt.source_mesh = None
        for n in list(bpy.data.objects.keys()):
            if n.startswith(base + "_LOD"):
                bpy.data.objects.remove(bpy.data.objects[n], do_unlink=True)
        for m in list(bpy.data.meshes):
            if m.name.startswith(base + "_LOD") and m.users == 0:
                bpy.data.meshes.remove(m)
        if current.users == 0:
            bpy.data.meshes.remove(current)
        bpy.data.meshes.remove(src)


def generate(context, objects, log=print):
    import bpy
    scene = context.scene
    st = scene.adaptcdt
    ac = core()
    if st.remesh_engine == "QEM" and not hasattr(ac.Params(), "use_qem"):
        raise RuntimeError("QEM selected, but the installed adaptcdt_core wheel predates QEM; rebuild/install it.")

    objs = [o for o in objects if o.type == "MESH" and o.adaptcdt.disp_image is not None]
    if not objs:
        raise RuntimeError("No mesh objects with a displacement map assigned.")

    groups: dict[int, list] = {}
    for o in objs:
        key = (o.adaptcdt.source_mesh or o.data).as_pointer()
        groups.setdefault(key, []).append(o)

    frames = scan.frame_list(scene, st.use_timeline, st.frame_step)
    snaps = scan.snapshot_scene(scene, frames, objs, st.camera_mode)
    thr, eps_px = sse.tier_table(st.max_tiers)
    base_tier = len(thr)
    reports = []

    for gobjs in groups.values():
        reports.append(_process_group(bpy, scene, st, ac, gobjs, frames, snaps, thr, eps_px, base_tier, log))
    return reports


def _process_group(bpy, scene, st, ac, gobjs, frames, snaps, thr, eps_px, base_tier, log):
    rep = gobjs[0]
    data_mesh = rep.data
    source = mesh_io.ensure_source(bpy, gobjs)
    name = mesh_io.base_name(source.name)
    uv_name = rep.adaptcdt.uv_map or (source.uv_layers.active.name if source.uv_layers.active else "")
    arrays = mesh_io.read_arrays(source, uv_name)
    flat = mesh_io.source_is_flat_shaded(source)
    n_verts = len(arrays["positions"])
    source_bounds = sse.local_aabb(arrays["positions"])
    gray = image_to_array(rep.adaptcdt.disp_image)
    if rep.adaptcdt.disp_image.colorspace_settings.name != "Non-Color":
        log(f"[AdaptCDT] warning: '{rep.adaptcdt.disp_image.name}' is not Non-Color; heights may be distorted")

    # ── Step 0: per instance, per frame ──
    inst = []
    for o in gobjs:
        s = o.adaptcdt
        samples = []
        local_ppms = []
        for snap in snaps:
            matrix = snap["mats"][o.name]
            sample = scan.object_sample(source_bounds, matrix, snap["cams"],
                                        st.grazing_k, st.frustum_margin, st.outside_min_ppm)
            sample["ppm"] *= s.priority
            sample["frame"] = snap["frame"]
            samples.append(sample)
            # Convert screen-space error to mesh-local units conservatively,
            # including anisotropic and animated instance scales.
            stretch = float(np.linalg.norm(matrix[:3, :3], ord=2))
            local_ppms.append(sample["ppm"] * stretch)
        dpx = [sample["ppm"] * s.disp_height_m for sample in samples]
        tiers = sse.tiers_with_hysteresis(dpx, thr, st.hysteresis, s.max_lod_index,
                                          force_lod0=[s["near_clip"] for s in samples])
        for sample, tier in zip(samples, tiers):
            sample["tier"] = tier
        inst.append({"obj": o, "samples": samples, "local_ppms": local_ppms,
                     "dpx": dpx, "tiers": tiers,
                     "scale": _scale_of(snaps[0]["mats"][o.name])})
        log(f"[AdaptCDT] {o.name}: object AABB visible_frames="
            f"{sum(s['visible'] for s in samples)}/{len(samples)}, "
            f"PPM_max={max(s['ppm'] for s in samples):.3f}, tiers={sorted(set(tiers))}")

    present = sorted({t for i in inst for t in i["tiers"]})
    gen_tiers = [t for t in present if t < base_tier]
    s_rep = inst[0]["scale"]
    H_rep = rep.adaptcdt.disp_height_m

    log(f"[AdaptCDT] {name}: tiers per instance {[i['tiers'] for i in inst]}, D_px max {max(max(i['dpx']) for i in inst):.2f}, "
        f"map range [{gray.min():.2f}, {gray.max():.2f}] {gray.shape}, scale {s_rep:.3f}")
    # ── Step 1: engine, once per used tier ──
    meshes = {}
    residual = None
    requested = "qem" if st.remesh_engine == "QEM" else "greedy_cdt"
    if not gen_tiers:
        log(f"[AdaptCDT] {name}: requested {requested}; Base LOD only, no engine executed")
    tolerances = {}
    for t in gen_tiers:
        pooled = max((ppm for i in inst for ppm, tt in zip(i["local_ppms"], i["tiers"])
                      if tt == t), default=0.0)
        eps = sse.uniform_epsilon(eps_px[t], pooled, n_verts)
        tolerances[t] = float(sse.target_epsilon(eps_px[t], pooled))
        log(f"[AdaptCDT] {name} LOD{t}: uniform_epsilon_local={tolerances[t]:.6g}")
        params = ac.Params(
            min_edge_len_m=st.min_edge_len_m / s_rep, corner_angle_deg=st.corner_angle_deg,
            mask_falloff_m=st.mask_falloff_m / s_rep, max_verts_per_face=st.max_verts_per_face,
            max_total_verts=st.max_total_verts, blur_sigma_px=st.blur_sigma_px,
            compute_residual_normal=bool(st.generate_normal_maps and residual is None),
            normal_strength=st.normal_strength)
        if requested == "qem":
            params.use_qem = True
        try:
            out = ac.process_mesh(**arrays, vert_epsilon=eps, disp_map=gray, disp_height_m=H_rep / s_rep,
                                  midlevel=rep.adaptcdt.midlevel, params=params)
        except Exception as exc:
            raise RuntimeError(f"{name} LOD{t} ({requested}): {exc}") from exc
        stats = out["stats"]
        if requested == "qem":
            if (stats.get("engine") != "qem" or stats.get("fallback_unrefined")
                    or stats.get("qem_tiles_built", 0) < 1 or stats.get("qem_regions", 0) < 1
                    or stats.get("qem_stamps", 0) < 1):
                raise RuntimeError(f"{name} LOD{t}: QEM execution not confirmed by native core diagnostics")
            log(f"[AdaptCDT] {name} LOD{t}: engine=qem regions={stats['qem_regions']} "
                f"grid={stats['qem_grid']} tile_tris={stats['qem_tile_triangles']} "
                f"stamps={stats['qem_stamps']} boundary_tris={stats['qem_boundary_triangles']} "
                f"shared_edges={stats['qem_shared_edges']} seam_insertions={stats['qem_inserted_boundary_samples']} "
                f"epsilon_m={stats['qem_epsilon_m']:.6g}")
        if out["residual_normal_map"] is not None:
            residual = out["residual_normal_map"]
        meshes[t] = out
        log(f"[AdaptCDT] {name} LOD{t}: {out['stats']['tris_in']} -> {out['stats']['tris_out']} tris, "
            f"{out['stats']['verts_out']} verts" + (" (budget fallback)" if out['stats']['fallback_unrefined'] else ""))

    # ── Step 2a: in-place replacement + helper LOD objects ──
    slot_tiers = []            # slot -> tier
    slot_objects = {}          # slot -> helper object (slot 0 = the object's own mesh)
    if gen_tiers:
        primary = gen_tiers[0]
        mesh_io.write_geometry(data_mesh, meshes[primary], uv_name, flat)
        data_mesh.name = name if data_mesh.name != name else data_mesh.name
        slot_tiers.append(primary)
        others = gen_tiers[1:] + ([base_tier] if base_tier in present else [])
    else:
        slot_tiers.append(base_tier)
        others = []
        if mesh_io.MASK_ATTR in data_mesh.attributes:   # a previous run replaced it: put the original back
            fresh = source.copy()
            old = data_mesh
            old.name += ".adaptcdt_old"
            fresh.name = name
            fresh.use_fake_user = False
            for o in gobjs:
                o.data = fresh
            if old.users == 0:
                bpy.data.meshes.remove(old)
            data_mesh = fresh
    for t in others:
        if t == base_tier:
            m = source
        else:
            m = mesh_io.new_lod_mesh(bpy, f"{name}_LOD{t}", source, meshes[t], uv_name, flat)
        slot_tiers.append(t)
        slot_objects[len(slot_tiers) - 1] = _helper_object(bpy, scene, f"{name}_LOD{t}", m)

    # ── Step 2b: modifier, fade, LOD keyframes ──
    tier_slot = {t: i for i, t in enumerate(slot_tiers)}
    ng = gn.ensure_group(bpy, f"{gn.GROUP_NAME}_{name}")
    ids = gn.socket_ids(ng)
    gn.configure_group(ng, rep.adaptcdt.disp_image, slot_objects, uv_name)
    for i in inst:
        o, s = i["obj"], i["obj"].adaptcdt
        mod = gn.ensure_modifier(o, ng)
        gn.set_input(mod, ids["Strength"], s.disp_height_m / i["scale"])
        gn.set_input(mod, ids["Midlevel"], s.midlevel)
        gn.set_input(mod, ids["Min_Fade_Floor"], st.min_fade_floor)
        gn.set_input(mod, ids["Displacement_Enabled"], True)

        slots = [tier_slot[sse.nearest_present(t, slot_tiers)] for t in i["tiers"]]
        keys = sse.constant_runs(frames, slots)
        if len(keys) == 1:
            anim.clear_animation(o, mod.name, ids["LOD_Slot"])
            gn.set_input(mod, ids["LOD_Slot"], int(keys[0][1]))
        else:
            anim.key_series(o, mod.name, ids["LOD_Slot"], [(f, int(v)) for f, v in keys], "CONSTANT")

        fades = [scan.fade_distances(sn["active"], s.disp_height_m, s.priority, st.fade_start_px, st.fade_end_px)
                 for sn in snaps]
        starts = [f[0] for f in fades]
        ends = [f[1] for f in fades]
        varying = (max(starts) - min(starts)) > 1e-3 * max(max(starts), 1e-9)
        for key, series in (("Fade_Start", starts), ("Fade_End", ends)):
            if varying:
                anim.key_series(o, mod.name, ids[key], list(zip(frames, series)), "LINEAR")
            else:
                anim.clear_animation(o, mod.name, ids[key])
                gn.set_input(mod, ids[key], float(series[0]))
        o.update_tag()

    # ── shader assets ──
    if st.generate_normal_maps:
        base_img = rep.adaptcdt.disp_image.name
        shader.make_image(bpy, base_img + "_FullN", shader.full_normal_map(gray, st.normal_strength))
        if residual is not None:
            shader.make_image(bpy, base_img + "_ResidualN", residual)
        shader.ensure_blend_group(bpy)

    return {"name": name, "tiers_present": present,
            "tris": {t: m["stats"]["tris_out"] for t, m in meshes.items()},
            "objects": [i["obj"].name for i in inst],
            "engine_requested": requested,
            "engine_stats": {t: dict(m["stats"]) for t, m in meshes.items()},
            "camera_analysis": {i["obj"].name: i["samples"] for i in inst},
            "epsilon_local_by_tier": tolerances,
            "skip_reason": None if meshes else "Base LOD only; no engine executed"}




