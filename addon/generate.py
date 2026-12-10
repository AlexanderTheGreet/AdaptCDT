"""Orchestration: Step 0 (SSE / LOD / fade) -> engine -> in-place mesh swap -> Geometry Nodes."""
from __future__ import annotations

import numpy as np

from . import anim, displacement, gn, mesh_io, scan, shader, sse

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


def _mesh_objects(bpy, data, source=None):
    """Object users of the working mesh or its source backup."""
    return [o for o in bpy.data.objects if o.type == "MESH"
            and (o.data == data or (source is not None and o.adaptcdt.source_mesh == source))]


def _group_is_exclusive(bpy, group):
    rep = group[0]
    src = rep.adaptcdt.source_mesh
    if any(o.data != rep.data or o.adaptcdt.source_mesh != src for o in group):
        return False
    return set(o.as_pointer() for o in _mesh_objects(bpy,rep.data,src)) == set(o.as_pointer() for o in group)


def _material_candidates(meshes):
    mats = {}
    for mesh in meshes:
        for mat in mesh.materials:
            if mat is not None and mat.get(displacement.COPY_TAG,False):
                mats[mat.as_pointer()] = mat
    return list(mats.values())


def _selected_mesh_candidates(context, objects=None):
    """Restrict the public Generate/Restore paths to actual selection.

    An explicit list may narrow the selection, but may not expand it.
    Deduplicate object identities so a linked group is processed once.
    """
    selected = {o.as_pointer():o for o in context.selected_objects if o.type=="MESH"}
    chosen, ignored = [], []
    seen = set()
    for o in (selected.values() if objects is None else objects):
        if o.type!="MESH" or o.as_pointer() in seen:
            continue
        key = o.as_pointer()
        seen.add(key)
        (chosen if key in selected else ignored).append(o)
    return chosen,ignored


def restore(bpy, objects=None, log=print, *, context=None):
    """Restore only complete selected source groups; never affect other users."""
    objects,ignored = _selected_mesh_candidates(bpy.context if context is None else context,objects)
    for o in ignored:
        log(f"[AdaptCDT] {o.name}: Restore skipped: object is not selected")
    selected = {o.as_pointer() for o in objects}
    restored_count = 0
    done = set()
    for o in objects:
        if o.type != "MESH":
            continue
        src = o.adaptcdt.source_mesh
        if src is None or src.as_pointer() in done:
            continue
        done.add(src.as_pointer())
        users = [x for x in bpy.data.objects if x.type == "MESH" and x.adaptcdt.source_mesh == src]
        if (any(u.as_pointer() not in selected for u in users)
                or not _group_is_exclusive(bpy,users)):
            log(f"[AdaptCDT] {o.name}: Restore skipped: select all linked mesh users")
            continue
        current = users[0].data
        base = mesh_io.base_name(src.name)
        lod_meshes = [m for m in bpy.data.meshes if m.name.startswith(base + "_LOD")]
        candidates = _material_candidates([current,*lod_meshes])
        restored = src.copy()
        current.name = current.name + ".adaptcdt_old"
        restored.name = base
        restored.use_fake_user = False
        for u in users:
            mod = u.modifiers.get(gn.MODIFIER_NAME)
            if mod:
                ids = gn.socket_ids(mod.node_group)
                for key in ("LOD_Slot","Fade_Start","Fade_End"):
                    anim.clear_animation(u,mod.name,ids[key])
                u.modifiers.remove(mod)
            u.data = restored
            u.adaptcdt.source_mesh = None
        for n in list(bpy.data.objects.keys()):
            if n.startswith(base + "_LOD"):
                bpy.data.objects.remove(bpy.data.objects[n],do_unlink=True)
        for m in lod_meshes:
            if m.users == 0:
                bpy.data.meshes.remove(m)
        if current.users == 0:
            bpy.data.meshes.remove(current)
        bpy.data.meshes.remove(src)
        displacement.cleanup_copies(bpy,candidates)
        restored_count += len(users)
        for u in users:
            log(f"[AdaptCDT] {u.name}: restored original mesh and materials")
    return restored_count


def _skip(o, reason, requested, log):
    log(f"[AdaptCDT] {o.name}: SKIP: {reason}")
    return {"name": o.name,"objects":[o.name],"engine_requested":requested,
            "engine_stats":{},"tiers_present":[],"tris":{},"status":"skipped",
            "skip_reason":str(reason),"displacement":None,
            "camera_analysis":{},"epsilon_local_by_tier":{}}


def generate(context, objects=None, log=print):
    import bpy
    scene = context.scene
    st = scene.adaptcdt
    requested = "qem" if st.remesh_engine == "QEM" else "greedy_cdt"
    objs,ignored = _selected_mesh_candidates(context,objects)
    reports = [_skip(o,"object is not selected",requested,log) for o in ignored]
    if not objs:
        if reports:
            return reports
        raise RuntimeError("No mesh objects selected.")
    ac = core()
    if requested == "qem" and not hasattr(ac.Params(), "use_qem"):
        raise RuntimeError("QEM selected, but the installed adaptcdt_core wheel predates QEM; rebuild/install it.")

    groups: dict[int, list] = {}
    for o in objs:
        key = (o.adaptcdt.source_mesh or o.data).as_pointer()
        groups.setdefault(key, []).append(o)

    frames = scan.frame_list(scene, st.use_timeline, st.frame_step)
    snaps = scan.snapshot_scene(scene, frames, objs, st.camera_mode)
    thr, eps_px = sse.tier_table(st.max_tiers)
    base_tier = len(thr)
    cache = {}
    for gobjs in groups.values():
        # Never change an unselected linked mesh user. All selected linked
        # instances must agree on image/UV/transform before any write.
        if not _group_is_exclusive(bpy,gobjs):
            reports.extend(_skip(o,"shared mesh has unselected or incompatible users; select all or make single-user",requested,log)
                           for o in gobjs)
            continue
        source = gobjs[0].adaptcdt.source_mesh or gobjs[0].data
        try:
            specs = [displacement.discover_object(o,source,cache,allow_multi=requested=="qem") for o in gobjs]
            spec = specs[0]
            if any(s.signature()!=spec.signature() for s in specs[1:]):
                raise displacement.UnsupportedDisplacement("linked mesh users have different displacement settings")
            if spec.mode in {"auto","auto_multi"}:
                if spec.mode=="auto_multi" and not hasattr(ac,"process_mesh_materials"):
                    raise displacement.UnsupportedDisplacement("native wheel predates multi-material QEM; rebuild/install it")
                for o in gobjs:
                    scales = [displacement.uniform_object_scale(sn["mats"][o.name]) for sn in snaps]
                    if max(scales)-min(scales) > 1e-5*max(scales):
                        raise displacement.UnsupportedDisplacement("animated object scale is unsupported for automatic displacement")
            log(f"[AdaptCDT] {gobjs[0].name}: displacement {spec.describe()}"
                + ("; explicit manual override applies to all used slots" if spec.mode == "manual" else ""))
        except displacement.UnsupportedDisplacement as e:
            reports.extend(_skip(o,str(e),requested,log) for o in gobjs)
            continue
        try:
            reports.append(_process_group(bpy,scene,st,ac,gobjs,frames,snaps,thr,eps_px,base_tier,log,spec))
        except displacement.UnsupportedDisplacement as e:
            reports.extend(_skip(o,str(e),requested,log) for o in gobjs)
    return reports


def _process_group(bpy, scene, st, ac, gobjs, frames, snaps, thr, eps_px, base_tier, log, spec):
    rep = gobjs[0]
    data_mesh = rep.data
    # Read the original data first; do not make a SOURCE or change materials
    # until all requested native LODs have completed successfully.
    source = rep.adaptcdt.source_mesh or data_mesh
    name = mesh_io.base_name(source.name) if rep.adaptcdt.source_mesh else source.name
    multi = isinstance(spec,displacement.MaterialDisplacements)
    if multi:
        by_mat = spec.materials
        slots = sorted(by_mat)
        uv_name = by_mat[slots[0]].height.uv_name
        try:
            arrays,source_uvs = mesh_io.read_material_arrays(source,by_mat)
        except ValueError as exc:
            raise displacement.UnsupportedDisplacement(str(exc)) from exc
    else:
        uv_name = spec.height.uv_name
        arrays = mesh_io.read_arrays(source,uv_name)
    flat = mesh_io.source_is_flat_shaded(source)
    n_verts = len(arrays["positions"])
    source_bounds = sse.local_aabb(arrays["positions"])
    def heightfield(s):
        img = s.height.image
        raw = image_to_array(img)
        sign = -1.0 if s.scale < 0 else 1.0
        gray = np.ascontiguousarray((raw*s.height.a+s.height.b)*sign,dtype=np.float32)
        if not gray.size or not np.isfinite(gray).all():
            raise RuntimeError(f"{name}: invalid displacement pixels")
        if img.colorspace_settings.name!="Non-Color":
            log(f"[AdaptCDT] warning: '{img.name}' is not Non-Color; heights may be distorted")
        return gray,sign

    if multi:
        grays = {i:heightfield(s)[0] for i,s in by_mat.items()}
        ranges = {i:(g.shape,float(g.min()),float(g.max())) for i,g in grays.items()}
    else:
        img = spec.height.image
        gray,sign = heightfield(spec)
        ranges = {0:(gray.shape,float(gray.min()),float(gray.max()))}

    # ── Step 0: per instance, per frame ──
    inst = []
    for o in gobjs:
        s = o.adaptcdt
        samples = []
        local_ppms = []
        stretches = []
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
            stretches.append(stretch)
        obj_scale = _scale_of(snaps[0]["mats"][o.name])
        height_m = spec.world_height(obj_scale)
        dpx = [sample["ppm"] * height_m for sample in samples]
        tiers = sse.tiers_with_hysteresis(dpx, thr, st.hysteresis, s.max_lod_index,
                                          force_lod0=[s["near_clip"] for s in samples])
        for sample, tier in zip(samples, tiers):
            sample["tier"] = tier
        inst.append({"obj": o, "samples": samples, "local_ppms": local_ppms, "stretches": stretches,
                     "dpx": dpx, "tiers": tiers,
                     "scale": obj_scale, "height_m": height_m,
                     "local_strength": 1.0/obj_scale if multi else spec.local_strength(obj_scale)})
        log(f"[AdaptCDT] {o.name}: object AABB visible_frames="
            f"{sum(s['visible'] for s in samples)}/{len(samples)}, "
            f"PPM_max={max(s['ppm'] for s in samples):.3f}, tiers={sorted(set(tiers))}")

    present = sorted({t for i in inst for t in i["tiers"]})
    gen_tiers = [t for t in present if t < base_tier]
    s_rep = inst[0]["scale"]
    if multi:
        engine_maps = [(slot,grays[slot],max(abs(by_mat[slot].local_strength(i["scale"])) for i in inst))
                       for slot in slots]
    else:
        engine_height = max(abs(i["local_strength"]) for i in inst)

    log(f"[AdaptCDT] {name}: tiers per instance {[i['tiers'] for i in inst]}, D_px max {max(max(i['dpx']) for i in inst):.2f}, "
        f"map ranges {ranges}, scale {s_rep:.3f}")
    # ── Step 1: engine, once per used tier ──
    meshes = {}
    residual = None
    requested = "qem" if st.remesh_engine == "QEM" else "greedy_cdt"
    detail_local = (sse.detail_target_local(st.target_detail_cm,scene.unit_settings.scale_length,
                    max(max(i["stretches"]) for i in inst)) if requested=="qem"
                    else st.min_edge_len_m/s_rep)
    if requested=="qem":
        log(f"[AdaptCDT] {name}: soft detail target={st.target_detail_cm:.6g} cm "
            f"(mesh-local {detail_local:.6g}); finer features allowed")
    if not gen_tiers:
        reason = "Base LOD only; no engine executed"
        log(f"[AdaptCDT] {name}: {reason}; original shader retained")
        if rep.adaptcdt.source_mesh is not None:
            restore(bpy,gobjs,log)
        return {"name":name,"tiers_present":present,"tris":{},
                "objects":[i["obj"].name for i in inst],"engine_requested":requested,
                "engine_stats":{},"camera_analysis":{i["obj"].name:i["samples"] for i in inst},
                "epsilon_local_by_tier":{},"skip_reason":reason,
                "status":"base","displacement":spec.describe(),
                "target_detail_cm":float(st.target_detail_cm) if requested=="qem" else None,
                "target_detail_local":detail_local if requested=="qem" else None}
    tolerances = {}
    for t in gen_tiers:
        pooled = max((ppm for i in inst for ppm, tt in zip(i["local_ppms"], i["tiers"])
                      if tt == t), default=0.0)
        eps = sse.uniform_epsilon(eps_px[t], pooled, n_verts)
        tolerances[t] = float(sse.target_epsilon(eps_px[t], pooled))
        log(f"[AdaptCDT] {name} LOD{t}: uniform_epsilon_local={tolerances[t]:.6g}")
        params = ac.Params(
            min_edge_len_m=detail_local, corner_angle_deg=st.corner_angle_deg,
            mask_falloff_m=st.mask_falloff_m / s_rep, max_verts_per_face=st.max_verts_per_face,
            max_total_verts=st.max_total_verts, blur_sigma_px=st.blur_sigma_px,
            compute_residual_normal=bool(st.generate_normal_maps and residual is None),
            normal_strength=st.normal_strength)
        if requested == "qem":
            params.use_qem = True
        try:
            if multi:
                out = ac.process_mesh_materials(**arrays,vert_epsilon=eps,material_maps=engine_maps,
                                               uv_layers=list(source_uvs.values()),params=params)
            else:
                out = ac.process_mesh(**arrays,vert_epsilon=eps,disp_map=gray,disp_height_m=engine_height,
                                      midlevel=spec.midlevel*sign,params=params)
        except Exception as exc:
            if multi and "unsupported auxiliary UV layer" in str(exc):
                raise displacement.UnsupportedDisplacement(f"{exc}; UV layers: {list(source_uvs)}") from exc
            raise RuntimeError(f"{name} LOD{t} ({requested}): {exc}") from exc
        stats = out["stats"]
        if multi:
            if (set(out.get("material_stats",{}))!=set(slots)
                    or stats.get("qem_tiles_built")!=len(slots)):
                raise RuntimeError(f"{name} LOD{t}: separate material QEM tiles not confirmed")
            if len(out.get("out_uv_layers",[]))!=len(source_uvs):
                raise RuntimeError(f"{name} LOD{t}: native UV layer reconstruction missing")
            stats["qem_materials"] = out["material_stats"]
            out["_named_uv_layers"] = dict(zip(source_uvs,out["out_uv_layers"]))
            out["_active_uv"] = source.uv_layers.active.name if source.uv_layers.active else ""
            out["_render_uv"] = next((u.name for u in source.uv_layers if u.active_render),"")
            out["_material_route"] = mesh_io.material_route(out,slots)
            log(f"[AdaptCDT] {name} LOD{t}: QEM per-material {stats['qem_materials']}")
        if requested == "qem":
            if (stats.get("engine") != "qem" or stats.get("fallback_unrefined")
                    or stats.get("qem_tiles_built", 0) < 1 or stats.get("qem_regions", 0) < 1
                    or stats.get("qem_stamps", 0) < 1):
                raise RuntimeError(f"{name} LOD{t}: QEM execution not confirmed by native core diagnostics")
            native_target = stats.get("qem_target_detail_local")
            if native_target is None or not np.isclose(native_target,detail_local,rtol=1e-6,atol=0.0):
                raise RuntimeError(f"{name} LOD{t}: native soft detail target not confirmed; rebuild/install the current wheel")
            log(f"[AdaptCDT] {name} LOD{t}: engine=qem regions={stats['qem_regions']} "
                f"grid={stats['qem_grid']} tile_tris={stats['qem_tile_triangles']} "
                f"stamps={stats['qem_stamps']} boundary_tris={stats['qem_boundary_triangles']} "
                f"shared_edges={stats['qem_shared_edges']} seam_insertions={stats['qem_inserted_boundary_samples']} "
                f"epsilon_m={stats['qem_epsilon_m']:.6g}")
        if multi:
            if out["residual_normal_maps"]:
                residual = out["residual_normal_maps"]
        elif out["residual_normal_map"] is not None:
            residual = out["residual_normal_map"]
        meshes[t] = out
        log(f"[AdaptCDT] {name} LOD{t}: {out['stats']['tris_in']} -> {out['stats']['tris_out']} tris, "
            f"{out['stats']['verts_out']} verts" + (" (budget fallback)" if out['stats']['fallback_unrefined'] else ""))

    # ── Step 2a: in-place replacement + helper LOD objects ──
    source = mesh_io.ensure_source(bpy,gobjs)
    used = set(int(m) for m in arrays["poly_mat_ids"])
    old_lods = [m for m in bpy.data.meshes if m.name.startswith(name+"_LOD")]
    old_materials = _material_candidates([data_mesh,*old_lods])
    materials = displacement.disabled_materials(source,used)
    primary = gen_tiers[0]
    mesh_io.write_geometry(data_mesh,meshes[primary],uv_name,flat)
    displacement.assign_materials(data_mesh,materials)
    data_mesh.name = name
    slot_tiers = [primary]
    slot_objects = {}
    others = gen_tiers[1:] + ([base_tier] if base_tier in present else [])
    for t in others:
        if t == base_tier:
            # Base helper must not reference the original material links:
            # GN switches to it while shader displacement is disabled.
            # Never modify the fake-user SOURCE backup.
            m = source.copy()
            m.name = f"{name}_LOD{t}"
            m.use_fake_user = False
        else:
            m = mesh_io.new_lod_mesh(bpy,f"{name}_LOD{t}",source,meshes[t],uv_name,flat)
        displacement.assign_materials(m,materials)
        slot_tiers.append(t)
        slot_objects[len(slot_tiers)-1] = _helper_object(bpy,scene,f"{name}_LOD{t}",m)
    # Remove unused old helper meshes only after Object Info users have
    # switched. Existing generated materials with other users remain intact.
    for m in old_lods:
        if m.users == 0:
            bpy.data.meshes.remove(m)
    displacement.cleanup_copies(bpy,old_materials)

    # ── Step 2b: modifier, fade, LOD keyframes ──
    tier_slot = {t: i for i, t in enumerate(slot_tiers)}
    group_name = f"{gn.GROUP_NAME}_{name}" + ("_Multi" if multi else "")
    ng = gn.ensure_group(bpy,group_name)
    ids = gn.socket_ids(ng)
    if multi:
        gn.configure_material_group(ng,by_mat,slot_objects,mesh_io.MATERIAL_ROUTE_ATTR)
    else:
        gn.configure_group(ng,img,slot_objects,uv_name,spec.height.a,spec.height.b)
    for i in inst:
        o, s = i["obj"], i["obj"].adaptcdt
        mod = gn.ensure_modifier(o, ng)
        gn.set_input(mod, ids["Strength"], i["local_strength"])
        gn.set_input(mod, ids["Midlevel"], 0.5 if multi else spec.midlevel)
        gn.set_input(mod, ids["Min_Fade_Floor"], st.min_fade_floor)
        gn.set_input(mod, ids["Displacement_Enabled"], True)

        slots = [tier_slot[sse.nearest_present(t, slot_tiers)] for t in i["tiers"]]
        keys = sse.constant_runs(frames, slots)
        if len(keys) == 1:
            anim.clear_animation(o, mod.name, ids["LOD_Slot"])
            gn.set_input(mod, ids["LOD_Slot"], int(keys[0][1]))
        else:
            anim.key_series(o, mod.name, ids["LOD_Slot"], [(f, int(v)) for f, v in keys], "CONSTANT")

        fades = [scan.fade_distances(sn["active"], i["height_m"], s.priority, st.fade_start_px, st.fade_end_px)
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
        if multi:
            for slot,g in grays.items():
                base_img = f"{name}_AdaptCDT_mat{slot}"
                shader.make_image(bpy,base_img+"_FullN",shader.full_normal_map(g,st.normal_strength))
                if residual is not None and slot in residual:
                    shader.make_image(bpy,base_img+"_ResidualN",residual[slot])
        else:
            base_img = img.name if spec.mode == "manual" else name+"_AdaptCDT"
            shader.make_image(bpy,base_img+"_FullN",shader.full_normal_map(gray,st.normal_strength))
            if residual is not None:
                shader.make_image(bpy,base_img+"_ResidualN",residual)
        shader.ensure_blend_group(bpy)

    return {"name": name, "tiers_present": present,
            "tris": {t: m["stats"]["tris_out"] for t, m in meshes.items()},
            "objects": [i["obj"].name for i in inst],
            "engine_requested": requested,
            "engine_stats": {t: dict(m["stats"]) for t, m in meshes.items()},
            "camera_analysis": {i["obj"].name: i["samples"] for i in inst},
            "epsilon_local_by_tier": tolerances,
            "skip_reason": None, "status": "generated",
            "displacement": spec.describe(),
            "target_detail_cm": float(st.target_detail_cm) if requested=="qem" else None,
            "target_detail_local": detail_local if requested=="qem" else None}




