//! Explicit end-to-end periodic QEM route. Unlike the legacy CDT path this
//! route never falls back to another engine or an unrefined input mesh.

use crate::contours::{build_contours, RegionContours, ContourSide};
use crate::image_analysis::{analyze, residual_normal_map, Gray};
use crate::mask::LockGrid;
use crate::params::Params;
use crate::pipeline::{MeshOutput, Stats};
use crate::qem_tile::{build_tile, TileOptions};
use crate::seam_sync::{synchronize_regions, SyncOutput};
use crate::tile_clip::{clip_tile, ClipLimits};
use crate::topology::{build_edge_map, classify_edges, merge_coplanar_regions, triangulate, EdgeMap, MeshInput};
use glam::{DVec2,DVec3};
use std::collections::{BTreeMap,HashMap};

/// Match seam_sync's chart-local validation identity. Do not use the legacy
/// 0.1 mm geometric quantization grid to weld a newly clipped fine mesh:
/// distinct valid cut vertices can be closer than that grid.
fn uv_key(uv: DVec2) -> (i64,i64) {
    ((uv.x*1e8).round() as i64,(uv.y*1e8).round() as i64)
}

fn f32_position(p: DVec3) -> Result<[f32;3],String> {
    let v=p.to_array().map(|x| { let f=x as f32; if f==0.0 {0.0} else {f} });
    if v.iter().any(|x|!x.is_finite()) { return Err("position outside float32 range".into()); }
    Ok(v)
}

fn p3(p: [f32;3]) -> DVec3 {
    DVec3::new(p[0] as f64,p[1] as f64,p[2] as f64)
}
fn p2(p: [f32;2]) -> DVec2 { DVec2::new(p[0] as f64,p[1] as f64) }

/// A single chart may share a geometric edge with a different material or
/// a discontinuous UV chart. The existing native GN samples one point UV;
/// conservatively lock such seams instead of displacing an averaged UV.
/// Continuous UV splits with the same material are not locked here.
fn lock_discontinuous_seams(regions: &[RegionContours], em: &mut EdgeMap) {
    let mut uses=BTreeMap::<usize,Vec<(u16,ContourSide)>>::new();
    for r in regions {
        for &s in r.sides() { uses.entry(s.source.edge).or_default().push((r.mat,s)); }
    }
    let ends=|s: ContourSide| if s.source.forward {(s.a,s.b)} else {(s.b,s.a)};
    for (id,uses) in uses {
        if let [(ma,a),(mb,b)]=uses.as_slice() {
            let (a0,a1)=ends(*a);
            let (b0,b1)=ends(*b);
            if ma!=mb || (a0-b0).length()>1e-6 || (a1-b1).length()>1e-6 {
                em.edges[id].lock=true;
            }
        }
    }
}

/// Assemble position-only indexed geometry. Chart-local repeated vertices
/// first receive a single representative; synchronized boundary positions
/// then weld across charts by their exact representable float32 position.
/// Reject distinct local vertices that collapse, rather than emitting a
/// degenerate triangle or silently weakening the seam guarantee.
fn assemble(regions: &[RegionContours],sync: &SyncOutput,em: &EdgeMap,
    grid: &LockGrid,params: &Params,stats: Stats) -> Result<MeshOutput,String>
{
    let mut out=MeshOutput {
        positions:Vec::new(),loop_verts:Vec::new(),loop_uvs:Vec::new(),
        poly_mat_ids:Vec::new(),disp_mask:Vec::new(),residual_normal_map:None,stats,
    };
    let mut global=HashMap::<[u32;3],u32>::new();
    for (ri,(r,c)) in regions.iter().zip(&sync.outputs).enumerate() {
        let mut chart=HashMap::<(i64,i64),(u32,[f32;2])>::new();
        let mut reverse=HashMap::<u32,(i64,i64)>::new();
        let mut area=0.0;
        let orientation=r.projection.du.cross(r.projection.dv).dot(r.normal).signum();
        // Pre-register chart boundary representatives so their position cannot
        // be displaced by a slightly different rounded interior occurrence.
        for t in &c.triangles {
            for v in &t.vertices {
                if v.boundary.is_empty() { continue; }
                let k=uv_key(v.uv);
                let pos=f32_position(v.pos)?;
                let key=pos.map(f32::to_bits);
                let id=if let Some(&id)=global.get(&key) {id} else {
                    if out.disp_mask.len()>=params.max_total_verts as usize || out.disp_mask.len()>=u32::MAX as usize {
                        return Err("QEM vertex budget exceeded during welding".into());
                    }
                    let id=out.disp_mask.len() as u32;
                    global.insert(key,id);
                    out.positions.extend_from_slice(&pos);
                    out.disp_mask.push(grid.mask(p3(pos)));
                    id
                };
                if v.boundary.iter().any(|h|em.edges[h.edge].lock) {
                    out.disp_mask[id as usize]=0.0;
                }
                let uv=v.uv.to_array().map(|x|x as f32);
                if let Some((old,_))=chart.insert(k,(id,uv)) {
                    if old!=id { return Err(format!("region {ri}: conflicting canonical boundary positions")); }
                }
                if let Some(old)=reverse.insert(id,k) {
                    if old!=k { return Err(format!("region {ri}: distinct boundary samples collapse in float32")); }
                }
            }
        }
        for t in &c.triangles {
            let mut ids=[0u32;3];
            let mut uv=[[0.0f32;2];3];
            for i in 0..3 {
                let v=&t.vertices[i];
                let k=uv_key(v.uv);
                let (id,loop_uv)=if let Some(&(id,uv))=chart.get(&k) {(id,uv)} else {
                    let pos=f32_position(v.pos)?;
                    let key=pos.map(f32::to_bits);
                    let id=if let Some(&id)=global.get(&key) {id} else {
                        if out.disp_mask.len()>=params.max_total_verts as usize || out.disp_mask.len()>=u32::MAX as usize {
                            return Err("QEM vertex budget exceeded during welding".into());
                        }
                        let id=out.disp_mask.len() as u32;
                        global.insert(key,id);
                        out.positions.extend_from_slice(&pos);
                        out.disp_mask.push(grid.mask(p3(pos)));
                        id
                    };
                    if let Some(old)=reverse.insert(id,k) {
                        if old!=k { return Err(format!("region {ri}: distinct chart vertices collapse in float32")); }
                    }
                    let uv=v.uv.to_array().map(|x|x as f32);
                    chart.insert(k,(id,uv));
                    (id,uv)
                };
                ids[i]=id;
                uv[i]=loop_uv;
            }
            if ids[0]==ids[1] || ids[1]==ids[2] || ids[2]==ids[0] {
                return Err(format!("region {ri}: collapsed triangle after position welding"));
            }
            let p=ids.map(|id| {
                let i=id as usize*3;
                p3([out.positions[i],out.positions[i+1],out.positions[i+2]])
            });
            let pa=(p[1]-p[0]).cross(p[2]-p[0]).dot(r.normal);
            let ua=(p2(uv[1])-p2(uv[0])).perp_dot(p2(uv[2])-p2(uv[0]))*orientation;
            if !pa.is_finite() || pa<=0.0 || !ua.is_finite() || ua<=0.0 {
                return Err(format!("region {ri}: degenerate or reversed float32 triangle"));
            }
            area+=pa*0.5;
            out.loop_verts.extend_from_slice(&ids);
            for u in uv { out.loop_uvs.extend_from_slice(&u); }
            out.poly_mat_ids.push(t.mat);
        }
        let expected=r.area*r.projection.du.cross(r.projection.dv).length();
        if (area-expected).abs()>1e-5*expected.max(1.0) {
            return Err(format!("region {ri}: float32 area mismatch {area} vs {expected}"));
        }
    }
    out.stats.tris_out=out.poly_mat_ids.len();
    out.stats.verts_out=out.disp_mask.len();
    Ok(out)
}

pub(crate) fn process_qem(inp: &MeshInput, params: &Params) -> Result<MeshOutput,String> {
    if params.weld_include_uv {
        return Err("periodic QEM requires position-only welding (weld_include_uv=false)".into());
    }
    if inp.disp_w==0 || inp.disp_h==0 || !inp.disp_height_m.is_finite()
        || inp.disp_height_m<=0.0 || inp.disp_map.iter().any(|v|!v.is_finite()) {
        return Err("finite nonempty displacement map and positive height required".into());
    }
    if inp.vert_epsilon.is_empty() || inp.vert_epsilon.iter().any(|e|!e.is_finite() || *e<=0.0) {
        return Err("positive finite epsilon required for every input vertex".into());
    }
    if !params.blur_sigma_px.is_finite() || !(0.0..=64.0).contains(&params.blur_sigma_px)
        || !params.min_edge_len_m.is_finite() || params.min_edge_len_m<=0.0
        || !params.mask_falloff_m.is_finite() || params.mask_falloff_m<0.0
        || !params.corner_angle_deg.is_finite() || !params.normal_strength.is_finite() {
        return Err("invalid QEM processing settings".into());
    }
    if inp.poly_totals.iter().any(|&n|n<3) {
        return Err("invalid source polygon".into());
    }
    // A conservative uniform epsilon for this mesh/LOD. The legacy input
    // array is retained for API compatibility; no per-vertex density field
    // is passed into QEM. Object-level camera selection is a later milestone.
    let epsilon=inp.vert_epsilon.iter().copied().fold(f32::INFINITY,f32::min) as f64;
    let tris=triangulate(inp);
    if tris.is_empty() || tris.iter().any(|t|t.degenerate) {
        return Err("QEM milestone requires nondegenerate UV/3D triangles; no passthrough".into());
    }
    let mut em=build_edge_map(&tris);
    classify_edges(&mut em,params.corner_angle_deg);
    let regions=merge_coplanar_regions(&tris,&em);
    let contours:Vec<_>=regions.iter().enumerate().map(|(i,r)|
        build_contours(r,&tris).map_err(|e|format!("region {i}: {e}")))
        .collect::<Result<_,_>>()?;
    lock_discontinuous_seams(&contours,&mut em);

    let raw=Gray::new(inp.disp_w,inp.disp_h,inp.disp_map.to_vec());
    let analysis=analyze(&raw,params.blur_sigma_px);
    // One tile shared across all compatible material charts of this call:
    // this milestone has the existing single displacement-image contract.
    // Use the largest physical UV-axis extent, not raw UV units, for QEM.
    let scale=contours.iter().map(|r|r.projection.du.length().max(r.projection.dv.length()))
        .fold(0.0f64,f64::max);
    let n=if params.qem_grid==0 { inp.disp_w.max(inp.disp_h).clamp(16,256) }
        else {
            if !(4..=512).contains(&params.qem_grid) { return Err("qem_grid must be 0 or 4..512".into()); }
            params.qem_grid as usize
        };
    let tile=build_tile(&analysis.macro_disp,TileOptions {
        grid:n, uv_scale_m:scale, height_m:inp.disp_height_m as f64,
        epsilon_m:epsilon,target_detail_m:params.min_edge_len_m as f64,triangle_budget:None,
    })?;

    // Budget all regions together, in addition to the per-stamp guard.
    // max_verts_per_face is a legacy per-source-triangle setting, not a
    // limit on a merged chart. The global vertex limit still applies.
    let limit=(params.max_total_verts as usize).saturating_mul(2)
        .min(ClipLimits::default().max_output_tris);
    let mut remaining=limit;
    let mut clips=Vec::with_capacity(contours.len());
    for (i,c) in contours.iter().enumerate() {
        let out=clip_tile(&tile,c,ClipLimits {max_output_tris:remaining,..ClipLimits::default()})
            .map_err(|e|format!("region {i}: {e}"))?;
        remaining=remaining.checked_sub(out.triangles.len()).ok_or("QEM triangle budget exceeded")?;
        clips.push(out);
    }
    let sync=synchronize_regions(&contours,&clips,&em,limit)?;
    let lock_segs=em.edges.iter().filter(|e|e.lock).map(|e|(e.a,e.b)).collect();
    let grid=LockGrid::new(lock_segs,params.mask_falloff_m as f64);
    let stats=Stats {
        engine:"qem",tris_in:tris.len(),degenerate_tris:0,
        edges_total:em.edges.len(),edges_locked:em.edges.iter().filter(|e|e.lock).count(),
        edge_points:sync.samples.values().map(|s|s.len().saturating_sub(2)).sum(),
        qem_regions:contours.len(),qem_tiles_built:1,qem_grid:n,
        qem_tile_triangles:tile.triangles.len(),
        qem_stamps:clips.iter().map(|c|c.stats.tiles_used).sum(),
        qem_boundary_triangles:clips.iter().map(|c|c.stats.boundary_triangles).sum(),
        qem_shared_edges:sync.stats.shared_edges,
        qem_inserted_boundary_samples:sync.stats.inserted_boundary_samples,
        qem_epsilon_m:epsilon,
        ..Stats::default()
    };
    let mut out=assemble(&contours,&sync,&em,&grid,params,stats)?;
    if params.compute_residual_normal {
        out.residual_normal_map=Some(residual_normal_map(&analysis.micro_disp,params.normal_strength));
    }
    Ok(out)
}
