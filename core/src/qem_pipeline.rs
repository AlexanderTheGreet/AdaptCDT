//! Explicit end-to-end periodic QEM route. Unlike the legacy CDT path this
//! route never falls back to another engine or an unrefined input mesh.

use crate::contours::{build_contours, RegionContours, ContourSide};
use crate::image_analysis::{analyze, residual_normal_map, Gray};
use crate::mask::LockGrid;
use crate::params::Params;
use crate::pipeline::{MeshOutput, Stats};
use crate::qem_tile::{build_tile, Tile, TileOptions};
use crate::seam_sync::{synchronize_regions, SyncOutput};
use crate::tile_clip::{clip_tile, ClipLimits};
use crate::topology::{build_edge_map, classify_edges, merge_coplanar_regions, triangulate_with_loops, EdgeMap, MeshInput, PlanarRegion, Tri};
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

/// One already transformed, signed heightfield for a material slot.
/// Heights must use mesh-local units (positive magnitude).
#[derive(Clone, Copy)]
pub struct MaterialHeight<'a> {
    pub pixels: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub height_m: f32,
}

impl MaterialHeight<'_> {
    fn validate(&self) -> Result<(),String> {
        if self.width==0 || self.height==0
            || self.width.checked_mul(self.height)!=Some(self.pixels.len())
            || !self.height_m.is_finite() || self.height_m<=0.0
            || self.pixels.iter().any(|v|!v.is_finite()) {
            return Err("finite nonempty displacement map and positive height required".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct MaterialTileStats {
    pub grid: usize,
    pub tile_triangles: usize,
    pub regions: usize,
    pub width: usize,
    pub height: usize,
    pub height_m: f32,
}

pub struct MaterialMeshOutput {
    pub mesh: MeshOutput,
    /// Original auxiliary UV layers in caller's input order, one float32
    /// pair per output loop. The displacement UV is still in mesh.loop_uvs.
    pub uv_layers: Vec<Vec<f32>>,
    pub residual_maps: BTreeMap<u16,Vec<u8>>,
    pub material_stats: BTreeMap<u16,MaterialTileStats>,
}

#[derive(Clone,Copy)]
struct AuxUv {
    src: DVec2,
    dst: DVec2,
    du: DVec2,
    dv: DVec2,
}
impl AuxUv {
    fn map(&self,uv: DVec2) -> DVec2 {
        let d=uv-self.src;
        self.dst+self.du*d.x+self.dv*d.y
    }
}

/// A region is merged in its chosen displacement UV chart. Preserve each
/// other original UV layer only if its mapping from this chart is affine
/// throughout the region. Otherwise a new triangle could cross a genuine
/// auxiliary UV seam, so reject explicitly rather than fabricate UVs.
/// This checks all source triangle corners before building any tiles.
fn auxiliary_projections(regions:&[PlanarRegion],tris:&[Tri],loops:&[[usize;3]],
    layers:&[&[f32]],n_loops:usize) -> Result<Vec<Vec<AuxUv>>,String>
{
    for (li,layer) in layers.iter().enumerate() {
        if layer.len()!=n_loops*2 || layer.iter().any(|v|!v.is_finite()) {
            return Err(format!("unsupported auxiliary UV layer {li}: invalid size or coordinates"));
        }
    }
    let mut out=Vec::with_capacity(regions.len());
    for (ri,region) in regions.iter().enumerate() {
        let seed=region.triangles[0];
        let t=&tris[seed];
        let a=t.uv[1]-t.uv[0];
        let b=t.uv[2]-t.uv[0];
        let det=a.perp_dot(b);
        let mut mappings=Vec::with_capacity(layers.len());
        for (li,layer) in layers.iter().enumerate() {
            let at=|i:usize|DVec2::new(layer[i*2] as f64,layer[i*2+1] as f64);
            let dst=loops[seed].map(at);
            let x=dst[1]-dst[0];
            let y=dst[2]-dst[0];
            let p=AuxUv {src:t.uv[0],dst:dst[0],
                du:(x*b.y-y*a.y)/det,dv:(y*a.x-x*b.x)/det};
            if !p.du.is_finite() || !p.dv.is_finite() {
                return Err(format!("unsupported auxiliary UV layer {li} in region {ri}: invalid affine map"));
            }
            for &i in &region.triangles {
                for k in 0..3 {
                    let actual=at(loops[i][k]);
                    let projected=p.map(tris[i].uv[k]);
                    if !projected.is_finite() || (projected-actual).length()>1e-6 {
                        return Err(format!("unsupported auxiliary UV layer {li} in region {ri}: non-affine chart or UV seam"));
                    }
                }
            }
            mappings.push(p);
        }
        out.push(mappings);
    }
    Ok(out)
}

fn reconstruct_layers(mesh:&MeshOutput,sync:&SyncOutput,maps:&[Vec<AuxUv>],
    n_layers:usize) -> Result<Vec<Vec<f32>>,String>
{
    let mut result:Vec<Vec<f32>>=(0..n_layers)
        .map(|_|Vec::with_capacity(mesh.loop_uvs.len())).collect();
    let mut cursor=0;
    for (clip,transforms) in sync.outputs.iter().zip(maps) {
        let count=clip.triangles.len()*3*2;
        let end=cursor+count;
        for uv in mesh.loop_uvs[cursor..end].chunks_exact(2) {
            for (dst,p) in result.iter_mut().zip(transforms) {
                let v=p.map(DVec2::new(uv[0] as f64,uv[1] as f64));
                let v=v.to_array().map(|x|x as f32);
                if v.iter().any(|x|!x.is_finite()) {
                    return Err("unsupported auxiliary UV layer: output outside float32 range".into());
                }
                dst.extend_from_slice(&v);
            }
        }
        cursor=end;
    }
    if cursor!=mesh.loop_uvs.len() {
        return Err("auxiliary UV output/provenance length mismatch".into());
    }
    Ok(result)
}

pub(crate) fn process_qem(inp: &MeshInput, params: &Params) -> Result<MeshOutput,String> {
    run_qem(inp,params,None,&[]).map(|o|o.mesh)
}

/// Explicit multi-material QEM route. All material charts are processed
/// together with ONE canonical 3D edge map and ONE synchronization pass.
/// An absent material map or an unsupported extra UV layer is an error.
pub fn process_qem_materials(inp:&MeshInput,params:&Params,
    maps:&BTreeMap<u16,MaterialHeight<'_>>,uv_layers:&[&[f32]])
    -> Result<MaterialMeshOutput,String>
{
    inp.validate()?;
    if !params.use_qem { return Err("QEM: material maps require explicit QEM selection".into()); }
    run_qem(inp,params,Some(maps),uv_layers).map_err(|e|format!("QEM: {e}"))
}

fn run_qem(inp:&MeshInput,params:&Params,material_maps:Option<&BTreeMap<u16,MaterialHeight<'_>>>,
    uv_layers:&[&[f32]]) -> Result<MaterialMeshOutput,String>
{
    if params.weld_include_uv {
        return Err("periodic QEM requires position-only welding (weld_include_uv=false)".into());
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
    if params.qem_grid!=0 && !(4..=512).contains(&params.qem_grid) {
        return Err("qem_grid must be 0 or 4..512".into());
    }
    // One conservative uniform tolerance per mesh/LOD.
    let epsilon=inp.vert_epsilon.iter().copied().fold(f32::INFINITY,f32::min) as f64;
    let (tris,loop_ids)=triangulate_with_loops(inp);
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
    let aux=auxiliary_projections(&regions,&tris,&loop_ids,uv_layers,inp.loop_verts.len())?;

    // None is the original common-map route. Some(id) identifies a material
    // slot in the explicit multi-map route. Build once per key and LOD.
    let key=|id:u16|material_maps.map(|_|id);
    let mut sources=BTreeMap::<Option<u16>,MaterialHeight<'_>>::new();
    if let Some(maps)=material_maps {
        for c in &contours {
            let m=*maps.get(&c.mat).ok_or_else(||format!("missing displacement map for material {}",c.mat))?;
            sources.insert(Some(c.mat),m);
        }
        if sources.len()!=maps.len() {
            return Err("displacement maps include unused material slots".into());
        }
    } else {
        sources.insert(None,MaterialHeight {pixels:inp.disp_map,width:inp.disp_w,
            height:inp.disp_h,height_m:inp.disp_height_m});
    }
    let mut scales=BTreeMap::<Option<u16>,f64>::new();
    let mut counts=BTreeMap::<Option<u16>,usize>::new();
    for c in &contours {
        let scale=c.projection.du.length().max(c.projection.dv.length());
        let e=scales.entry(key(c.mat)).or_insert(0.0);
        *e=e.max(scale);
        *counts.entry(key(c.mat)).or_default()+=1;
    }
    let mut tiles=BTreeMap::<Option<u16>,Tile>::new();
    let mut material_stats=BTreeMap::new();
    let mut residual_maps=BTreeMap::new();
    let mut single_residual=None;
    let mut max_grid=0;
    let mut total_tile_tris=0usize;
    for (id,m) in sources {
        m.validate().map_err(|e|format!("material {id:?}: {e}"))?;
        let raw=Gray::new(m.width,m.height,m.pixels.to_vec());
        let analysis=analyze(&raw,params.blur_sigma_px);
        let n=if params.qem_grid==0 {m.width.max(m.height).clamp(16,256)}
            else {params.qem_grid as usize};
        let tile=build_tile(&analysis.macro_disp,TileOptions {
            grid:n,uv_scale_m:scales[&id],height_m:m.height_m as f64,
            epsilon_m:epsilon,target_detail_m:params.min_edge_len_m as f64,triangle_budget:None,
        }).map_err(|e|format!("material {id:?}: {e}"))?;
        max_grid=max_grid.max(n);
        total_tile_tris=total_tile_tris.checked_add(tile.triangles.len()).ok_or("tile count overflow")?;
        if total_tile_tris>ClipLimits::default().max_candidate_tris {
            return Err("QEM material tile budget exceeded".into());
        }
        if let Some(slot)=id {
            material_stats.insert(slot,MaterialTileStats {grid:n,tile_triangles:tile.triangles.len(),
                regions:counts[&id],width:m.width,height:m.height,height_m:m.height_m});
        }
        if params.compute_residual_normal {
            let residual=residual_normal_map(&analysis.micro_disp,params.normal_strength);
            if let Some(slot)=id {residual_maps.insert(slot,residual);}
            else {single_residual=Some(residual);}
        }
        tiles.insert(id,tile);
    }

    // Budget all regions together. A single global seam synchronization
    // pass sees every incident region, even if its tile came from another map.
    let limit=(params.max_total_verts as usize).saturating_mul(2)
        .min(ClipLimits::default().max_output_tris);
    let mut remaining=limit;
    let mut clips=Vec::with_capacity(contours.len());
    for (i,c) in contours.iter().enumerate() {
        let out=clip_tile(&tiles[&key(c.mat)],c,ClipLimits {max_output_tris:remaining,..ClipLimits::default()})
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
        qem_regions:contours.len(),qem_tiles_built:tiles.len(),qem_grid:max_grid,
        qem_tile_triangles:total_tile_tris,
        qem_stamps:clips.iter().map(|c|c.stats.tiles_used).sum(),
        qem_boundary_triangles:clips.iter().map(|c|c.stats.boundary_triangles).sum(),
        qem_shared_edges:sync.stats.shared_edges,
        qem_inserted_boundary_samples:sync.stats.inserted_boundary_samples,
        qem_epsilon_m:epsilon,
        qem_target_detail_local:params.min_edge_len_m as f64,
        ..Stats::default()
    };
    let mut mesh=assemble(&contours,&sync,&em,&grid,params,stats)?;
    mesh.residual_normal_map=single_residual;
    let uv_layers=reconstruct_layers(&mesh,&sync,&aux,uv_layers.len())?;
    // Even an isolated touching vertex (not a shared complete edge) must
    // not interpolate two different material choices on the point domain.
    if material_maps.is_some() {
        let mut owner=vec![None;mesh.disp_mask.len()];
        for (i,&id) in mesh.loop_verts.iter().enumerate() {
            let mat=mesh.poly_mat_ids[i/3];
            let k=id as usize;
            if let Some(old)=owner[k] {
                if old!=mat {mesh.disp_mask[k]=0.0;}
            } else {owner[k]=Some(mat);}
        }
    }
    Ok(MaterialMeshOutput {mesh,uv_layers,residual_maps,material_stats})
}
