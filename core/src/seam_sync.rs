//! Synchronize the boundary of independently clipped planar UV regions.
//!
//! The canonical geometric edge ID, not UV proximity, defines a shared seam.
//! Every incident chart receives the union of edge parameters. Positions are
//! shared exactly; UVs remain per corner and are interpolated in that chart.
//! No fallback: missing sides, invalid incidence, collapsed faces or budget
//! overflow return an error before a result is exposed to the caller.

use crate::contours::{ContourSide, RegionContours};
use crate::tile_clip::{BoundaryHit, ClipOutput, ClippedTriangle, ClippedVertex};
use crate::topology::{quantize, EdgeMap, QPos};
use glam::{DVec2, DVec3};
use std::collections::BTreeMap;

const PARAM_EPS: f64 = 1e-10;
const POS_EPS: f64 = 1e-5; // same conservative position tolerance as region merging
const UV_EPS: f64 = 1e-6;
const UV_KEY_SCALE: f64 = 1e8;

type SideMap = BTreeMap<usize, ContourSide>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeSample {
    pub t: f64,
    pub pos: DVec3,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SyncStats {
    pub shared_edges: usize,
    /// Number of missing sample occurrences inserted across all chart sides.
    pub inserted_boundary_samples: usize,
    pub added_triangles: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SyncOutput {
    /// Same order as input regions. The original clipping stats are retained.
    pub outputs: Vec<ClipOutput>,
    pub samples: BTreeMap<usize, Vec<EdgeSample>>,
    pub stats: SyncStats,
}

fn parameter(t: f64) -> Result<f64, String> {
    if !t.is_finite() || !(0.0..=1.0).contains(&t) {
        return Err(format!("invalid canonical edge parameter {t}"));
    }
    Ok(if t <= PARAM_EPS { 0.0 } else if t >= 1.0 - PARAM_EPS { 1.0 } else { t })
}

fn uv_at(side: &ContourSide, t: f64) -> DVec2 {
    let (a,b) = if side.source.forward { (side.a,side.b) } else { (side.b,side.a) };
    if t == 0.0 { a } else if t == 1.0 { b } else { a.lerp(b,t) }
}

fn sample_index(samples: &[EdgeSample], t: f64) -> Result<usize,String> {
    let t = parameter(t)?;
    let hi = samples.partition_point(|s| s.t < t);
    let mut best = hi.min(samples.len()-1);
    if hi > 0 && (samples[hi-1].t-t).abs() <= (samples[best].t-t).abs() {
        best = hi-1;
    }
    if (samples[best].t-t).abs() > PARAM_EPS {
        return Err(format!("boundary parameter {t} absent from canonical sample union"));
    }
    Ok(best)
}

fn canonical_corner(corners: &mut BTreeMap<QPos,DVec3>, p: DVec3) -> Result<DVec3,String> {
    if !p.is_finite() { return Err("non-finite canonical edge endpoint".into()); }
    let v = *corners.entry(quantize(p)).or_insert(p);
    if (v-p).length() > POS_EPS {
        return Err("canonical position key joins distinct edge endpoints".into());
    }
    Ok(v)
}

fn point(side: &ContourSide, edge: usize, s: EdgeSample) -> ClippedVertex {
    ClippedVertex { uv:uv_at(side,s.t), pos:s.pos, boundary:vec![BoundaryHit { edge,t:s.t }] }
}

fn normalize_vertex(v: &ClippedVertex, sides: &SideMap,
    samples: &BTreeMap<usize,Vec<EdgeSample>>) -> Result<ClippedVertex,String>
{
    if !v.uv.is_finite() || !v.pos.is_finite() {
        return Err("non-finite clipped vertex".into());
    }
    if v.boundary.is_empty() { return Ok(v.clone()); }
    let mut hits = v.boundary.clone();
    hits.sort_by(|a,b| a.edge.cmp(&b.edge).then(a.t.total_cmp(&b.t)));
    let mut result: Option<ClippedVertex> = None;
    for h in hits {
        let side = sides.get(&h.edge).ok_or("boundary hit refers to an edge outside its chart")?;
        let ss = samples.get(&h.edge).ok_or("missing canonical sample table")?;
        let s = ss[sample_index(ss,h.t)?];
        let p = point(side,h.edge,s);
        if (p.uv-v.uv).length() > UV_EPS || (p.pos-v.pos).length() > POS_EPS {
            return Err(format!("canonical edge {} disagrees with clipped vertex",h.edge));
        }
        if let Some(r) = &mut result {
            // Different edge hits at a corner MUST share the exact same
            // canonical 3D position. The local contour joins its UVs.
            if r.pos != p.pos || (r.uv-p.uv).length() > UV_EPS {
                return Err("incompatible canonical hits at chart corner".into());
            }
            if let Some(old) = r.boundary.iter().find(|old|old.edge==h.edge) {
                if old.t != s.t { return Err("conflicting samples on one edge".into()); }
            } else {
                r.boundary.push(p.boundary[0]);
            }
        } else {
            result=Some(p);
        }
    }
    result.ok_or_else(||"missing normalized boundary vertex".into())
}

/// A triangle side is a contour subedge iff both corners carry the same
/// source edge ID. Sharing two distinct source edge IDs is ambiguous.
fn boundary_pair(a: &ClippedVertex,b: &ClippedVertex)
    -> Result<Option<(usize,f64,f64)>,String>
{
    let mut found = None;
    for h in &a.boundary {
        for j in &b.boundary {
            if h.edge == j.edge {
                if found.is_some() {
                    return Err("triangle side belongs to multiple source edges".into());
                }
                found = Some((h.edge,h.t,j.t));
            }
        }
    }
    Ok(found)
}

fn emit(out: &mut Vec<ClippedTriangle>, source: &ClippedTriangle,
    vertices: [ClippedVertex;3], count: &mut usize, limit: usize) -> Result<(),String>
{
    if *count >= limit {
        return Err("synchronized output triangle budget exceeded".into());
    }
    out.push(ClippedTriangle { vertices,stamp:source.stamp,
        tile_triangle:source.tile_triangle,mat:source.mat });
    *count += 1;
    Ok(())
}

fn subdivide(source: &ClippedTriangle,sides: &SideMap,
    samples: &BTreeMap<usize,Vec<EdgeSample>>, out: &mut Vec<ClippedTriangle>,
    count: &mut usize,limit: usize,stats: &mut SyncStats) -> Result<(),String>
{
    let v = [
        normalize_vertex(&source.vertices[0],sides,samples)?,
        normalize_vertex(&source.vertices[1],sides,samples)?,
        normalize_vertex(&source.vertices[2],sides,samples)?,
    ];
    let mut inserted: [Vec<ClippedVertex>;3] = std::array::from_fn(|_|Vec::new());
    for k in 0..3 {
        if let Some((edge,a,b)) = boundary_pair(&v[k],&v[(k+1)%3])? {
            let side = &sides[&edge];
            let ss = &samples[&edge];
            let (i,j) = (sample_index(ss,a)?,sample_index(ss,b)?);
            if i == j || (i < j) != side.source.forward {
                return Err(format!("collapsed or reversed input interval on edge {edge}"));
            }
            if i < j {
                for &s in &ss[i+1..j] { inserted[k].push(point(side,edge,s)); }
            } else {
                for &s in ss[j+1..i].iter().rev() { inserted[k].push(point(side,edge,s)); }
            }
            stats.inserted_boundary_samples += inserted[k].len();
        }
    }
    let split: Vec<_> = (0..3).filter(|&k|!inserted[k].is_empty()).collect();
    if split.is_empty() {
        return emit(out,source,v,count,limit);
    }
    if split.len() == 1 {
        // Split a single boundary side using the existing opposite vertex.
        // No additional interior samples or unnecessary skinny faces.
        let k=split[0];
        let mut a=v[k].clone();
        for b in inserted[k].iter().chain(std::iter::once(&v[(k+1)%3])) {
            emit(out,source,[v[(k+2)%3].clone(),a,b.clone()],count,limit)?;
            a=b.clone();
        }
    } else {
        // Multiple sides of one triangle have splits. A strict interior
        // barycenter allows every perimeter subedge to survive without
        // forming triangles from three collinear boundary points.
        let center=ClippedVertex {
            uv:(v[0].uv+v[1].uv+v[2].uv)/3.0,
            pos:(v[0].pos+v[1].pos+v[2].pos)/3.0,
            boundary:Vec::new(),
        };
        let mut ring=Vec::new();
        for k in 0..3 {
            ring.push(v[k].clone());
            ring.append(&mut inserted[k]);
        }
        for k in 0..ring.len() {
            emit(out,source,[center.clone(),ring[k].clone(),ring[(k+1)%ring.len()].clone()],count,limit)?;
        }
    }
    Ok(())
}

type UvKey = (i64,i64);

fn uv_key(p: DVec2) -> Result<UvKey,String> {
    if !p.is_finite() || p.abs().max_element() > 1e8 {
        return Err("UV outside supported seam validation bounds".into());
    }
    Ok(((p.x*UV_KEY_SCALE).round() as i64,(p.y*UV_KEY_SCALE).round() as i64))
}

/// Check both the full local mesh incidence and every consecutive interval
/// of every source boundary edge. Across regions, all such intervals have
/// exactly the same endpoint positions from the global sample table.
fn validate_region(region: &RegionContours, sides: &SideMap,
    samples: &BTreeMap<usize,Vec<EdgeSample>>, tris: &[ClippedTriangle]) -> Result<(),String>
{
    let orientation = region.projection.du.cross(region.projection.dv).dot(region.normal);
    if !orientation.is_finite() || orientation == 0.0 {
        return Err("invalid region projection orientation".into());
    }
    let mut intervals: BTreeMap<usize,Vec<usize>> = sides.keys()
        .map(|&id|(id,vec![0;samples[&id].len()-1])).collect();
    // key -> (count, signed incidence, is a contour subedge)
    let mut incidence=BTreeMap::<(UvKey,UvKey),(usize,i32,bool)>::new();
    let mut vertices=BTreeMap::<UvKey,(DVec2,DVec3)>::new();
    let mut area=0.0;
    for t in tris {
        if t.mat!=region.mat { return Err("region material changed during seam synchronization".into()); }
        let v=&t.vertices;
        let ua=(v[1].uv-v[0].uv).perp_dot(v[2].uv-v[0].uv);
        let pa=(v[1].pos-v[0].pos).cross(v[2].pos-v[0].pos).dot(region.normal);
        if !ua.is_finite() || ua*orientation.signum()<=0.0 || !pa.is_finite() || pa<=0.0 {
            return Err("degenerate or reversed synchronized triangle".into());
        }
        area+=ua.abs()*0.5;
        let keys=[uv_key(v[0].uv)?,uv_key(v[1].uv)?,uv_key(v[2].uv)?];
        for k in 0..3 {
            if (v[k].pos-region.projection.map(v[k].uv)).length()>POS_EPS {
                return Err("synchronized vertex left its original planar chart".into());
            }
            let old=vertices.entry(keys[k]).or_insert((v[k].uv,v[k].pos));
            if (old.0-v[k].uv).length()>1e-9 || (old.1-v[k].pos).length()>1e-8 {
                return Err("distinct vertices share a seam-validation UV key".into());
            }
            for h in &v[k].boundary {
                let ss=samples.get(&h.edge).ok_or("unknown synchronized boundary edge")?;
                let s=ss[sample_index(ss,h.t)?];
                if h.t!=s.t || v[k].pos!=s.pos {
                    return Err("boundary point is not exactly canonical".into());
                }
            }
            let (a,b)=(keys[k],keys[(k+1)%3]);
            if a==b { return Err("collapsed edge in synchronized region".into()); }
            let pair=boundary_pair(&v[k],&v[(k+1)%3])?;
            if let Some((id,s,t))=pair {
                let ss=&samples[&id];
                let (i,j)=(sample_index(ss,s)?,sample_index(ss,t)?);
                if i.abs_diff(j)!=1 || (i<j)!=sides[&id].source.forward {
                    return Err(format!("missing or reversed sample interval on edge {id}"));
                }
                intervals.get_mut(&id).ok_or("unregistered boundary edge")?[i.min(j)]+=1;
            }
            let key=(a.min(b),a.max(b));
            let e=incidence.entry(key).or_insert((0,0,pair.is_some()));
            if e.2!=pair.is_some() { return Err("inconsistent boundary metadata on mesh edge".into()); }
            e.0+=1;
            e.1+=if a<b {1} else {-1};
        }
    }
    for (edge,(n,dir,boundary)) in incidence {
        if (boundary && n!=1) || (!boundary && (n!=2 || dir!=0)) {
            return Err(format!("non-conforming synchronized region edge {edge:?}: {n}"));
        }
    }
    for (id,counts) in intervals {
        if counts.iter().any(|&n|n!=1) {
            return Err(format!("incomplete or duplicated canonical interval on edge {id}"));
        }
    }
    if (area-region.area).abs()>1e-7*region.area.max(1.0) {
        return Err(format!("synchronized region area mismatch: {area} vs {}",region.area));
    }
    Ok(())
}

/// Synchronize all clipped regions of the given EdgeMap in one operation.
/// Every contour-side incidence of a shared edge must be supplied, including
/// locked and material/UV seam sides. An absent (e.g. degenerate/pass-through)
/// neighbor is an explicit error at this milestone, not an unsynchronized seam.
/// The caller receives a new result; original clip outputs remain unchanged.
pub fn synchronize_regions(regions: &[RegionContours], clips: &[ClipOutput],
    edges: &EdgeMap, max_output_tris: usize) -> Result<SyncOutput,String>
{
    if regions.is_empty() || regions.len()!=clips.len() {
        return Err("seam synchronization requires one clip output per region".into());
    }
    let before=clips.iter().try_fold(0usize,|n,c|n.checked_add(c.triangles.len()))
        .ok_or("input triangle count overflow")?;
    if before>max_output_tris { return Err("synchronized input triangle budget exceeded".into()); }

    let mut side_maps=Vec::with_capacity(regions.len());
    let mut uses=BTreeMap::<usize,usize>::new();
    let mut parameters=BTreeMap::<usize,Vec<f64>>::new();
    for (region,clip) in regions.iter().zip(clips) {
        let mut map=SideMap::new();
        if clip.triangles.is_empty() { return Err("empty clip output at seam synchronization".into()); }
        for &s in region.sides() {
            let id=s.source.edge;
            let e=edges.edges.get(id).ok_or("unknown canonical contour edge")?;
            if map.insert(id,s).is_some() {
                return Err(format!("source edge {id} occurs twice in one contour"));
            }
            if (region.projection.map(uv_at(&s,0.0))-e.a).length()>POS_EPS
                || (region.projection.map(uv_at(&s,1.0))-e.b).length()>POS_EPS {
                return Err(format!("chart contour disagrees with canonical edge {id}"));
            }
            *uses.entry(id).or_default()+=1;
            parameters.entry(id).or_insert_with(||vec![0.0,1.0]);
        }
        for t in &clip.triangles {
            for v in &t.vertices {
                for h in &v.boundary {
                    if !map.contains_key(&h.edge) {
                        return Err("clip boundary edge outside its region".into());
                    }
                    parameters.get_mut(&h.edge).unwrap().push(parameter(h.t)?);
                }
            }
        }
        side_maps.push(map);
    }
    let mut stats=SyncStats::default();
    let mut corners=BTreeMap::new();
    let mut samples=BTreeMap::new();
    for (id,mut ts) in parameters {
        let e=&edges.edges[id];
        if uses[&id]!=e.count as usize {
            return Err(format!("incomplete source edge {id} incidence: supplied {}, expected {}",uses[&id],e.count));
        }
        if e.count>1 { stats.shared_edges+=1; }
        let a=canonical_corner(&mut corners,e.a)?;
        let b=canonical_corner(&mut corners,e.b)?;
        if a==b { return Err(format!("collapsed canonical edge {id}")); }
        ts.sort_by(f64::total_cmp);
        let mut ss: Vec<EdgeSample>=Vec::new();
        for t in ts {
            if ss.last().is_some_and(|s|t-s.t<=PARAM_EPS) { continue; }
            let pos=if t==0.0 {a} else if t==1.0 {b} else {a.lerp(b,t)};
            if ss.last().is_some_and(|s|s.pos==pos) {
                return Err(format!("distinct edge {id} samples collapse in 3D"));
            }
            ss.push(EdgeSample {t,pos});
        }
        if ss.first().map(|s|s.t)!=Some(0.0) || ss.last().map(|s|s.t)!=Some(1.0) {
            return Err(format!("canonical edge {id} is missing endpoints"));
        }
        samples.insert(id,ss);
    }

    let mut outputs=Vec::with_capacity(clips.len());
    let mut count=0usize;
    for (i,clip) in clips.iter().enumerate() {
        let mut triangles=Vec::new();
        for t in &clip.triangles {
            subdivide(t,&side_maps[i],&samples,&mut triangles,&mut count,max_output_tris,&mut stats)
                .map_err(|e|format!("region {i}: {e}"))?;
        }
        validate_region(&regions[i],&side_maps[i],&samples,&triangles)
            .map_err(|e|format!("region {i}: {e}"))?;
        outputs.push(ClipOutput { triangles,stats:clip.stats.clone() });
    }
    stats.added_triangles=count-before;
    Ok(SyncOutput {outputs,samples,stats})
}
