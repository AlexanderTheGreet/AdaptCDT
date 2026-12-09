//! Stamp a pre-decimated QEM tile and clip each triangle against actual region
//! contours, including holes. Only boundary-intersecting triangles require a
//! explicit intersection contour triangulation. No original CAD diagonal is a constraint.
//! All work is in f64, in tile-local coordinates for numerical stability.

use crate::contours::{ContourSide, RegionContours};
use crate::qem_tile::Tile;
use glam::{DVec2, DVec3};
use std::collections::{BTreeMap, BTreeSet};

const EPS: f64 = 1e-10;
const MIN_AREA2: f64 = 1e-18;

#[derive(Clone, Copy, Debug)]
pub struct ClipLimits {
    pub max_tiles: usize,
    /// Bound the stamped triangle count BEFORE allocating the result.
    pub max_candidate_tris: usize,
    pub max_output_tris: usize,
}
impl Default for ClipLimits {
    fn default() -> Self {
        Self { max_tiles: 1_000_000, max_candidate_tris: 20_000_000, max_output_tris: 8_000_000 }
    }
}

/// t is in canonical EdgeMap a->b direction, independent of UV orientation.
/// A contour corner may refer to two source edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryHit {
    pub edge: usize,
    pub t: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ClippedVertex {
    pub uv: DVec2,
    pub pos: DVec3,
    pub boundary: Vec<BoundaryHit>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ClippedTriangle {
    pub vertices: [ClippedVertex;3],
    pub stamp: [i64;2],
    pub tile_triangle: usize,
    pub mat: u16,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipStats {
    pub tiles_visited: usize,
    pub tiles_used: usize,
    pub whole_triangles: usize,
    pub boundary_triangles: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct ClipOutput {
    pub triangles: Vec<ClippedTriangle>,
    pub stats: ClipStats,
}

fn overlaps(a: DVec2,b: DVec2,lo: DVec2,hi: DVec2) -> bool {
    let pad = DVec2::splat(EPS);
    !(a.max(b)+pad).cmplt(lo).any() && !(hi+pad).cmplt(a.min(b)).any()
}

fn along(p: DVec2,a: DVec2,b: DVec2) -> Option<f64> {
    let d = b-a;
    let len2 = d.length_squared();
    if len2 <= EPS*EPS { return None; }
    let t = (p-a).dot(d)/len2;
    let c = a+d*t.clamp(0.0,1.0);
    if (p-c).length() <= EPS*4.0 { Some(t.clamp(0.0,1.0)) } else { None }
}

fn snap(p: DVec2,tri: &[DVec2;3],a: DVec2,b: DVec2) -> DVec2 {
    for &v in tri { if (p-v).length() <= EPS { return v; } }
    // Compute a crossing from the same ordered tile edge and contour segment
    // on either incident triangle, instead of projecting two independently
    // rounded half-plane clipping results onto that edge.
    for i in 0..3 {
        let (mut e0,mut e1) = (tri[i],tri[(i+1)%3]);
        if e0.x.total_cmp(&e1.x).then(e0.y.total_cmp(&e1.y)).is_gt() {
            std::mem::swap(&mut e0,&mut e1);
        }
        if let Some(projected) = along(p,e0,e1) {
            let d=e1-e0;
            let r=b-a;
            let det=d.perp_dot(r);
            let mut t=projected;
            if det.abs()>f64::EPSILON*d.length()*r.length()*8.0 {
                let crossing=(a-e0).perp_dot(r)/det;
                // Parallel/coincident and almost-parallel contacts retain the
                // finite segment endpoint parameter, not an extrapolation.
                if crossing.is_finite()
                    && (e0+d*crossing-p).length()<=EPS*8.0 {
                    t=crossing.clamp(0.0,1.0);
                }
            }
            let q=e0+d*t;
            if (q-e0).length()<=EPS { return e0; }
            if (q-e1).length()<=EPS { return e1; }
            return q;
        }
    }
    p
}

/// Clip a finite directed segment to a CCW triangle (three half-planes).
/// A point intersection is retained, since it can split a shared tile edge.
fn clip_segment(a: DVec2,b: DVec2,tri: &[DVec2;3]) -> Option<(DVec2,DVec2)> {
    let (mut lo,mut hi) = (0.0f64,1.0f64);
    for i in 0..3 {
        let p = tri[i];
        let d = tri[(i+1)%3]-p;
        let dist = |q: DVec2| {
            let v = d.perp_dot(q-p);
            if v.abs() <= EPS*d.length() { 0.0 } else { v }
        };
        let (u,v) = (dist(a),dist(b));
        if u < 0.0 && v < 0.0 { return None; }
        if u < 0.0 { lo = lo.max(u/(u-v)); }
        if v < 0.0 { hi = hi.min(u/(u-v)); }
        if lo > hi+EPS { return None; }
    }
    if lo > hi { let t=(lo+hi)*0.5; lo=t; hi=t; }
    Some((snap(a+(b-a)*lo,tri,a,b),snap(a+(b-a)*hi,tri,a,b)))
}

fn add_point(points: &mut Vec<DVec2>,p: DVec2) -> usize {
    if let Some(i) = points.iter().position(|q| (*q-p).length() <= EPS) { i }
    else { let i=points.len(); points.push(p); i }
}

type Edge = (usize,usize);

fn chain(points: &[DVec2],ids: impl Iterator<Item=usize>,a: usize,b: usize) -> Vec<usize> {
    let mut interior: Vec<_> = ids.filter(|&i|i!=a && i!=b)
        .filter_map(|i|along(points[i],points[a],points[b]).map(|t|(t,i)))
        .filter(|(t,_)|*t>0.0 && *t<1.0).collect();
    interior.sort_by(|a,b|a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut out=vec![a];
    out.extend(interior.into_iter().map(|(_,i)|i));
    out.push(b);
    out
}

fn insert_edge(edges: &mut BTreeSet<Edge>,a: usize,b: usize) -> Result<(),String> {
    if a==b { return Err("collapsed intersection contour edge".into()); }
    if edges.contains(&(b,a)) { return Err("opposing intersection contour edges".into()); }
    edges.insert((a,b));
    Ok(())
}

fn ring_area2(points: &[DVec2],ring: &[usize]) -> f64 {
    let o=points[ring[0]];
    (0..ring.len()).map(|i|(points[ring[i]]-o)
        .perp_dot(points[ring[(i+1)%ring.len()]]-o)).sum()
}

fn ring_contains(points: &[DVec2],ring: &[usize],p: DVec2) -> bool {
    let mut inside=false;
    for i in 0..ring.len() {
        let a=points[ring[i]]-p;
        let b=points[ring[(i+1)%ring.len()]]-p;
        if (a.y>0.0)!=(b.y>0.0) && a.x+(b.x-a.x)*(-a.y)/(b.y-a.y)>0.0 {
            inside=!inside;
        }
    }
    inside
}

/// Walk the directed intersection boundary, with the retained domain on the
/// left. At a touching vertex, take the next clockwise outgoing ray from the
/// reversed incoming ray (the left-face successor).
fn loops(points: &[DVec2],edges: &BTreeSet<Edge>) -> Result<Vec<Vec<usize>>,String> {
    let mut outgoing=vec![Vec::<usize>::new();points.len()];
    let mut incoming=vec![0usize;points.len()];
    for &(a,b) in edges {
        outgoing[a].push(b);
        incoming[b]+=1;
    }
    for i in 0..points.len() {
        if outgoing[i].len()!=incoming[i] {
            return Err(format!("open tile intersection contour at {:?}",points[i]));
        }
    }
    let mut successor=BTreeMap::<Edge,Edge>::new();
    let mut targets=BTreeSet::new();
    for &(a,b) in edges {
        let rev=points[a]-points[b];
        let angle=|c:usize| {
            let d=points[c]-points[b];
            (-rev.perp_dot(d)).atan2(rev.dot(d)).rem_euclid(std::f64::consts::TAU)
        };
        let c=*outgoing[b].iter().min_by(|&&i,&&j|angle(i).total_cmp(&angle(j)).then(i.cmp(&j)))
            .ok_or("missing intersection contour successor")?;
        if !targets.insert((b,c)) { return Err("ambiguous tile intersection contour successor".into()); }
        successor.insert((a,b),(b,c));
    }
    let mut visited=BTreeSet::new();
    let mut rings=Vec::new();
    for &seed in edges {
        if visited.contains(&seed) { continue; }
        let mut edge=seed;
        let mut ring=Vec::new();
        loop {
            if !visited.insert(edge) {
                if edge!=seed { return Err("intersection contour enters another loop".into()); }
                break;
            }
            ring.push(edge.0);
            edge=*successor.get(&edge).ok_or("missing contour successor")?;
        }
        if ring.len()<3 || ring_area2(points,&ring).abs()<=MIN_AREA2 {
            return Err("zero-area tile intersection contour".into());
        }
        rings.push(ring);
    }
    Ok(rings)
}

/// Collinear source corners and tile-edge split points are topological
/// vertices, not geometric bends. Temporarily remove them from earcut's
/// input, then restore EVERY original boundary split below. This avoids
/// triangulating floating-point slivers between nominally collinear points.
fn simplify_ring(points: &[DVec2],ring: &[usize]) -> Vec<usize> {
    let mut out=ring.to_vec();
    loop {
        if out.len()<=3 { break; }
        let n=out.len();
        let remove=(0..n).find(|&i| {
            let (a,b,c)=(points[out[(i+n-1)%n]],points[out[i]],points[out[(i+1)%n]]);
            along(b,a,c).is_some_and(|t|t>0.0 && t<1.0)
        });
        if let Some(i)=remove { out.remove(i); }
        else { break; }
    }
    out
}

fn triangulate_loops(points: &mut Vec<DVec2>,rings: &[Vec<usize>],boundary: &BTreeSet<Edge>)
    -> Result<Vec<[DVec2;3]>,String>
{
    if rings.is_empty() { return Ok(Vec::new()); }
    let areas:Vec<_>=rings.iter().map(|r|ring_area2(points,r)).collect();
    let outer:Vec<_>=(0..rings.len()).filter(|&i|areas[i]>0.0).collect();
    if outer.is_empty() { return Err("tile intersection has holes but no exterior".into()); }
    let mut children=vec![Vec::<usize>::new();rings.len()];
    for h in (0..rings.len()).filter(|&i|areas[i]<0.0) {
        // Use the smallest containing positive ring. In a valid intersection
        // a negative ring has exactly one immediate enclosing component.
        let owner=outer.iter().copied().filter(|&i|rings[h].iter()
            .any(|&v|ring_contains(points,&rings[i],points[v])))
            .min_by(|&i,&j|areas[i].total_cmp(&areas[j]))
            .ok_or("tile intersection hole outside every exterior")?;
        children[owner].push(h);
    }
    let mut raw=Vec::<[usize;3]>::new();
    for i in outer {
        let mut ids=simplify_ring(points,&rings[i]);
        let mut holes=Vec::new();
        for &h in &children[i] {
            holes.push(ids.len());
            ids.extend(simplify_ring(points,&rings[h]));
        }
        let flat:Vec<_>=ids.iter().flat_map(|&v|[points[v].x,points[v].y]).collect();
        let idx=earcutr::earcut(&flat,&holes,2).map_err(|e|format!("intersection polygon triangulation failed: {e:?}"))?;
        if idx.is_empty() || idx.len()%3!=0 || idx.iter().any(|&j|j>=ids.len()) {
            return Err("invalid intersection polygon triangulation".into());
        }
        for f in idx.chunks_exact(3) { raw.push([ids[f[0]],ids[f[1]],ids[f[2]]]); }
    }

    // Earcut may omit collinear points. Restore all original contour points
    // on each triangulated edge, including the shared tile-edge splits.
    // Splitting both incident triangles when necessary prevents T-junctions.
    let boundary_ids:BTreeSet<_>=boundary.iter().flat_map(|&(a,b)|[a,b]).collect();
    let mut faces=Vec::<[usize;3]>::new();
    for mut f in raw {
        let a=(points[f[1]]-points[f[0]]).perp_dot(points[f[2]]-points[f[0]]);
        if a.abs()<=MIN_AREA2 { return Err("degenerate polygon triangulation face".into()); }
        if a<0.0 { f.swap(1,2); }
        let mut perimeter=Vec::new();
        for k in 0..3 {
            let mut c=chain(points,boundary_ids.iter().copied(),f[k],f[(k+1)%3]);
            c.pop(); // next side supplies this endpoint
            perimeter.extend(c);
        }
        if perimeter.len()==3 { faces.push(f); }
        else {
            // A fan about a strict interior point preserves each boundary
            // subedge. No fan is used across a concave polygon or a hole:
            // the fan is only inside a single positive earcut triangle.
            let p=(points[f[0]]+points[f[1]]+points[f[2]])/3.0;
            let center=points.len();
            points.push(p);
            for k in 0..perimeter.len() {
                faces.push([center,perimeter[k],perimeter[(k+1)%perimeter.len()]]);
            }
        }
    }

    // Require a conforming, consistently oriented triangulation of the
    // exact intersection graph. A bad triangulation is an explicit error:
    // do not drop near-zero faces or silently lose split vertices.
    let mut incidence=BTreeMap::<Edge,(usize,i32)>::new();
    let mut area=0.0;
    for f in &faces {
        let a=(points[f[1]]-points[f[0]]).perp_dot(points[f[2]]-points[f[0]]);
        if a<=MIN_AREA2 || !a.is_finite() {
            return Err(format!("non-positive intersection triangulation face: {:?}",f.map(|i|points[i])));
        }
        area+=a;
        for k in 0..3 {
            let (a,b)=(f[k],f[(k+1)%3]);
            let entry=incidence.entry((a.min(b),a.max(b))).or_insert((0,0));
            entry.0+=1;
            entry.1+=if a<b {1} else {-1};
        }
    }
    for (&(a,b),&(n,orientation)) in &incidence {
        let forward=boundary.contains(&(a,b));
        let reverse=boundary.contains(&(b,a));
        if forward || reverse {
            if n!=1 || orientation!=if forward {1} else {-1} {
                return Err("intersection boundary edge incidence mismatch".into());
            }
        } else if n!=2 || orientation!=0 {
            return Err(format!("unmatched interior intersection edge {:?} -> {:?}",points[a],points[b]));
        }
    }
    for &(a,b) in boundary {
        if !incidence.contains_key(&(a.min(b),a.max(b))) {
            return Err("intersection polygon lost a required boundary split".into());
        }
    }
    let want: f64=areas.iter().sum();
    if (area-want).abs()>1e-9*want.max(1.0) {
        return Err(format!("intersection triangulation area mismatch: {area} vs {want}"));
    }
    Ok(faces.into_iter().map(|f|f.map(|i|points[i])).collect())
}

/// Construct the actual clipped-domain boundary instead of asking a
/// floating-point CDT to infer a hull from almost-collinear points.
/// The latter can create sliver faces *outside* a stamped triangle or
/// bypass a required edge split even when its total area is correct.
fn local_triangulation(tri: [DVec2;3],cuts: &[(DVec2,DVec2)],origin: DVec2,
    region: &RegionContours) -> Result<Vec<[DVec2;3]>,String>
{
    let mut points=tri.to_vec();
    let mut segments=Vec::<Edge>::new();
    let mirrored=region.rings[0].signed_area<0.0;
    for &(a,b) in cuts {
        let (a,b)=if mirrored {(b,a)} else {(a,b)};
        let i=add_point(&mut points,a);
        let j=add_point(&mut points,b);
        if i!=j { segments.push((i,j)); }
    }
    let mut boundary=BTreeSet::new();
    // All triangle-side pieces are explicitly split at the same contour
    // intersections; classify each piece, not an approximate CDT face.
    for k in 0..3 {
        let c=chain(&points,0..points.len(),k,(k+1)%3);
        for w in c.windows(2) {
            let (i,j)=(w[0],w[1]);
            let (a,b)=(points[i],points[j]);
            let mut coincident=None;
            for &(s,t) in &segments {
                if along(a,points[s],points[t]).is_some()
                    && along(b,points[s],points[t]).is_some() {
                    let inside=(b-a).dot(points[t]-points[s])>0.0;
                    if coincident.is_some_and(|v|v!=inside) {
                        return Err("inconsistent coincident intersection boundary".into());
                    }
                    coincident=Some(inside);
                }
            }
            let inside=coincident.unwrap_or_else(||region.contains(origin+(a+b)*0.5));
            if inside { insert_edge(&mut boundary,i,j)?; }
        }
    }
    // Region boundary segments within the triangle. Coincident tile sides
    // were handled above by their orientation, so are never duplicated.
    for &(s,t) in &segments {
        let c=chain(&points,0..points.len(),s,t);
        for w in c.windows(2) {
            let (i,j)=(w[0],w[1]);
            let on_tile_side=(0..3).any(|k|
                along(points[i],tri[k],tri[(k+1)%3]).is_some()
                && along(points[j],tri[k],tri[(k+1)%3]).is_some());
            if !on_tile_side { insert_edge(&mut boundary,i,j)?; }
        }
    }
    let rings=loops(&points,&boundary)?;
    let want=(tri[1]-tri[0]).perp_dot(tri[2]-tri[0]);
    let area:f64=rings.iter().map(|r|ring_area2(&points,r)).sum();
    if area<0.0 || area>want+1e-9*want.max(1.0) {
        return Err(format!("intersection area outside tile triangle: {area} vs {want}"));
    }
    let out=triangulate_loops(&mut points,&rings,&boundary)?;
    for t in &out {
        for &p in t {
            if (0..3).any(|k| {
                let d=tri[(k+1)%3]-tri[k];
                d.perp_dot(p-tri[k]) < -EPS*8.0*d.length()
            }) {
                return Err("intersection triangulation vertex outside tile triangle".into());
            }
        }
    }
    Ok(out)
}

fn vertex(p: DVec2,origin: DVec2,region: &RegionContours,sides: &[ContourSide]) -> ClippedVertex {
    let uv=p+origin;
    let mut boundary: Vec<_> = sides.iter().filter_map(|s| {
        along(p,s.a,s.b).map(|t|BoundaryHit { edge:s.source.edge,t:if s.source.forward {t} else {1.0-t} })
    }).collect();
    boundary.sort_by(|a,b| a.edge.cmp(&b.edge).then(a.t.total_cmp(&b.t)));
    boundary.dedup_by(|a,b| a.edge==b.edge && (a.t-b.t).abs() <= EPS);
    ClippedVertex { uv,pos:region.projection.map(uv),boundary }
}

/// Returns only the portion of the stamped QEM mesh inside the outer contour
/// and outside every hole, reprojected to the original plane. There is NO
/// fallback. In this stage distinct regions are clipped independently; the
/// canonical edge hits are retained for subsequent cross-region synchronization.
pub fn clip_tile(tile: &Tile,region: &RegionContours,limits: ClipLimits) -> Result<ClipOutput,String> {
    if tile.triangles.is_empty() || tile.uv.iter().any(|v| !v.is_finite()
        || v.x < 0.0 || v.y < 0.0 || v.x > 1.0 || v.y > 1.0) {
        return Err("invalid or empty QEM tile".into());
    }
    let mut tile_tris=Vec::with_capacity(tile.triangles.len());
    let mut tile_area2=0.0;
    for f in &tile.triangles {
        let mut t=[DVec2::ZERO;3];
        for k in 0..3 { t[k]=*tile.uv.get(f[k]).ok_or("QEM tile index out of range")?; }
        let area=(t[1]-t[0]).perp_dot(t[2]-t[0]);
        if area <= MIN_AREA2 { return Err("non-positive QEM tile triangle".into()); }
        tile_area2+=area;
        tile_tris.push(t);
    }
    if (tile_area2-2.0).abs()>1e-8 { return Err("QEM tile does not cover unit-square area".into()); }
    let lo=region.uv_min.floor();
    let hi=region.uv_max.ceil();
    if !lo.is_finite() || !hi.is_finite() || (hi-lo).min_element() <= 0.0
        || lo.abs().max(hi.abs()).max_element()>1e8 {
        return Err("unsupported UV tile bounds".into());
    }
    let nx=(hi.x-lo.x) as usize;
    let ny=(hi.y-lo.y) as usize;
    let tiles=nx.checked_mul(ny).ok_or("UV stamp count overflow")?;
    if tiles>limits.max_tiles { return Err(format!("UV tile budget exceeded: {tiles}")); }
    let candidates=tiles.checked_mul(tile_tris.len()).ok_or("stamped triangle count overflow")?;
    if candidates>limits.max_candidate_tris {
        return Err(format!("UV candidate triangle budget exceeded: {candidates}"));
    }
    let mut out=ClipOutput { triangles:Vec::new(),stats:ClipStats::default() };
    let mut area2=0.0;
    let source_sides: Vec<_> = region.sides().copied().collect();
    for y in lo.y as i64..hi.y as i64 {
        for x in lo.x as i64..hi.x as i64 {
            out.stats.tiles_visited+=1;
            let origin=DVec2::new(x as f64,y as f64);
            let mut sides=Vec::new();
            for s in &source_sides {
                let a=s.a-origin;
                let b=s.b-origin;
                if overlaps(a,b,DVec2::ZERO,DVec2::ONE) {
                    sides.push(ContourSide { a,b,source:s.source });
                }
            }
            // No boundary in a tile: it is entirely inside or outside.
            let whole_tile=sides.is_empty();
            if whole_tile && !region.contains(origin+DVec2::splat(0.5)) { continue; }
            let start=out.triangles.len();
            for (ti,&tri) in tile_tris.iter().enumerate() {
                let a=tri[0].min(tri[1]).min(tri[2]);
                let b=tri[0].max(tri[1]).max(tri[2]);
                let cuts: Vec<_> = sides.iter().filter(|s|overlaps(s.a,s.b,a,b))
                    .filter_map(|s|clip_segment(s.a,s.b,&tri)).collect();
                let boundary=!cuts.is_empty();
                let parts=if boundary {
                    local_triangulation(tri,&cuts,origin,region).map_err(|e|format!("UV tile ({x},{y}), triangle {ti}: {e}"))?
                } else { vec![tri] };
                let mut emitted=false;
                for t in parts {
                    let center=origin+(t[0]+t[1]+t[2])/3.0;
                    if !whole_tile && !region.contains(center) {
                        if boundary {
                            return Err(format!("intersection triangle outside region: tile ({x},{y}), triangle {ti}"));
                        }
                        continue;
                    }
                    if out.triangles.len()>=limits.max_output_tris {
                        return Err("UV clipped output triangle budget exceeded".into());
                    }
                    area2+=(t[1]-t[0]).perp_dot(t[2]-t[0]).abs();
                    let mut vertices=t.map(|p|vertex(p,origin,region,&sides));
                    let normal=(vertices[1].pos-vertices[0].pos).cross(vertices[2].pos-vertices[0].pos);
                    let dot=normal.dot(region.normal);
                    if !dot.is_finite() || dot==0.0 {
                        return Err("degenerate 3D reprojection of clipped triangle".into());
                    }
                    if dot<0.0 { vertices.swap(1,2); }
                    out.triangles.push(ClippedTriangle { vertices,stamp:[x,y],tile_triangle:ti,mat:region.mat });
                    emitted=true;
                }
                if emitted {
                    if boundary { out.stats.boundary_triangles+=1; }
                    else { out.stats.whole_triangles+=1; }
                }
            }
            if out.triangles.len()>start { out.stats.tiles_used+=1; }
        }
    }
    let actual=area2*0.5;
    if out.triangles.is_empty() || (actual-region.area).abs()>1e-7*region.area.max(1.0) {
        return Err(format!("UV clipping area mismatch: {actual} vs {}",region.area));
    }
    Ok(out)
}
