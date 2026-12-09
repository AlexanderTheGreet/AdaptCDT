//! Stamp a pre-decimated QEM tile and clip each triangle against actual region
//! contours, including holes. Only boundary-intersecting triangles require a
//! local constrained triangulation. No original CAD diagonal is a constraint.
//! All work is in f64, in tile-local coordinates for numerical stability.

use crate::contours::{ContourSide, RegionContours};
use crate::qem_tile::Tile;
use glam::{DVec2, DVec3};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};
use std::collections::BTreeSet;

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

fn snap(p: DVec2,tri: &[DVec2;3]) -> DVec2 {
    for &v in tri { if (p-v).length() <= EPS { return v; } }
    // Project on the same ordered shared triangle edge from either side.
    for i in 0..3 {
        let (mut a,mut b) = (tri[i],tri[(i+1)%3]);
        if a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).is_gt() {
            std::mem::swap(&mut a,&mut b);
        }
        if let Some(t) = along(p,a,b) { return a+(b-a)*t; }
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
    Some((snap(a+(b-a)*lo,tri),snap(a+(b-a)*hi,tri)))
}

fn add_point(points: &mut Vec<DVec2>,p: DVec2) -> usize {
    if let Some(i) = points.iter().position(|q| (*q-p).length() <= EPS) { i }
    else { let i=points.len(); points.push(p); i }
}

fn local_triangulation(tri: [DVec2;3],cuts: &[(DVec2,DVec2)]) -> Result<Vec<[DVec2;3]>,String> {
    let mut points = tri.to_vec();
    let mut segments = Vec::new();
    for &(a,b) in cuts {
        let i=add_point(&mut points,a);
        let j=add_point(&mut points,b);
        if i != j { segments.push((i,j)); }
    }
    // Split each contour constraint at ALL incident vertices, including
    // collinear original boundary corners and coincident tile vertices.
    let mut constraints = BTreeSet::new();
    for (i,j) in segments {
        let mut chain: Vec<_> = points.iter().enumerate()
            .filter_map(|(k,&p)| along(p,points[i],points[j]).map(|t|(t,k))).collect();
        chain.sort_by(|a,b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for w in chain.windows(2) {
            let (a,b)=(w[0].1,w[1].1);
            if a != b { constraints.insert((a.min(b),a.max(b))); }
        }
    }
    let mut cdt = ConstrainedDelaunayTriangulation::<Point2<f64>>::new();
    let mut handles = Vec::with_capacity(points.len());
    for p in points {
        handles.push(cdt.insert(Point2::new(p.x,p.y))
            .map_err(|e|format!("tile clipping point insertion failed: {e:?}"))?);
    }
    for (a,b) in constraints {
        if handles[a] == handles[b] { continue; }
        if !cdt.can_add_constraint(handles[a],handles[b]) {
            return Err("crossing constraints in tile triangle".into());
        }
        cdt.add_constraint(handles[a],handles[b]);
    }
    // All points are inside or on the original convex triangle. Its corners
    // were inserted first, so the hull covers the original triangle.
    let mut out = Vec::new();
    let mut area=0.0;
    for f in cdt.inner_faces() {
        let v=f.vertices();
        let mut t=[DVec2::ZERO;3];
        for k in 0..3 {
            let p=v[k].position();
            t[k]=DVec2::new(p.x,p.y);
        }
        let a=(t[1]-t[0]).perp_dot(t[2]-t[0]);
        if a.abs() <= MIN_AREA2 { continue; }
        if a < 0.0 { t.swap(1,2); }
        area+=a.abs();
        out.push(t);
    }
    let want=(tri[1]-tri[0]).perp_dot(tri[2]-tri[0]);
    if (area-want).abs() > 1e-9*want.max(1.0) {
        return Err("local clipping triangulation did not cover its tile triangle".into());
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
                    local_triangulation(tri,&cuts).map_err(|e|format!("UV tile ({x},{y}), triangle {ti}: {e}"))?
                } else { vec![tri] };
                let mut emitted=false;
                for t in parts {
                    let center=origin+(t[0]+t[1]+t[2])/3.0;
                    if !whole_tile && !region.contains(center) { continue; }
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
