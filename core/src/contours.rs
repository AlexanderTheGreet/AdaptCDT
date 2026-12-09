//! Directed region half-edges -> closed UV contours, with canonical edge provenance.
//! Invalid, touching or ambiguous contours are explicit errors, never a CDT fallback.

use crate::topology::{quantize, PlanarRegion, QPos, RegionSide, Tri, UvProjection};
use glam::{DVec2, DVec3};
use std::collections::BTreeMap;

const JOIN_UV: f64 = 1e-6;
const JOIN_POS: f64 = 1e-5;
const INTERSECTION_EPS: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContourSide {
    pub a: DVec2,
    pub b: DVec2,
    pub source: RegionSide,
}

#[derive(Clone, Debug)]
pub struct ContourRing {
    pub sides: Vec<ContourSide>,
    pub signed_area: f64,
    pub is_hole: bool,
}

#[derive(Clone, Debug)]
pub struct RegionContours {
    pub rings: Vec<ContourRing>,
    pub projection: UvProjection,
    pub normal: DVec3,
    pub mat: u16,
    pub uv_min: DVec2,
    pub uv_max: DVec2,
    /// Positive UV area, excluding holes.
    pub area: f64,
}

fn cross_area(sides: &[ContourSide]) -> f64 {
    let origin = sides[0].a;
    sides.iter().map(|s| (s.a-origin).perp_dot(s.b-origin)*0.5).sum()
}

fn inside_ring(sides: &[ContourSide], p: DVec2) -> bool {
    // Half-open horizontal ray crossing: horizontal edges are ignored and
    // a ray through a contour vertex counts it only once.
    let mut inside = false;
    for s in sides {
        let a = s.a-p;
        let b = s.b-p;
        if (a.y > 0.0) != (b.y > 0.0)
            && a.x + (b.x-a.x)*(-a.y)/(b.y-a.y) > 0.0 {
            inside = !inside;
        }
    }
    inside
}

impl RegionContours {
    pub fn sides(&self) -> impl Iterator<Item = &ContourSide> {
        self.rings.iter().flat_map(|r| r.sides.iter())
    }

    /// Interior test (boundary convention is unspecified).
    pub fn contains(&self, uv: DVec2) -> bool {
        self.rings.iter().fold(false, |inside,r| inside ^ inside_ring(&r.sides,uv))
    }
}

fn touches(a: &ContourSide, b: &ContourSide) -> bool {
    let pad = DVec2::splat(INTERSECTION_EPS);
    if (a.a.max(a.b)+pad).cmplt(b.a.min(b.b)).any()
        || (b.a.max(b.b)+pad).cmplt(a.a.min(a.b)).any() {
        return false;
    }
    let sign = |p: DVec2,q: DVec2,r: DVec2| {
        let v = (q-p).perp_dot(r-p);
        let tol = INTERSECTION_EPS*(q-p).length();
        if v > tol { 1 } else if v < -tol { -1 } else { 0 }
    };
    sign(a.a,a.b,b.a)*sign(a.a,a.b,b.b) <= 0
        && sign(b.a,b.b,a.a)*sign(b.a,b.b,a.b) <= 0
}

/// Assemble loops using canonical 3D endpoint identities, NOT UV overlap.
/// Snap only consecutive endpoints already within the region's join tolerance.
/// A connected planar region must have one outer contour and zero or more
/// strictly interior, disjoint hole contours.
pub fn build_contours(region: &PlanarRegion, tris: &[Tri]) -> Result<RegionContours,String> {
    let projection = region.projection.ok_or("region has no affine UV projection")?;
    let orientation = projection.du.cross(projection.dv).dot(region.normal);
    if !orientation.is_finite() || orientation == 0.0 {
        return Err("invalid region orientation".into());
    }
    let n = region.boundary.len();
    if n < 3 { return Err("region has fewer than three boundary sides".into()); }
    let mut outgoing = BTreeMap::<QPos,usize>::new();
    let mut incoming = BTreeMap::<QPos,usize>::new();
    let mut sides = Vec::with_capacity(n);
    let mut endpoints = Vec::with_capacity(n);
    for (i,&s) in region.boundary.iter().enumerate() {
        let tri = tris.get(s.triangle).ok_or("boundary triangle index out of range")?;
        if s.side >= 3 { return Err("invalid region side index".into()); }
        let k = s.side;
        let l = (k+1)%3;
        let (p,q) = (tri.p[k],tri.p[l]);
        let (a,b) = (tri.uv[k],tri.uv[l]);
        if !a.is_finite() || !b.is_finite() || !p.is_finite() || !q.is_finite() {
            return Err("non-finite contour coordinates".into());
        }
        let (pk,qk) = (quantize(p),quantize(q));
        if pk == qk || (a-b).length() <= INTERSECTION_EPS {
            return Err("collapsed region boundary side".into());
        }
        if outgoing.insert(pk,i).is_some() || incoming.insert(qk,i).is_some() {
            return Err("branched or touching contour at canonical vertex".into());
        }
        endpoints.push((p,q,pk,qk));
        sides.push(ContourSide { a,b,source:s });
    }
    let mut next = Vec::with_capacity(n);
    for i in 0..n {
        let j = *outgoing.get(&endpoints[i].3).ok_or("open region contour")?;
        if (endpoints[i].1-endpoints[j].0).length() > JOIN_POS
            || (sides[i].b-sides[j].a).length() > JOIN_UV {
            return Err("discontinuous contour endpoint".into());
        }
        let b = sides[j].a;
        sides[i].b = b;
        if (sides[i].a-b).length() <= INTERSECTION_EPS {
            return Err("collapsed contour side after endpoint join".into());
        }
        next.push(j);
    }

    let mut visited = vec![false;n];
    let mut rings = Vec::new();
    for seed in 0..n {
        if visited[seed] { continue; }
        let mut i = seed;
        let mut ring = Vec::new();
        loop {
            if visited[i] {
                if i != seed { return Err("contour enters a different loop".into()); }
                break;
            }
            visited[i] = true;
            ring.push(sides[i]);
            i = next[i];
        }
        if ring.len() < 3 { return Err("contour loop has fewer than three sides".into()); }
        let area = cross_area(&ring);
        if !area.is_finite() || area.abs() <= INTERSECTION_EPS*INTERSECTION_EPS {
            return Err("zero-area or invalid contour loop".into());
        }
        rings.push(ContourRing { sides:ring,signed_area:area,is_hole:area*orientation < 0.0 });
    }
    let outer: Vec<_> = rings.iter().enumerate().filter(|(_,r)| !r.is_hole).map(|(i,_)|i).collect();
    if outer.len() != 1 { return Err("expected exactly one exterior contour".into()); }
    rings.swap(0,outer[0]);

    // Check intersections with an x-sorted broad phase. Adjacent sides may
    // meet at their shared endpoint but may not double back over one another.
    let mut order = Vec::new();
    for (ri,ring) in rings.iter().enumerate() {
        for (si,s) in ring.sides.iter().enumerate() {
            let t = &ring.sides[(si+1)%ring.sides.len()];
            let (d,e) = (s.a-s.b,t.b-t.a);
            if d.dot(e) > 0.0 && d.perp_dot(e).abs() <= INTERSECTION_EPS*d.length().max(e.length()) {
                return Err("overlapping adjacent contour sides".into());
            }
            order.push((ri,si,s.a.x.min(s.b.x)));
        }
    }
    order.sort_by(|a,b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    for (i,&(ra,sa,_)) in order.iter().enumerate() {
        let a = &rings[ra].sides[sa];
        for &(rb,sb,x) in &order[i+1..] {
            if x > a.a.x.max(a.b.x)+INTERSECTION_EPS { break; }
            if ra == rb {
                let len = rings[ra].sides.len();
                if (sa+1)%len == sb || (sb+1)%len == sa { continue; }
            }
            if touches(a,&rings[rb].sides[sb]) {
                return Err("intersecting or touching contour loops".into());
            }
        }
    }
    for i in 1..rings.len() {
        let p = rings[i].sides[0].a;
        if !inside_ring(&rings[0].sides,p) {
            return Err("hole outside exterior contour".into());
        }
        if (1..rings.len()).any(|j| i != j && inside_ring(&rings[j].sides,p)) {
            return Err("nested holes are not a single connected planar region".into());
        }
    }

    let area: f64 = rings.iter().map(|r| r.signed_area*orientation.signum()).sum();
    let mut source_area = 0.0;
    for &i in &region.triangles {
        let t = tris.get(i).ok_or("region triangle index out of range")?;
        source_area += (t.uv[1]-t.uv[0]).perp_dot(t.uv[2]-t.uv[0])*0.5*orientation.signum();
    }
    if area <= 0.0 || !source_area.is_finite()
        || (area-source_area).abs() > 1e-6*source_area.abs().max(1.0) {
        return Err(format!("contour/source UV area mismatch: {area} vs {source_area}"));
    }

    let uv_min = sides.iter().fold(DVec2::splat(f64::INFINITY),|v,s| v.min(s.a).min(s.b));
    let uv_max = sides.iter().fold(DVec2::splat(f64::NEG_INFINITY),|v,s| v.max(s.a).max(s.b));
    Ok(RegionContours { rings,projection,normal:region.normal,mat:region.mat,uv_min,uv_max,area })
}
