//! Fine-to-coarse heightfield QEM. The result is a planar, periodically repeatable UV tile.
//! Collapses use sampled endpoints (never move a UV vertex off the heightfield).
//! Opposite boundary edges collapse in pairs; corners are immutable.
//! The quadric orders collapses, while a separate heightfield error test accepts them.

use crate::image_analysis::Gray;
use glam::{DVec2, DVec3};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

#[derive(Clone, Debug)]
pub struct Tile {
    pub uv: Vec<DVec2>,
    pub triangles: Vec<[usize; 3]>,
}

#[derive(Clone, Copy, Debug)]
pub struct TileOptions {
    /// Number of grid intervals along each side; bounded by the caller's memory policy.
    pub grid: usize,
    /// Approximate physical extent of one UV unit, in the same units as height/error.
    pub uv_scale_m: f64,
    pub height_m: f64,
    pub epsilon_m: f64,
    /// Soft cost preference, not a minimum allowed edge length.
    pub target_detail_m: f64,
    /// Optional target triangle count. Fidelity checks still take precedence.
    pub triangle_budget: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 16]);

impl Quadric {
    fn plane(a: DVec3, b: DVec3, c: DVec3) -> Self {
        let n = (b - a).cross(c - a).normalize_or_zero();
        let p = [n.x, n.y, n.z, -n.dot(a)];
        let mut q = Self::default();
        for i in 0..4 {
            for j in 0..4 {
                q.0[i * 4 + j] = p[i] * p[j];
            }
        }
        q
    }

    fn add(self, other: Self) -> Self {
        let mut q = self;
        for i in 0..16 {
            q.0[i] += other.0[i];
        }
        q
    }

    fn error(self, p: DVec3) -> f64 {
        let p = [p.x, p.y, p.z, 1.0];
        let mut e = 0.0;
        for i in 0..4 {
            for j in 0..4 {
                e += p[i] * self.0[i * 4 + j] * p[j];
            }
        }
        e.max(0.0)
    }
}

struct Vertex {
    uv: DVec2,
    p: DVec3,
    q: Quadric,
    faces: BTreeSet<usize>,
    version: u64,
    alive: bool,
}

// First prefer edges shorter than the physical soft target, then use
// QEM cost and deterministic endpoint/version tie-breaks.
type Candidate = Reverse<(u8, u64, usize, usize, u64, u64)>;

struct Decimator<'a> {
    img: &'a Gray,
    opt: TileOptions,
    n: usize,
    vertices: Vec<Vertex>,
    faces: Vec<Option<[usize; 3]>>,
    count: usize,
    heap: BinaryHeap<Candidate>,
}

impl<'a> Decimator<'a> {
    fn new(img: &'a Gray, opt: TileOptions) -> Self {
        let n = opt.grid;
        let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
        for y in 0..=n {
            for x in 0..=n {
                let uv = DVec2::new(x as f64 / n as f64, y as f64 / n as f64);
                vertices.push(Vertex {
                    uv,
                    p: DVec3::new(uv.x * opt.uv_scale_m, uv.y * opt.uv_scale_m,
                        img.sample(uv.x, uv.y) as f64 * opt.height_m),
                    q: Quadric::default(), faces: BTreeSet::new(), version: 0, alive: true,
                });
            }
        }
        let mut faces = Vec::with_capacity(2 * n * n);
        for y in 0..n {
            for x in 0..n {
                let a = y * (n + 1) + x;
                let b = a + 1;
                let d = a + n + 1;
                let c = d + 1;
                // Alternating diagonals avoid a systematic directional bias.
                let ts = if (x + y) % 2 == 0 { [[a,b,c], [a,c,d]] }
                    else { [[a,b,d], [b,c,d]] };
                for t in ts {
                    let f = faces.len();
                    let q = Quadric::plane(vertices[t[0]].p, vertices[t[1]].p, vertices[t[2]].p);
                    for i in t {
                        vertices[i].q = vertices[i].q.add(q);
                        vertices[i].faces.insert(f);
                    }
                    faces.push(Some(t));
                }
            }
        }
        let count = faces.len();
        let mut d = Self { img, opt, n, vertices, faces, count, heap: BinaryHeap::new() };
        d.rebuild_heap();
        d
    }

    fn xy(&self, v: usize) -> (usize, usize) {
        (v % (self.n + 1), v / (self.n + 1))
    }

    /// 0/1 = left/right, 2/3 = bottom/top. Corners belong to two sides.
    fn sides(&self, v: usize) -> u8 {
        let (x,y) = self.xy(v);
        (if x == 0 {1} else {0}) | (if x == self.n {2} else {0})
            | (if y == 0 {4} else {0}) | (if y == self.n {8} else {0})
    }

    fn opposite(&self, v: usize, side: u8) -> usize {
        let (x,y) = self.xy(v);
        match side {
            1 | 2 => y * (self.n + 1) + self.n - x,
            4 | 8 => (self.n - y) * (self.n + 1) + x,
            _ => unreachable!(),
        }
    }

    fn neighbors(&self, v: usize) -> BTreeSet<usize> {
        self.vertices[v].faces.iter().filter_map(|&f| self.faces[f])
            .flatten().filter(|&i| i != v).collect()
    }

    fn shared_faces(&self, a: usize, b: usize) -> Vec<usize> {
        self.vertices[a].faces.intersection(&self.vertices[b].faces).copied().collect()
    }

    fn pair(&self, a: usize, b: usize) -> Option<Option<(usize, usize)>> {
        let sa = self.sides(a);
        if sa.count_ones() > 1 { return None; } // immutable corner
        if sa == 0 { return Some(None); }
        if self.sides(b) & sa == 0 { return None; }
        let (c,d) = (self.opposite(a, sa), self.opposite(b, sa));
        if !self.vertices[c].alive || !self.vertices[d].alive { return None; }
        Some(Some((c,d)))
    }

    fn enqueue(&mut self, a: usize, b: usize) {
        if a == b || !self.vertices[a].alive || !self.vertices[b].alive { return; }
        if self.pair(a,b).is_none() { return; }
        let va = &self.vertices[a];
        let vb = &self.vertices[b];
        let q = va.q.add(vb.q);
        let len = (va.uv - vb.uv).length() * self.opt.uv_scale_m;
        // Soft preference: try sub-target edges before longer ones, but
        // never accept a collapse merely because the edge is short.
        // valid() still enforces the unchanged heightfield, link, winding
        // and aspect-ratio checks. Both classes may be collapsed; flat
        // regions can become much coarser than the target.
        let s = self.opt.target_detail_m.max(1e-9);
        let priority = if len < s { 0u8 } else { 1u8 };
        let score = q.error(vb.p) + self.opt.epsilon_m.powi(2) * 1e-5 * (len / s).powi(2);
        if score.is_finite() {
            self.heap.push(Reverse((priority, score.to_bits(), a, b, va.version, vb.version)));
        }
    }

    fn rebuild_heap(&mut self) {
        self.heap.clear();
        for a in 0..self.vertices.len() {
            if !self.vertices[a].alive { continue; }
            for b in self.neighbors(a) { self.enqueue(a,b); }
        }
    }

    fn area(&self, t: [usize; 3]) -> f64 {
        let [a,b,c] = t.map(|i| self.vertices[i].uv);
        (b-a).perp_dot(c-a)
    }

    fn aspect(&self, t: [usize; 3]) -> f64 {
        let [a,b,c] = t.map(|i| self.vertices[i].uv);
        ((a-b).length_squared() + (b-c).length_squared() + (c-a).length_squared())
            / self.area(t).max(1e-30)
    }

    /// Validate the cumulative vertical error against every original dense lattice point
    /// in the changed triangle, plus off-lattice probes. QEM plane-distance alone is not
    /// a bound on vertical displacement error.
    fn accurate(&self, t: [usize; 3]) -> bool {
        let [a,b,c] = t.map(|i| self.vertices[i].uv);
        let [ha,hb,hc] = t.map(|i| self.vertices[i].p.z);
        let area = (b-a).perp_dot(c-a);
        let tol = self.opt.epsilon_m + self.opt.height_m.abs() * 1e-7 + 1e-12;
        let good = |p: DVec2| {
            let wb = (p-a).perp_dot(c-a) / area;
            let wc = (b-a).perp_dot(p-a) / area;
            let wa = 1.0 - wb - wc;
            if wa < -1e-10 || wb < -1e-10 || wc < -1e-10 { return true; }
            let actual = self.img.sample(p.x,p.y) as f64 * self.opt.height_m;
            (actual - (wa*ha+wb*hb+wc*hc)).abs() <= tol
        };
        let n = self.n as f64;
        let lo = a.min(b).min(c) * n;
        let hi = a.max(b).max(c) * n;
        for y in lo.y.floor().max(0.0) as usize ..= hi.y.ceil().min(n) as usize {
            for x in lo.x.floor().max(0.0) as usize ..= hi.x.ceil().min(n) as usize {
                if !good(DVec2::new(x as f64/n,y as f64/n)) { return false; }
            }
        }
        [(a+b)*0.5, (b+c)*0.5, (c+a)*0.5, (a+b+c)/3.0].into_iter().all(good)
    }

    fn valid(&self, a: usize, b: usize) -> bool {
        if !self.vertices[a].alive || !self.vertices[b].alive { return false; }
        let shared = self.shared_faces(a,b);
        let boundary = self.sides(a) & self.sides(b) != 0;
        if shared.len() != if boundary {1} else {2} { return false; }
        // Link condition: prevent duplicate faces, pinches and non-manifold collapses.
        let na = self.neighbors(a);
        let nb = self.neighbors(b);
        let common: BTreeSet<_> = na.intersection(&nb).copied().collect();
        let opposite: BTreeSet<_> = shared.iter().filter_map(|&f| self.faces[f])
            .flatten().filter(|&i| i != a && i != b).collect();
        if common != opposite { return false; }
        for &f in &self.vertices[a].faces {
            let Some(old) = self.faces[f] else { continue; };
            if old.contains(&b) { continue; }
            let t = old.map(|i| if i == a { b } else { i });
            if self.area(t) <= 1e-14 { return false; }
            if self.aspect(t) > (self.aspect(old)*1.5).max(24.0) { return false; }
            if !self.accurate(t) { return false; }
        }
        true
    }

    fn collapse(&mut self, a: usize, b: usize, touched: &mut BTreeSet<usize>) {
        let incident: Vec<_> = self.vertices[a].faces.iter().copied().collect();
        touched.insert(a);
        touched.insert(b);
        for f in incident {
            let old = self.faces[f].unwrap();
            for v in old {
                self.vertices[v].faces.remove(&f);
                touched.insert(v);
            }
            if old.contains(&b) {
                self.faces[f] = None;
                self.count -= 1;
            } else {
                let t = old.map(|v| if v == a {b} else {v});
                self.faces[f] = Some(t);
                for v in t { self.vertices[v].faces.insert(f); }
            }
        }
        self.vertices[b].q = self.vertices[b].q.add(self.vertices[a].q);
        self.vertices[a].alive = false;
    }

    fn run(mut self) -> Tile {
        while let Some(Reverse((_,_,a,b,va,vb))) = self.heap.pop() {
            if self.opt.triangle_budget.is_some_and(|budget| self.count <= budget) { break; }
            if !self.vertices[a].alive || !self.vertices[b].alive
                || self.vertices[a].version != va || self.vertices[b].version != vb { continue; }
            let Some(pair) = self.pair(a,b) else { continue; };
            if !self.valid(a,b) { continue; }
            if let Some((c,d)) = pair {
                if !self.valid(c,d) { continue; }
                // Independent paired changes; don't overlap a face on very coarse tiles.
                let mut left = self.vertices[a].faces.clone();
                left.extend(self.vertices[b].faces.iter().copied());
                let mut right = self.vertices[c].faces.clone();
                right.extend(self.vertices[d].faces.iter().copied());
                if !left.is_disjoint(&right) { continue; }
            }
            let mut touched = BTreeSet::new();
            self.collapse(a,b,&mut touched);
            if let Some((c,d)) = pair { self.collapse(c,d,&mut touched); }
            for &v in &touched { self.vertices[v].version += 1; }
            for &v in &touched {
                if !self.vertices[v].alive { continue; }
                for w in self.neighbors(v) {
                    self.enqueue(v,w);
                    self.enqueue(w,v);
                }
            }
            if self.heap.len() > self.count.saturating_mul(24).max(1024) {
                self.rebuild_heap();
            }
        }
        let mut uv = Vec::new();
        let mut remap = vec![usize::MAX; self.vertices.len()];
        for (i,v) in self.vertices.iter().enumerate() {
            if v.alive && !v.faces.is_empty() {
                remap[i] = uv.len();
                uv.push(v.uv);
            }
        }
        let triangles = self.faces.into_iter().flatten().map(|t| t.map(|i| remap[i])).collect();
        Tile { uv, triangles }
    }
}

pub fn build_tile(img: &Gray, mut opt: TileOptions) -> Result<Tile, String> {
    if img.w == 0 || img.h == 0 || !img.data.iter().all(|v| v.is_finite()) {
        return Err("QEM requires a finite non-empty displacement map".into());
    }
    if ![opt.uv_scale_m,opt.height_m,opt.epsilon_m,opt.target_detail_m].iter().all(|x| x.is_finite())
        || opt.uv_scale_m <= 0.0 || opt.epsilon_m <= 0.0 || opt.target_detail_m <= 0.0 {
        return Err("invalid QEM scale, tolerance or detail size".into());
    }
    opt.grid = opt.grid.clamp(4,512);
    let (lo,hi) = img.data.iter().fold((f32::INFINITY,f32::NEG_INFINITY),
        |(lo,hi),&h| (lo.min(h),hi.max(h)));
    if (hi-lo) as f64 * opt.height_m.abs() <= opt.epsilon_m {
        return Ok(Tile {
            uv: vec![DVec2::ZERO,DVec2::X,DVec2::ONE,DVec2::Y],
            triangles: vec![[0,1,2],[0,2,3]],
        });
    }
    Ok(Decimator::new(img,opt).run())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn opts() -> TileOptions {
        TileOptions { grid: 32, uv_scale_m: 1.0, height_m: 0.1,
            epsilon_m: 0.002, target_detail_m: 0.005, triangle_budget: None }
    }

    #[test]
    fn short_edge_preference_is_not_a_collapse_acceptance_rule() {
        let img = Gray::new(4,4,vec![0.5;16]);
        let opt = TileOptions {grid:4,uv_scale_m:0.016,..opts()};
        let mut d=Decimator::new(&img,opt);
        d.heap.clear();
        // Both actual internal grid edges: 4 mm axis edge, ~5.66 mm diagonal.
        assert!(d.neighbors(6).contains(&7) && d.neighbors(6).contains(&12));
        d.enqueue(6,12);
        d.enqueue(6,7);
        let Reverse((priority,_,a,b,_,_))=d.heap.pop().unwrap();
        assert_eq!((priority,a,b),(0,6,7));
        let Reverse((priority,_,a,b,_,_))=d.heap.pop().unwrap();
        assert_eq!((priority,a,b),(1,6,12));
    }

    #[test]
    fn soft_five_mm_target_can_retain_sub_target_groove_edges() {
        let n=32usize;
        let img=Gray::new(n,n,(0..n*n).map(|i|
            if i%n==8 || i%n==9 {0.0} else {1.0}).collect());
        let opt=TileOptions {grid:n,uv_scale_m:0.02,height_m:0.01,
            epsilon_m:0.0002,target_detail_m:0.005,triangle_budget:None};
        let t=build_tile(&img,opt).unwrap();
        assert!(t.triangles.len()>2);
        // A 1.25 mm groove in a 20 mm tile requires finer-than-5 mm edges.
        assert!(t.triangles.iter().any(|f|(0..3).any(|k|
            (t.uv[f[k]]-t.uv[f[(k+1)%3]]).length()*opt.uv_scale_m<opt.target_detail_m)));
        let area:f64=t.triangles.iter().map(|f| {
            let [a,b,c]=f.map(|i|t.uv[i]);
            let cross=(b-a).perp_dot(c-a);
            assert!(cross>0.0);
            cross*0.5
        }).sum();
        assert!((area-1.0).abs()<1e-9);
        for y in 0..=n { for x in 0..=n {
            let p=DVec2::new(x as f64/n as f64,y as f64/n as f64);
            let mut found=false;
            for f in &t.triangles {
                let [a,b,c]=f.map(|i|t.uv[i]);
                let den=(b-a).perp_dot(c-a);
                let wb=(p-a).perp_dot(c-a)/den;
                let wc=(b-a).perp_dot(p-a)/den;
                let wa=1.0-wb-wc;
                if wa.min(wb).min(wc)>= -1e-10 {
                    let z=wa*img.sample(a.x,a.y) as f64+wb*img.sample(b.x,b.y) as f64
                        +wc*img.sample(c.x,c.y) as f64;
                    assert!((z-img.sample(p.x,p.y) as f64).abs()*opt.height_m
                        <= opt.epsilon_m+1e-9);
                    found=true;
                    break;
                }
            }
            assert!(found,"uncovered UV sample {p:?}");
        }}
    }

    #[test]
    fn flat_tile_is_two_triangles() {
        let t = build_tile(&Gray::new(16,16,vec![0.5;256]),opts()).unwrap();
        assert_eq!(t.triangles.len(),2);
        assert_eq!(t.uv.len(),4);
    }

    #[test]
    fn narrow_periodic_groove_preserves_area_and_boundary_pairs() {
        let n = 32;
        let img = Gray::new(n,n,(0..n*n).map(|i| if i%n == 8 || i%n == 9 {0.0} else {1.0}).collect());
        let t = build_tile(&img,opts()).unwrap();
        assert!(t.triangles.len() > 2);
        assert!(t.triangles.len() < 2*n*n);
        let side = |axis: usize, val: f64| {
            let mut v: Vec<_> = t.uv.iter().filter(|p| p[axis] == val).map(|p| p[1-axis]).collect();
            v.sort_by(f64::total_cmp);
            v
        };
        assert_eq!(side(0,0.0),side(0,1.0));
        assert_eq!(side(1,0.0),side(1,1.0));
        let mut area = 0.0;
        for f in &t.triangles {
            let [a,b,c] = f.map(|i|t.uv[i]);
            let cross = (b-a).perp_dot(c-a);
            assert!(cross > 0.0);
            area += cross * 0.5;
        }
        assert!((area-1.0).abs() < 1e-9);
        for y in 0..=n {
            for x in 0..=n {
                let p = DVec2::new(x as f64/n as f64,y as f64/n as f64);
                let mut found = false;
                for f in &t.triangles {
                    let [a,b,c] = f.map(|i| t.uv[i]);
                    let den = (b-a).perp_dot(c-a);
                    let wb = (p-a).perp_dot(c-a)/den;
                    let wc = (b-a).perp_dot(p-a)/den;
                    let wa = 1.0-wb-wc;
                    if wa.min(wb).min(wc) >= -1e-10 {
                        let z = wa*img.sample(a.x,a.y) as f64 + wb*img.sample(b.x,b.y) as f64 + wc*img.sample(c.x,c.y) as f64;
                        assert!((z-img.sample(p.x,p.y) as f64).abs()*0.1 <= 0.0020001);
                        found = true; break;
                    }
                }
                assert!(found);
            }
        }
    }
}
