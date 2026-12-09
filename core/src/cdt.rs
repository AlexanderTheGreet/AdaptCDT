//! Step 4 + 5: per-triangle UV-space adaptive CDT, barycentric 3D reprojection,
//! winding repair and `disp_mask` evaluation (ENGINE_SPEC §3.4 / §3.5, §4).

use crate::image_analysis::{Gray, Sat};
use crate::mask::LockGrid;
use crate::params::Params;
use crate::topology::Tri;
use glam::{DVec2, DVec3};
use spade::handles::FixedVertexHandle;
use spade::{ConstrainedDelaunayTriangulation, HasPosition, Point2, Triangulation};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Final output vertex (one triangle corner).
#[derive(Clone, Copy, Debug)]
pub struct OutVert {
    pub pos: DVec3,
    pub uv: DVec2,
    pub mask: f32,
}

/// A watertight boundary split point on triangle side k (corner k → k+1).
#[derive(Clone, Copy, Debug)]
pub struct BoundaryPoint {
    /// Exact canonical 3D position (identical for every face sharing the edge).
    pub pos: DVec3,
    /// Parameter along the side in this triangle's direction, in (0,1).
    pub s: f64,
}

pub struct CdtCtx<'a> {
    pub img: &'a Gray,
    pub sat_importance: &'a Sat,
    pub height_m: f64,
    pub params: &'a Params,
    pub grid: &'a LockGrid,
}

#[derive(Clone, Copy)]
struct V {
    p: Point2<f64>,
    pos3: Option<DVec3>,
    uv: Option<DVec2>,
}

impl HasPosition for V {
    type Scalar = f64;
    fn position(&self) -> Point2<f64> {
        self.p
    }
}

impl From<Point2<f64>> for V {
    fn from(p: Point2<f64>) -> Self {
        V { p, pos3: None, uv: None }
    }
}

struct Cand {
    err: f64,
    tri: [usize; 3], // sorted fixed vertex indices
    pt: DVec2,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        // max-heap on error; tie-break on indices for determinism
        self.err.total_cmp(&o.err).then_with(|| o.tri.cmp(&self.tri))
    }
}

fn passthrough(tri: &Tri, ctx: &CdtCtx) -> Vec<[OutVert; 3]> {
    let mk = |k: usize| OutVert {
        pos: tri.p[k],
        uv: tri.uv[k],
        mask: if tri.degenerate { 0.0 } else { ctx.grid.mask(tri.p[k]) },
    };
    vec![[mk(0), mk(1), mk(2)]]
}

/// Process one triangle. `boundary[k]` are the shared edge split points of side k.
/// `interior_budget` caps the number of *interior* points inserted.
pub fn process_tri(
    tri: &Tri,
    boundary: &[Vec<BoundaryPoint>; 3],
    allow_refine: bool,
    interior_budget: usize,
    ctx: &CdtCtx,
) -> Vec<[OutVert; 3]> {
    // §4.1: zero-area UV / 3D => untouched, mask 0.
    if tri.degenerate {
        return passthrough(tri, ctx);
    }
    let img = ctx.img;
    let h = ctx.height_m;
    let has_boundary = boundary.iter().any(|b| !b.is_empty());

    // bounding box & §4.3 local normalisation to [0,1]^2
    let umin = tri.uv.iter().fold(DVec2::splat(f64::INFINITY), |a, b| a.min(*b));
    let umax = tri.uv.iter().fold(DVec2::splat(f64::NEG_INFINITY), |a, b| a.max(*b));
    let size = (umax - umin).max(DVec2::splat(1e-12));
    let to_n = |uv: DVec2| (uv - umin) / size;
    let to_uv = |q: DVec2| umin + q * size;
    let nuv = [to_n(tri.uv[0]), to_n(tri.uv[1]), to_n(tri.uv[2])];

    // §4.1 early exit: cheap tests (avg epsilon, flat importance)
    let mut refine = allow_refine && img.w > 0 && interior_budget > 0;
    if refine {
        let mean_eps = tri.eps.iter().map(|e| *e as f64).sum::<f64>() / 3.0;
        if mean_eps > h {
            refine = false;
        } else {
            let (du, dv) = (1.0 / img.w as f64, 1.0 / img.h as f64);
            let s = ctx.sat_importance.uv_rect_sum(umin.x - du, umin.y - dv, umax.x + du, umax.y + dv);
            if s <= 0.0 {
                refine = false;
            }
        }
    }
    if !refine && !has_boundary {
        return passthrough(tri, ctx);
    }

    // barycentric helpers in normalised UV space
    let area_n = (nuv[1] - nuv[0]).perp_dot(nuv[2] - nuv[0]);
    if !(area_n.abs() > 1e-14) {
        return passthrough(tri, ctx);
    }
    let bary = |q: DVec2| -> [f64; 3] {
        [
            (nuv[1] - q).perp_dot(nuv[2] - q) / area_n,
            (nuv[2] - q).perp_dot(nuv[0] - q) / area_n,
            (nuv[0] - q).perp_dot(nuv[1] - q) / area_n,
        ]
    };
    let map3 = |q: DVec2| -> DVec3 {
        let w = bary(q);
        tri.p[0] * w[0] + tri.p[1] * w[1] + tri.p[2] * w[2]
    };
    let height_at = |q: DVec2| -> f64 {
        let uv = to_uv(q);
        img.sample(uv.x, uv.y) as f64 * h
    };

    // ── CDT setup ──
    let mut cdt: ConstrainedDelaunayTriangulation<V> = ConstrainedDelaunayTriangulation::new();
    let mut corner = [FixedVertexHandle::from_index(0); 3];
    for k in 0..3 {
        match cdt.insert(V {
            p: Point2::new(nuv[k].x, nuv[k].y),
            pos3: Some(tri.p[k]),
            uv: Some(tri.uv[k]),
        }) {
            Ok(hd) => corner[k] = hd,
            Err(_) => return passthrough(tri, ctx),
        }
    }
    for k in 0..3 {
        let k1 = (k + 1) % 3;
        let mut chain = vec![corner[k]];
        for bp in &boundary[k] {
            let q = nuv[k].lerp(nuv[k1], bp.s);
            match cdt.insert(V {
                p: Point2::new(q.x, q.y),
                pos3: Some(bp.pos),
                uv: Some(tri.uv[k].lerp(tri.uv[k1], bp.s)),
            }) {
                Ok(hd) => chain.push(hd),
                Err(_) => return passthrough(tri, ctx),
            }
        }
        chain.push(corner[k1]);
        for w in chain.windows(2) {
            if w[0] != w[1] && cdt.can_add_constraint(w[0], w[1]) {
                cdt.add_constraint(w[0], w[1]);
            }
        }
    }

    // ── Error-driven greedy refinement ──
    if refine {
        let min_len = ctx.params.min_edge_len_m.max(1e-6) as f64;
        let pos_of = |cdt: &ConstrainedDelaunayTriangulation<V>, i: usize| {
            let p = cdt.vertex(FixedVertexHandle::from_index(i)).position();
            DVec2::new(p.x, p.y)
        };
        let eval = |cdt: &ConstrainedDelaunayTriangulation<V>, ids: [usize; 3]| -> Option<Cand> {
            let p = [pos_of(cdt, ids[0]), pos_of(cdt, ids[1]), pos_of(cdt, ids[2])];
            let p3 = [map3(p[0]), map3(p[1]), map3(p[2])];
            let longest = (p3[0] - p3[1]).length().max((p3[1] - p3[2]).length()).max((p3[2] - p3[0]).length());
            if longest < min_len {
                return None;
            }
            let hc = [height_at(p[0]), height_at(p[1]), height_at(p[2])];
            const W: [[f64; 3]; 7] = [
                [1. / 3., 1. / 3., 1. / 3.],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [2. / 3., 1. / 6., 1. / 6.],
                [1. / 6., 2. / 3., 1. / 6.],
                [1. / 6., 1. / 6., 2. / 3.],
            ];
            let mut best: Option<(f64, DVec2)> = None;
            for w in W {
                let q = p[0] * w[0] + p[1] * w[1] + p[2] * w[2];
                let err = (height_at(q) - (hc[0] * w[0] + hc[1] * w[1] + hc[2] * w[2])).abs();
                // local epsilon interpolated from the original corners
                let ow = bary(q);
                let eps = ow[0] * tri.eps[0] as f64 + ow[1] * tri.eps[1] as f64 + ow[2] * tri.eps[2] as f64;
                if err > eps && best.map_or(true, |b| err > b.0) {
                    best = Some((err, q));
                }
            }
            best.map(|(err, pt)| Cand { err, tri: ids, pt })
        };
        let mut heap: BinaryHeap<Cand> = BinaryHeap::new();
        for f in cdt.inner_faces() {
            let vs = f.vertices();
            let mut ids = [vs[0].fix().index(), vs[1].fix().index(), vs[2].fix().index()];
            ids.sort_unstable();
            if let Some(c) = eval(&cdt, ids) {
                heap.push(c);
            }
        }
        let limit = (ctx.params.max_verts_per_face as usize).min(cdt.num_vertices() + interior_budget);
        while let Some(c) = heap.pop() {
            if cdt.num_vertices() >= limit {
                break;
            }
            // lazy invalidation: is the candidate triangle still part of the CDT?
            let alive = cdt
                .vertex(FixedVertexHandle::from_index(c.tri[0]))
                .out_edges()
                .any(|e| {
                    e.face().as_inner().is_some_and(|f| {
                        let vs = f.vertices();
                        let mut ids = [vs[0].fix().index(), vs[1].fix().index(), vs[2].fix().index()];
                        ids.sort_unstable();
                        ids == c.tri
                    })
                });
            if !alive {
                continue;
            }
            let before = cdt.num_vertices();
            let hd = match cdt.insert(V { p: Point2::new(c.pt.x, c.pt.y), pos3: None, uv: None }) {
                Ok(hd) => hd,
                Err(_) => continue,
            };
            if cdt.num_vertices() == before {
                continue;
            }
            let mut fresh = Vec::new();
            for e in cdt.vertex(hd).out_edges() {
                if let Some(f) = e.face().as_inner() {
                    let vs = f.vertices();
                    let mut ids = [vs[0].fix().index(), vs[1].fix().index(), vs[2].fix().index()];
                    ids.sort_unstable();
                    if let Some(c) = eval(&cdt, ids) {
                        fresh.push(c);
                    }
                }
            }
            heap.extend(fresh);
        }
    }

    // ── Step 5: reprojection, winding repair, mask ──
    let mut cache: Vec<Option<OutVert>> = vec![None; cdt.num_vertices()];
    let mut out = Vec::with_capacity(cdt.num_inner_faces());
    for f in cdt.inner_faces() {
        let vs = f.vertices();
        let mut vv = [OutVert { pos: DVec3::ZERO, uv: DVec2::ZERO, mask: 0.0 }; 3];
        for k in 0..3 {
            let i = vs[k].fix().index();
            vv[k] = *cache[i].get_or_insert_with(|| {
                let d = vs[k].data();
                let p = vs[k].position();
                let q = DVec2::new(p.x, p.y);
                let pos = d.pos3.unwrap_or_else(|| map3(q));
                let uv = d.uv.unwrap_or_else(|| to_uv(q));
                OutVert { pos, uv, mask: ctx.grid.mask(pos) }
            });
        }
        // §4.2: flipped UV winding => repair against original face normal
        let n = (vv[1].pos - vv[0].pos).cross(vv[2].pos - vv[0].pos);
        if n.dot(tri.face_n) < 0.0 {
            vv.swap(1, 2);
        }
        out.push(vv);
    }
    out
}
