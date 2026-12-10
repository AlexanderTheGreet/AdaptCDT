//! Step 2 + 3: n-gon triangulation, canonical edge map, edge classification and
//! deterministic 1D edge sampling (ENGINE_SPEC §3.2 / §3.3).

use crate::image_analysis::Gray;
use crate::params::Params;
use glam::{DVec2, DVec3};
use rayon::prelude::*;
use std::collections::HashMap;

/// Quantisation grid for canonical edge keys: 0.1 mm.
pub const EDGE_QUANTUM_M: f64 = 1e-4;
/// Below this UV area (absolute, UV units²) a triangle is treated as degenerate.
pub const UV_AREA_EPS: f64 = 1e-9;

/// Flat view of the Blender mesh (ENGINE_SPEC §2).
pub struct MeshInput<'a> {
    pub positions: &'a [f32],    // N*3
    pub normals: &'a [f32],      // N*3
    pub loop_verts: &'a [u32],   // L
    pub loop_uvs: &'a [f32],     // L*2
    pub poly_starts: &'a [u32],  // P
    pub poly_totals: &'a [u32],  // P
    pub poly_mat_ids: &'a [u16], // P
    pub vert_epsilon: &'a [f32], // N
    pub disp_map: &'a [f32],     // H*W
    pub disp_w: usize,
    pub disp_h: usize,
    pub disp_height_m: f32,
    pub midlevel: f32,
}

impl MeshInput<'_> {
    pub fn validate(&self) -> Result<(), String> {
        let n = self.positions.len() / 3;
        let l = self.loop_verts.len();
        let p = self.poly_starts.len();
        if self.positions.len() % 3 != 0 || self.normals.len() != n * 3 {
            return Err("positions/normals must be float32[N, 3] with equal N".into());
        }
        if self.loop_uvs.len() != l * 2 {
            return Err("loop_uvs must be float32[L, 2] (L = len(loop_verts))".into());
        }
        if self.poly_totals.len() != p || self.poly_mat_ids.len() != p {
            return Err("poly_starts / poly_totals / poly_mat_ids must have equal length P".into());
        }
        if self.vert_epsilon.len() != n {
            return Err("vert_epsilon must have N entries".into());
        }
        if self.disp_map.len() != self.disp_w * self.disp_h {
            return Err("disp_map length does not match [H, W]".into());
        }
        if let Some(v) = self.loop_verts.iter().find(|v| **v as usize >= n) {
            return Err(format!("loop_verts index {v} out of range (N = {n})"));
        }
        for i in 0..p {
            let (s, t) = (self.poly_starts[i] as usize, self.poly_totals[i] as usize);
            if s.checked_add(t).map_or(true, |e| e > l) {
                return Err(format!("polygon {i} exceeds the loop array"));
            }
        }
        if self.positions.iter().any(|v| !v.is_finite()) {
            return Err("positions contain NaN/Inf".into());
        }
        Ok(())
    }
}

/// A triangle after n-gon triangulation. Everything downstream works on these.
#[derive(Clone, Debug)]
pub struct Tri {
    pub p: [DVec3; 3],
    pub n: [DVec3; 3],
    pub uv: [DVec2; 3],
    pub eps: [f32; 3],
    pub mat: u16,
    /// Geometric (or fallback vertex-average) normal, unit length, used for winding checks.
    pub face_n: DVec3,
    /// Zero-area UV / 3D => passed through untouched (spec §4.1).
    pub degenerate: bool,
}

pub fn uv_area2(uv: &[DVec2; 3]) -> f64 {
    (uv[1] - uv[0]).perp_dot(uv[2] - uv[0])
}

fn make_tri(inp: &MeshInput, loops: [usize; 3], mat: u16) -> Tri {
    let mut p = [DVec3::ZERO; 3];
    let mut n = [DVec3::ZERO; 3];
    let mut uv = [DVec2::ZERO; 3];
    let mut eps = [0.0f32; 3];
    for k in 0..3 {
        let v = inp.loop_verts[loops[k]] as usize;
        p[k] = DVec3::new(
            inp.positions[v * 3] as f64,
            inp.positions[v * 3 + 1] as f64,
            inp.positions[v * 3 + 2] as f64,
        );
        n[k] = DVec3::new(
            inp.normals[v * 3] as f64,
            inp.normals[v * 3 + 1] as f64,
            inp.normals[v * 3 + 2] as f64,
        );
        uv[k] = DVec2::new(inp.loop_uvs[loops[k] * 2] as f64, inp.loop_uvs[loops[k] * 2 + 1] as f64);
        let e = inp.vert_epsilon[v];
        eps[k] = if e.is_finite() && e > 1e-6 { e } else { 1e-6 };
    }
    let cross = (p[1] - p[0]).cross(p[2] - p[0]);
    let area3_degenerate = cross.length() < 1e-12;
    let face_n = if !area3_degenerate {
        cross.normalize()
    } else {
        let s = n[0] + n[1] + n[2];
        if s.length() > 1e-12 { s.normalize() } else { DVec3::Z }
    };
    let ua = uv_area2(&uv).abs();
    let degenerate = area3_degenerate || !(ua >= UV_AREA_EPS) || uv.iter().any(|u| !u.is_finite());
    Tri { p, n, uv, eps, mat, face_n, degenerate }
}

/// Step 2.1: triangulate every polygon. Triangles keep mat id, 3D and UV of the source corners.
pub fn triangulate(inp: &MeshInput) -> Vec<Tri> {
    triangulate_with_loops(inp).0
}

/// Same triangulation and ordering, with source loop provenance for extra UV
/// attributes. Do not recover auxiliary UVs by guessing a containing face.
pub(crate) fn triangulate_with_loops(inp: &MeshInput) -> (Vec<Tri>, Vec<[usize;3]>) {
    let mut out = Vec::with_capacity(inp.poly_starts.len());
    let mut provenance = Vec::with_capacity(inp.poly_starts.len());
    for pi in 0..inp.poly_starts.len() {
        let s = inp.poly_starts[pi] as usize;
        let t = inp.poly_totals[pi] as usize;
        let mat = inp.poly_mat_ids[pi];
        if t < 3 { continue; }
        if t == 3 {
            let ids = [s,s+1,s+2];
            out.push(make_tri(inp,ids,mat));
            provenance.push(ids);
            continue;
        }
        for [a,b,c] in triangulate_ngon(inp,s,t) {
            let ids = [s+a,s+b,s+c];
            out.push(make_tri(inp,ids,mat));
            provenance.push(ids);
        }
    }
    (out,provenance)
}

/// Earcut in the polygon's best-fit plane; fan fallback for degenerate polygons.
fn triangulate_ngon(inp: &MeshInput, s: usize, t: usize) -> Vec<[usize; 3]> {
    let pos = |k: usize| {
        let v = inp.loop_verts[s + k] as usize;
        DVec3::new(
            inp.positions[v * 3] as f64,
            inp.positions[v * 3 + 1] as f64,
            inp.positions[v * 3 + 2] as f64,
        )
    };
    // Newell normal
    let mut nn = DVec3::ZERO;
    for k in 0..t {
        let (a, b) = (pos(k), pos((k + 1) % t));
        nn += DVec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        );
    }
    let fan = || (1..t - 1).map(|k| [0, k, k + 1]).collect::<Vec<_>>();
    if nn.length() < 1e-14 {
        return fan();
    }
    let nn = nn.normalize();
    let helper = if nn.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let ax = nn.cross(helper).normalize();
    let ay = nn.cross(ax);
    let flat: Vec<f64> = (0..t)
        .flat_map(|k| {
            let p = pos(k);
            [p.dot(ax), p.dot(ay)]
        })
        .collect();
    let idx = match earcutr::earcut(&flat, &[], 2) {
        Ok(i) if i.len() == (t - 2) * 3 => i,
        _ => return fan(),
    };
    idx.chunks_exact(3)
        .map(|c| {
            let (a, b, cc) = (c[0], c[1], c[2]);
            // keep the polygon's winding
            let n3 = (pos(b) - pos(a)).cross(pos(cc) - pos(a));
            if n3.dot(nn) < 0.0 { [a, cc, b] } else { [a, b, cc] }
        })
        .collect()
}

// ───────────────────────────── canonical edge map ─────────────────────────────

pub type QPos = [i64; 3];

#[inline]
pub fn quantize(p: DVec3) -> QPos {
    [
        (p.x / EDGE_QUANTUM_M).round() as i64,
        (p.y / EDGE_QUANTUM_M).round() as i64,
        (p.z / EDGE_QUANTUM_M).round() as i64,
    ]
}

#[derive(Clone, Debug)]
pub struct EdgeInfo {
    /// Canonical endpoints (key order) in 3D and, from the first triangle that used the edge, in UV.
    pub a: DVec3,
    pub b: DVec3,
    pub uv_a: DVec2,
    pub uv_b: DVec2,
    pub count: u32,
    pub normals: Vec<DVec3>,
    pub eps: f32,
    /// Edge belongs to a degenerate triangle: locked and never subdivided.
    pub force_lock: bool,
    pub lock: bool,
    /// Interior split parameters along a→b, strictly inside (0,1), ascending.
    pub ts: Vec<f32>,
}

pub struct EdgeMap {
    pub edges: Vec<EdgeInfo>,
    /// For each triangle and side k (corner k → corner k+1): (edge index, same direction as canonical).
    pub tri_edges: Vec<[(usize, bool); 3]>,
}

pub fn build_edge_map(tris: &[Tri]) -> EdgeMap {
    let mut lookup: HashMap<(QPos, QPos), usize> = HashMap::with_capacity(tris.len() * 2);
    let mut edges: Vec<EdgeInfo> = Vec::with_capacity(tris.len() * 2);
    let mut tri_edges = Vec::with_capacity(tris.len());
    for tri in tris {
        let mut te = [(0usize, true); 3];
        for k in 0..3 {
            let k1 = (k + 1) % 3;
            let (qa, qb) = (quantize(tri.p[k]), quantize(tri.p[k1]));
            let fwd = qa <= qb;
            let key = if fwd { (qa, qb) } else { (qb, qa) };
            let eps = tri.eps[k].min(tri.eps[k1]);
            let idx = *lookup.entry(key).or_insert_with(|| {
                let (a, b, ua, ub) = if fwd {
                    (tri.p[k], tri.p[k1], tri.uv[k], tri.uv[k1])
                } else {
                    (tri.p[k1], tri.p[k], tri.uv[k1], tri.uv[k])
                };
                edges.push(EdgeInfo {
                    a,
                    b,
                    uv_a: ua,
                    uv_b: ub,
                    count: 0,
                    normals: Vec::new(),
                    eps,
                    force_lock: false,
                    lock: false,
                    ts: Vec::new(),
                });
                edges.len() - 1
            });
            let e = &mut edges[idx];
            e.count += 1;
            if e.normals.len() < 3 {
                e.normals.push(tri.face_n);
            }
            e.eps = e.eps.min(eps);
            if tri.degenerate || key.0 == key.1 {
                e.force_lock = true;
            }
            te[k] = (idx, fwd);
        }
        tri_edges.push(te);
    }
    EdgeMap { edges, tri_edges }
}

/// Step 3.1: Lock (open / non-manifold / sharp / degenerate) vs Smooth.
pub fn classify_edges(map: &mut EdgeMap, corner_angle_deg: f32) {
    let cos_thr = (corner_angle_deg.clamp(0.0, 180.0) as f64).to_radians().cos();
    for e in &mut map.edges {
        e.lock = if e.force_lock || e.count != 2 {
            true
        } else {
            e.normals[0].dot(e.normals[1]) < cos_thr
        };
    }
}

/// Step 3.2: deterministic 1D adaptive split of every unique edge (done once, shared by all faces).
pub fn sample_edges(map: &mut EdgeMap, macro_disp: &Gray, height_m: f64, params: &Params) {
    let min_len = params.min_edge_len_m.max(1e-6) as f64;
    map.edges.par_iter_mut().for_each(|e| {
        e.ts.clear();
        if e.force_lock || e.eps as f64 >= height_m || macro_disp.w == 0 {
            return;
        }
        let len = (e.b - e.a).length();
        if len < 2.0 * min_len {
            return;
        }
        let cap = (params.max_verts_per_face as usize).saturating_sub(3) / 3;
        e.ts = split_1d(e, macro_disp, height_m, len, min_len, cap);
    });
}

/// Greedy (largest error first) 1D bisection. Per-edge point count is capped so that a
/// triangle's boundary alone can never exceed `max_verts_per_face`. Deterministic.
fn split_1d(e: &EdgeInfo, img: &Gray, h: f64, len: f64, min_len: f64, cap: usize) -> Vec<f32> {
    use std::collections::BinaryHeap;
    let val = |t: f64| {
        let uv = e.uv_a.lerp(e.uv_b, t);
        img.sample(uv.x, uv.y) as f64 * h
    };
    let seg_err = |t0: f64, t1: f64| -> f64 {
        let (v0, v1) = (val(t0), val(t1));
        [0.25, 0.5, 0.75]
            .iter()
            .map(|f| (val(t0 + (t1 - t0) * f) - (v0 + (v1 - v0) * f)).abs())
            .fold(0.0, f64::max)
    };
    // (error bits, t0 bits, t1 bits, depth); non-negative f64 bit patterns order like the values.
    let mut heap: BinaryHeap<(u64, u64, u64, u32)> = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<_>, t0: f64, t1: f64, depth: u32| {
        if depth < 14 && (t1 - t0) * len >= 2.0 * min_len {
            let err = seg_err(t0, t1);
            if err > e.eps as f64 {
                heap.push((err.to_bits(), t0.to_bits(), t1.to_bits(), depth));
            }
        }
    };
    push(&mut heap, 0.0, 1.0, 0);
    let mut ts: Vec<f32> = Vec::new();
    while let Some((_, b0, b1, d)) = heap.pop() {
        if ts.len() >= cap {
            break;
        }
        let (t0, t1) = (f64::from_bits(b0), f64::from_bits(b1));
        let tm = 0.5 * (t0 + t1);
        ts.push(tm as f32);
        push(&mut heap, t0, tm, d + 1);
        push(&mut heap, tm, t1, d + 1);
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    ts.dedup();
    ts
}
// ─────────────────────────── planar UV regions ───────────────────────────

/// Conservative tolerances in the mesh's input coordinate space.
/// The angular test alone is not sufficient: flattening a slightly bent patch
/// to a single affine UV plane could move the original surface.
const REGION_POS_EPS: f64 = 1e-5;
const REGION_UV_EPS: f64 = 1e-6;
const REGION_JACOBIAN_REL_EPS: f64 = 1e-4;
const REGION_ANGLE_DEG: f64 = 1.0;

/// One affine UV -> original 3D plane mapping, using a local origin so large
/// positive and negative UV tile offsets do not require a large intercept.
#[derive(Clone, Copy, Debug)]
pub struct UvProjection {
    pub uv_origin: DVec2,
    pub pos_origin: DVec3,
    pub du: DVec3,
    pub dv: DVec3,
}

impl UvProjection {
    pub fn from_tri(tri: &Tri) -> Option<Self> {
        if tri.degenerate {
            return None;
        }
        let a = tri.uv[1] - tri.uv[0];
        let b = tri.uv[2] - tri.uv[0];
        let det = a.perp_dot(b);
        if !det.is_finite() || det.abs() < UV_AREA_EPS {
            return None;
        }
        let x = tri.p[1] - tri.p[0];
        let y = tri.p[2] - tri.p[0];
        let du = (x * b.y - y * a.y) / det;
        let dv = (y * a.x - x * b.x) / det;
        if !du.is_finite() || !dv.is_finite() {
            return None;
        }
        Some(Self { uv_origin: tri.uv[0], pos_origin: tri.p[0], du, dv })
    }

    pub fn map(&self, uv: DVec2) -> DVec3 {
        let q = uv - self.uv_origin;
        self.pos_origin + self.du * q.x + self.dv * q.y
    }

    fn agrees(&self, other: &Self, tri: &Tri) -> bool {
        // Matching endpoints alone does not establish an affine chart:
        // two faces can have different UV stretching perpendicular to their edge.
        let same_derivative = |a: DVec3, b: DVec3| {
            (a - b).length() <= REGION_JACOBIAN_REL_EPS * a.length().max(b.length()).max(1e-8)
        };
        same_derivative(self.du, other.du)
            && same_derivative(self.dv, other.dv)
            && (0..3).all(|k| (self.map(tri.uv[k]) - tri.p[k]).length() <= REGION_POS_EPS)
    }
}

/// A directed source triangle side on the boundary of a region. The direction
/// follows source winding; the canonical edge ID/direction permit later seam
/// synchronization. Inner (hole) boundaries have the opposite winding to
/// outer boundaries in a consistently oriented chart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionSide {
    pub triangle: usize,
    pub side: usize,
    pub edge: usize,
    pub forward: bool,
}

/// A connected, same-material planar chart. Original triangle indices are
/// retained for provenance; only region boundary sides constrain remeshing.
/// A degenerate triangle is a singleton with no projection.
#[derive(Clone, Debug)]
pub struct PlanarRegion {
    pub triangles: Vec<usize>,
    pub boundary: Vec<RegionSide>,
    pub mat: u16,
    pub normal: DVec3,
    pub projection: Option<UvProjection>,
}

/// Merge triangles through compatible, exactly two-sided canonical 3D edges.
///
/// UV overlap alone never establishes adjacency. A shared edge must agree in
/// both actual 3D position and UV (not modulo one), with opposite winding,
/// the same material, compatible normals and the same affine UV->3D map.
/// Every candidate is also compared against the seed chart, preventing
/// cumulative normal/position drift through a long chain of faces.
///
/// Boundary sides are left as directed half-edges rather than polygons: this
/// retains inner rings, material seams and original canonical edge identities
/// for the next clipping stage. No source geometry is modified.
pub fn merge_coplanar_regions(tris: &[Tri], edges: &EdgeMap) -> Vec<PlanarRegion> {
    let projections: Vec<_> = tris.iter().map(UvProjection::from_tri).collect();
    let mut uses = vec![Vec::<RegionSide>::new(); edges.edges.len()];
    for (ti, sides) in edges.tri_edges.iter().enumerate() {
        for (k, &(edge, forward)) in sides.iter().enumerate() {
            uses[edge].push(RegionSide { triangle: ti, side: k, edge, forward });
        }
    }

    let cos_limit = REGION_ANGLE_DEG.to_radians().cos();
    let compatible = |i: usize, j: usize| {
        let (a, b) = (&tris[i], &tris[j]);
        if a.mat != b.mat || a.face_n.dot(b.face_n) <= cos_limit {
            return false;
        }
        match (projections[i], projections[j]) {
            (Some(pa), Some(pb)) => pa.agrees(&pb, b) && pb.agrees(&pa, a),
            _ => false,
        }
    };

    let mut graph = vec![Vec::<usize>::new(); tris.len()];
    // An edge is removable only if it independently passed every join test.
    let mut removable = vec![false; edges.edges.len()];
    for (ei, incidents) in uses.iter().enumerate() {
        let [a, b] = incidents.as_slice() else { continue; };
        let e = &edges.edges[ei];
        if e.count != 2 || e.force_lock || e.lock || a.triangle == b.triangle
            || a.forward == b.forward || !compatible(a.triangle, b.triangle) {
            continue;
        }
        let (ta, tb) = (&tris[a.triangle], &tris[b.triangle]);
        let (a0, a1) = (a.side, (a.side + 1) % 3);
        let (b0, b1) = (b.side, (b.side + 1) % 3);
        // The edge map quantizes positions. Verify the actual endpoints so a
        // quantization collision cannot join a pair of separated surfaces.
        let endpoints_agree = (ta.p[a0] - tb.p[b1]).length() <= REGION_POS_EPS
            && (ta.p[a1] - tb.p[b0]).length() <= REGION_POS_EPS
            && (ta.uv[a0] - tb.uv[b1]).length() <= REGION_UV_EPS
            && (ta.uv[a1] - tb.uv[b0]).length() <= REGION_UV_EPS;
        if !endpoints_agree {
            continue;
        }
        graph[a.triangle].push(b.triangle);
        graph[b.triangle].push(a.triangle);
        removable[ei] = true;
    }

    let mut region_of = vec![usize::MAX; tris.len()];
    let mut regions = Vec::new();
    for seed in 0..tris.len() {
        if region_of[seed] != usize::MAX {
            continue;
        }
        let id = regions.len();
        let mut members = vec![seed];
        region_of[seed] = id;
        let mut cursor = 0;
        while cursor < members.len() {
            let ti = members[cursor];
            cursor += 1;
            for &next in &graph[ti] {
                if region_of[next] == usize::MAX && compatible(seed, next) {
                    region_of[next] = id;
                    members.push(next);
                }
            }
        }
        members.sort_unstable();
        regions.push(PlanarRegion {
            triangles: members,
            boundary: Vec::new(),
            mat: tris[seed].mat,
            normal: tris[seed].face_n,
            projection: projections[seed],
        });
    }

    for (ti, sides) in edges.tri_edges.iter().enumerate() {
        let id = region_of[ti];
        for (side, &(edge, forward)) in sides.iter().enumerate() {
            let internal = removable[edge]
                && uses[edge].iter().all(|u| region_of[u.triangle] == id);
            if !internal {
                regions[id].boundary.push(RegionSide { triangle: ti, side, edge, forward });
            }
        }
    }
    regions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_input<'a>(
        pos: &'a [f32], nrm: &'a [f32], lv: &'a [u32], uv: &'a [f32], ps: &'a [u32], pt: &'a [u32], pm: &'a [u16], eps: &'a [f32],
    ) -> MeshInput<'a> {
        MeshInput {
            positions: pos, normals: nrm, loop_verts: lv, loop_uvs: uv, poly_starts: ps, poly_totals: pt,
            poly_mat_ids: pm, vert_epsilon: eps, disp_map: &[], disp_w: 0, disp_h: 0, disp_height_m: 0.1, midlevel: 0.5,
        }
    }

    #[test]
    fn ngon_earcut_concave_l_shape() {
        // L-shaped hexagon in XY
        let pts: [[f32; 3]; 6] = [[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [1., 1., 0.], [1., 2., 0.], [0., 2., 0.]];
        let pos: Vec<f32> = pts.iter().flatten().copied().collect();
        let nrm: Vec<f32> = (0..6).flat_map(|_| [0., 0., 1.]).collect();
        let lv: Vec<u32> = (0..6).collect();
        let uv: Vec<f32> = pts.iter().flat_map(|p| [p[0] / 2., p[1] / 2.]).collect();
        let inp = quad_input(&pos, &nrm, &lv, &uv, &[0], &[6], &[7], &[0.001; 6]);
        let tris = triangulate(&inp);
        assert_eq!(tris.len(), 4);
        let area: f64 = tris.iter().map(|t| (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]).length() * 0.5).sum();
        assert!((area - 3.0).abs() < 1e-9);
        assert!(tris.iter().all(|t| t.mat == 7 && t.face_n.z > 0.99));
    }

    #[test]
    fn open_edge_is_locked_internal_is_smooth() {
        let pos: Vec<f32> = vec![0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0.];
        let nrm: Vec<f32> = (0..4).flat_map(|_| [0., 0., 1.]).collect();
        let lv = vec![0, 1, 2, 0, 2, 3];
        let uv: Vec<f32> = vec![0., 0., 1., 0., 1., 1., 0., 0., 1., 1., 0., 1.];
        let inp = quad_input(&pos, &nrm, &lv, &uv, &[0, 3], &[3, 3], &[0, 0], &[0.001; 4]);
        let tris = triangulate(&inp);
        let mut em = build_edge_map(&tris);
        classify_edges(&mut em, 45.0);
        assert_eq!(em.edges.len(), 5);
        assert_eq!(em.edges.iter().filter(|e| e.lock).count(), 4);
        assert_eq!(em.edges.iter().filter(|e| !e.lock).count(), 1);
    }

    #[test]
    fn right_angle_edge_is_locked_split_edges_are_merged() {
        // Two quads sharing an edge position-wise (but separate vertex indices), 90° apart.
        let pos: Vec<f32> = vec![
            0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., // floor
            0., 0., 0., 1., 0., 0., 1., 0., 1., 0., 0., 1., // wall
        ];
        let nrm: Vec<f32> = (0..8).flat_map(|_| [0., 0., 1.]).collect();
        let lv: Vec<u32> = vec![0, 1, 2, 4, 5, 6];
        let uv: Vec<f32> = vec![0., 0., 1., 0., 1., 1., 0., 0., 1., 0., 1., 1.];
        let inp = quad_input(&pos, &nrm, &lv, &uv, &[0, 3], &[3, 3], &[0, 0], &[0.001; 8]);
        let tris = triangulate(&inp);
        let mut em = build_edge_map(&tris);
        classify_edges(&mut em, 45.0);
        // shared edge (0,0,0)-(1,0,0) has count 2 and is a sharp corner => lock
        let shared: Vec<_> = em.edges.iter().filter(|e| e.count == 2).collect();
        assert_eq!(shared.len(), 1);
        assert!(shared[0].lock);
    }

    #[test]
    fn edge_split_is_direction_independent() {
        let mut d = vec![0.0f32; 64 * 64];
        for y in 0..64 { for x in 0..64 { d[y * 64 + x] = if x < 32 { 0.0 } else { 1.0 }; } }
        let img = Gray::new(64, 64, d);
        let mk = |a: DVec3, b: DVec3, ua: DVec2, ub: DVec2| {
            let mut m = EdgeMap { edges: vec![EdgeInfo { a, b, uv_a: ua, uv_b: ub, count: 2, normals: vec![], eps: 0.001, force_lock: false, lock: false, ts: vec![] }], tri_edges: vec![] };
            sample_edges(&mut m, &img, 0.1, &Params::default());
            m.edges[0].ts.clone()
        };
        let ts = mk(DVec3::ZERO, DVec3::X, DVec2::new(0.1, 0.5), DVec2::new(0.9, 0.5));
        assert!(!ts.is_empty());
        assert!(ts.windows(2).all(|w| w[0] < w[1]) && ts.iter().all(|t| *t > 0.0 && *t < 1.0));
        // flat edge => no points
        assert!(mk(DVec3::ZERO, DVec3::X, DVec2::new(0.1, 0.5), DVec2::new(0.3, 0.5)).is_empty());
    }
}
