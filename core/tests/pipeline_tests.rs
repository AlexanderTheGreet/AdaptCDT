//! End-to-end tests of the Phase 2 pipeline and its fail-safe rules (ENGINE_SPEC §4).

use adaptcdt_core::params::Params;
use adaptcdt_core::pipeline::{process_mesh, MeshOutput};
use adaptcdt_core::topology::MeshInput;
use std::collections::HashMap;

#[derive(Default, Clone)]
struct Mesh {
    pos: Vec<f32>,
    nrm: Vec<f32>,
    lv: Vec<u32>,
    uv: Vec<f32>,
    ps: Vec<u32>,
    pt: Vec<u32>,
    pm: Vec<u16>,
    eps: Vec<f32>,
}

impl Mesh {
    /// Add a polygon with its own (split) vertices. Each corner: (position, uv).
    fn poly(&mut self, corners: &[([f32; 3], [f32; 2])], mat: u16, eps: f32) {
        let n = (self.pos.len() / 3) as u32;
        self.ps.push(self.lv.len() as u32);
        self.pt.push(corners.len() as u32);
        self.pm.push(mat);
        for (i, (p, uv)) in corners.iter().enumerate() {
            self.pos.extend_from_slice(p);
            self.nrm.extend_from_slice(&[0.0, 0.0, 1.0]);
            self.eps.push(eps);
            self.lv.push(n + i as u32);
            self.uv.extend_from_slice(uv);
        }
    }
    fn input<'a>(&'a self, map: &'a [f32], w: usize, h: usize, height: f32) -> MeshInput<'a> {
        MeshInput {
            positions: &self.pos,
            normals: &self.nrm,
            loop_verts: &self.lv,
            loop_uvs: &self.uv,
            poly_starts: &self.ps,
            poly_totals: &self.pt,
            poly_mat_ids: &self.pm,
            vert_epsilon: &self.eps,
            disp_map: map,
            disp_w: w,
            disp_h: h,
            disp_height_m: height,
            midlevel: 0.5,
        }
    }
}

/// Quad in the XY plane covering [x0,x1]x[y0,y1] with UV = (x, y) (tiling space), z = 0.
fn xy_quad(m: &mut Mesh, x0: f32, x1: f32, y0: f32, y1: f32, mat: u16, eps: f32) {
    m.poly(
        &[
            ([x0, y0, 0.0], [x0, y0]),
            ([x1, y0, 0.0], [x1, y0]),
            ([x1, y1, 0.0], [x1, y1]),
            ([x0, y1, 0.0], [x0, y1]),
        ],
        mat,
        eps,
    );
}

/// 64x64 map with a narrow vertical groove at u≈0.5 (a "mortar joint").
fn groove_map() -> Vec<f32> {
    let n = 64;
    (0..n * n).map(|i| if ((i % n) as f32 / n as f32 - 0.5).abs() < 0.04 { 0.0 } else { 1.0 }).collect()
}

fn tri_normal(o: &MeshOutput, t: usize) -> [f64; 3] {
    let p = |k: usize| {
        let v = o.loop_verts[t * 3 + k] as usize;
        [o.positions[v * 3] as f64, o.positions[v * 3 + 1] as f64, o.positions[v * 3 + 2] as f64]
    };
    let (a, b, c) = (p(0), p(1), p(2));
    let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
}

fn total_area(o: &MeshOutput) -> f64 {
    (0..o.poly_mat_ids.len()).map(|t| {
        let n = tri_normal(o, t);
        0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
    }).sum()
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn assert_output_sane(o: &MeshOutput) {
    let m = o.positions.len() / 3;
    assert_eq!(o.disp_mask.len(), m);
    assert_eq!(o.loop_verts.len(), o.poly_mat_ids.len() * 3);
    assert_eq!(o.loop_uvs.len(), o.loop_verts.len() * 2);
    assert!(o.loop_verts.iter().all(|v| (*v as usize) < m));
    assert!(o.positions.iter().all(|v| v.is_finite()));
    assert!(o.loop_uvs.iter().all(|v| v.is_finite()));
    assert!(o.disp_mask.iter().all(|v| (0.0..=1.0).contains(v)));
}

#[test]
fn flat_map_leaves_quad_as_two_triangles() {
    let mut m = Mesh::default();
    xy_quad(&mut m, 0.0, 1.0, 0.0, 1.0, 3, 0.002);
    let map = vec![0.5f32; 16 * 16];
    let o = process_mesh(&m.input(&map, 16, 16, 0.05), &Params::default()).unwrap();
    assert_output_sane(&o);
    assert_eq!(o.stats.tris_in, 2);
    assert_eq!(o.stats.tris_out, 2);
    assert_eq!(o.stats.verts_out, 4);
    assert!(o.poly_mat_ids.iter().all(|m| *m == 3));
}

#[test]
fn groove_is_refined_planar_and_masked() {
    let mut m = Mesh::default();
    xy_quad(&mut m, 0.0, 1.0, 0.0, 1.0, 5, 0.002);
    let map = groove_map();
    let p = Params { mask_falloff_m: 0.1, ..Params::default() };
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &p).unwrap();
    assert_output_sane(&o);
    assert!(o.stats.tris_out > 20, "groove must attract triangles: {}", o.stats.tris_out);
    // planar, area preserved, consistent winding, material preserved
    assert!(o.positions.chunks(3).all(|v| v[2] == 0.0));
    assert!((total_area(&o) - 1.0).abs() < 1e-4);
    assert!((0..o.stats.tris_out).all(|t| tri_normal(&o, t)[2] > 0.0));
    assert!(o.poly_mat_ids.iter().all(|m| *m == 5));
    // UVs stay consistent with the planar parametrisation (uv == xy)
    for (c, v) in o.loop_verts.iter().enumerate() {
        let v = *v as usize;
        assert!((o.loop_uvs[c * 2] - o.positions[v * 3]).abs() < 1e-4);
        assert!((o.loop_uvs[c * 2 + 1] - o.positions[v * 3 + 1]).abs() < 1e-4);
    }
    // disp_mask == smoothstep(distance to the open boundary)
    for v in 0..o.stats.verts_out {
        let (x, y) = (o.positions[v * 3] as f64, o.positions[v * 3 + 1] as f64);
        let d = x.min(1.0 - x).min(y).min(1.0 - y);
        let want = smoothstep(0.0, 0.1, d);
        assert!((o.disp_mask[v] as f64 - want).abs() < 2e-3, "mask {} vs {} at ({x},{y})", o.disp_mask[v], want);
    }
    // much sparser than uniform subdivision at the same minimum edge length
    assert!(o.stats.tris_out < 20_000);
}

#[test]
fn adjacent_split_faces_are_watertight() {
    // Two quads sharing x = 1, with *separate* vertex indices (split mesh). The groove crosses both.
    let mut m = Mesh::default();
    xy_quad(&mut m, 0.0, 1.0, 0.0, 1.0, 0, 0.002);
    xy_quad(&mut m, 1.0, 2.0, 0.0, 1.0, 0, 0.002);
    // map spans two UV tiles' worth of groove via wrapping: grooves at u = 0.5, 1.5
    let map = groove_map();
    let p = Params { weld_include_uv: false, ..Params::default() };
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &p).unwrap();
    assert_output_sane(&o);
    assert!(o.stats.edge_points > 0);
    // every undirected edge is used by <= 2 triangles; a T-junction would leave a
    // count-1 edge on the shared seam x = 1 (shared edge points would have been merged otherwise)
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in 0..o.stats.tris_out {
        for k in 0..3 {
            let (a, b) = (o.loop_verts[t * 3 + k], o.loop_verts[t * 3 + (k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    assert!(edges.values().all(|c| *c <= 2));
    for ((a, b), c) in &edges {
        if *c == 1 {
            let on_outer = |v: u32| {
                let (x, y) = (o.positions[v as usize * 3], o.positions[v as usize * 3 + 1]);
                (x == 0.0 || x == 2.0 || y == 0.0 || y == 1.0, x)
            };
            let (oa, xa) = on_outer(*a);
            let (ob, xb) = on_outer(*b);
            // boundary edge must lie on the *outer* boundary, never along the seam x = 1
            assert!(oa && ob, "open edge in the interior: {a}-{b}");
            assert!(!(xa == 1.0 && xb == 1.0));
        }
    }
    assert!((total_area(&o) - 2.0).abs() < 1e-4);
}

#[test]
fn zero_area_uv_is_passed_through_with_zero_mask() {
    let mut m = Mesh::default();
    m.poly(&[([0., 0., 0.], [0.5, 0.5]), ([1., 0., 0.], [0.5, 0.5]), ([1., 1., 0.], [0.5, 0.5])], 1, 0.002);
    let map = groove_map();
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &Params::default()).unwrap();
    assert_output_sane(&o);
    assert_eq!(o.stats.degenerate_tris, 1);
    assert_eq!(o.stats.tris_out, 1);
    assert_eq!(o.stats.verts_out, 3);
    assert!(o.disp_mask.iter().all(|v| *v == 0.0));
}

#[test]
fn inverted_uv_winding_keeps_normals_outward() {
    let mut m = Mesh::default();
    // u mirrored => negative UV area
    m.poly(
        &[
            ([0., 0., 0.], [1.0, 0.0]),
            ([1., 0., 0.], [0.0, 0.0]),
            ([1., 1., 0.], [0.0, 1.0]),
            ([0., 1., 0.], [1.0, 1.0]),
        ],
        0,
        0.002,
    );
    let map = groove_map();
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &Params::default()).unwrap();
    assert_output_sane(&o);
    assert!(o.stats.tris_out > 2);
    assert!((0..o.stats.tris_out).all(|t| tri_normal(&o, t)[2] > 0.0), "flipped triangles");
    assert!((total_area(&o) - 1.0).abs() < 1e-4);
}

#[test]
fn non_manifold_edge_is_locked_and_survives() {
    // Three triangles ("book" with 3 pages) share the edge (0,0,0)-(1,0,0).
    let mut m = Mesh::default();
    for k in 0..3 {
        let a = k as f32 * 2.0943951; // 120°
        m.poly(&[([0., 0., 0.], [0., 0.]), ([1., 0., 0.], [1., 0.]), ([0.5, a.cos(), a.sin()], [0.5, 1.0])], 0, 0.002);
    }
    let map = groove_map();
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &Params::default()).unwrap();
    assert_output_sane(&o);
    // shared edge + 6 other edges, all locked (1 face or >2 faces)
    assert_eq!(o.stats.edges_total, 7);
    assert_eq!(o.stats.edges_locked, 7);
    assert!(o.disp_mask.iter().all(|v| *v < 1.0 || *v == 1.0));
}

#[test]
fn sharp_90_degree_corner_has_zero_mask_on_the_edge() {
    let mut m = Mesh::default();
    // floor (z=0) and wall (y=0 plane) meet at the edge y=0,z=0 along x in [0,1]
    m.poly(
        &[([0., 0., 0.], [0., 0.]), ([1., 0., 0.], [1., 0.]), ([1., 1., 0.], [1., 1.]), ([0., 1., 0.], [0., 1.])],
        0,
        0.002,
    );
    m.poly(
        &[([0., 0., 0.], [0., 0.]), ([0., 0., 1.], [0., 1.]), ([1., 0., 1.], [1., 1.]), ([1., 0., 0.], [1., 0.])],
        0,
        0.002,
    );
    // fix the normals of the wall for the winding check
    for v in 4..8 {
        m.nrm[v * 3..v * 3 + 3].copy_from_slice(&[0.0, -1.0, 0.0]);
    }
    let map = groove_map();
    let p = Params { mask_falloff_m: 0.05, ..Params::default() };
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &p).unwrap();
    assert_output_sane(&o);
    let mut saw_corner = false;
    let mut saw_full = false;
    for v in 0..o.stats.verts_out {
        let (x, y, z) = (o.positions[v * 3], o.positions[v * 3 + 1], o.positions[v * 3 + 2]);
        if y == 0.0 && z == 0.0 {
            saw_corner = true;
            assert!(o.disp_mask[v] < 1e-3, "corner vertex displaced: {}", o.disp_mask[v]);
        }
        // deep in the floor interior (away from every boundary)
        if z == 0.0 && y > 0.1 && y < 0.9 && x > 0.1 && x < 0.9 {
            saw_full = true;
            assert_eq!(o.disp_mask[v], 1.0);
        }
    }
    assert!(saw_corner && saw_full);
}

#[test]
fn hard_budgets_are_respected() {
    let mut m = Mesh::default();
    xy_quad(&mut m, 0.0, 1.0, 0.0, 1.0, 0, 0.0005);
    let map = groove_map();
    // per-face cap
    let p = Params { max_verts_per_face: 8, min_edge_len_m: 0.0005, ..Params::default() };
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &p).unwrap();
    assert_output_sane(&o);
    assert!(o.stats.tris_out <= 2 * 16, "tris {}", o.stats.tris_out);
    // global cap smaller than what refinement needs => safe fallback to the un-refined mesh
    let p = Params { max_total_verts: 5, ..Params::default() };
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &p).unwrap();
    assert_output_sane(&o);
    assert_eq!(o.stats.verts_out, 4);
    assert_eq!(o.stats.tris_out, 2);
}

#[test]
fn ngon_with_mat_ids_and_far_away_triangles_are_untouched() {
    let mut m = Mesh::default();
    // pentagon, big epsilon (far from camera) => early exit, only triangulated
    let pts: Vec<([f32; 3], [f32; 2])> = (0..5)
        .map(|i| {
            let a = i as f32 * std::f32::consts::TAU / 5.0;
            ([a.cos(), a.sin(), 0.0], [0.5 + 0.4 * a.cos(), 0.5 + 0.4 * a.sin()])
        })
        .collect();
    m.poly(&pts, 9, 1.0); // eps (1 m) > disp height
    let map = groove_map();
    let o = process_mesh(&m.input(&map, 64, 64, 0.05), &Params::default()).unwrap();
    assert_output_sane(&o);
    assert_eq!(o.stats.tris_out, 3);
    assert_eq!(o.stats.edge_points, 0);
    assert!(o.poly_mat_ids.iter().all(|m| *m == 9));
}

#[test]
fn deterministic_and_validates_inputs() {
    let mut m = Mesh::default();
    xy_quad(&mut m, 0.0, 1.0, 0.0, 1.0, 0, 0.002);
    xy_quad(&mut m, 1.0, 2.0, 0.0, 1.0, 0, 0.002);
    let map = groove_map();
    let a = process_mesh(&m.input(&map, 64, 64, 0.05), &Params::default()).unwrap();
    let b = process_mesh(&m.input(&map, 64, 64, 0.05), &Params::default()).unwrap();
    assert_eq!(a.positions, b.positions);
    assert_eq!(a.loop_verts, b.loop_verts);
    assert_eq!(a.disp_mask, b.disp_mask);

    let mut bad = m.clone();
    bad.lv[0] = 999;
    assert!(process_mesh(&bad.input(&map, 64, 64, 0.05), &Params::default()).is_err());
    let mut bad = m.clone();
    bad.pt[0] = 99;
    assert!(process_mesh(&bad.input(&map, 64, 64, 0.05), &Params::default()).is_err());
}

#[test]
fn residual_normal_map_is_returned_on_request() {
    let mut m = Mesh::default();
    xy_quad(&mut m, 0.0, 1.0, 0.0, 1.0, 0, 0.002);
    let map: Vec<f32> = (0..32 * 32).map(|i| ((i * 31) % 7) as f32 / 7.0).collect();
    let p = Params { compute_residual_normal: true, ..Params::default() };
    let o = process_mesh(&m.input(&map, 32, 32, 0.05), &p).unwrap();
    assert_eq!(o.residual_normal_map.unwrap().len(), 32 * 32 * 3);
}
