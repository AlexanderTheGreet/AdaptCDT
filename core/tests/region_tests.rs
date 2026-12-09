//! Regression tests for chart-level region merging, independent of the remesher.
use adaptcdt_core::topology::{
    build_edge_map, classify_edges, merge_coplanar_regions, PlanarRegion, Tri,
};
use glam::{DVec2, DVec3};

fn tri(p: [DVec3; 3], uv: [DVec2; 3], mat: u16) -> Tri {
    let cross = (p[1] - p[0]).cross(p[2] - p[0]);
    let face_n = cross.normalize_or_zero();
    let area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
    Tri {
        p, n: [face_n; 3], uv, eps: [0.001; 3], mat, face_n,
        degenerate: cross.length() < 1e-12 || area.abs() < 1e-9,
    }
}

fn quad(x: f64, y: f64, uv_offset: DVec2) -> [Tri; 2] {
    let p = [
        DVec3::new(x,y,0.0), DVec3::new(x+1.0,y,0.0),
        DVec3::new(x+1.0,y+1.0,0.0), DVec3::new(x,y+1.0,0.0),
    ];
    let uv = p.map(|v| DVec2::new(v.x,v.y) + uv_offset);
    [
        tri([p[0],p[1],p[2]], [uv[0],uv[1],uv[2]], 4),
        tri([p[0],p[2],p[3]], [uv[0],uv[2],uv[3]], 4),
    ]
}

fn regions(tris: &[Tri]) -> Vec<PlanarRegion> {
    let mut edges = build_edge_map(tris);
    classify_edges(&mut edges,45.0);
    merge_coplanar_regions(tris,&edges)
}

#[test]
fn cad_diagonal_removed_from_region_boundary() {
    // Separate triangle records share canonical positions, not vertex indices.
    let tris = quad(0.0,0.0,DVec2::ZERO);
    let edges = build_edge_map(&tris);
    let shared = edges.edges.iter().position(|e| e.count == 2).unwrap();
    let r = regions(&tris);
    assert_eq!(r.len(),1);
    assert_eq!(r[0].triangles,vec![0,1]);
    assert_eq!(r[0].mat,4);
    assert_eq!(r[0].boundary.len(),4);
    assert!(r[0].boundary.iter().all(|s| s.edge != shared));
    let p = r[0].projection.unwrap();
    assert!((p.map(DVec2::new(0.25,0.75))-DVec3::new(0.25,0.75,0.0)).length() < 1e-10);
}

#[test]
fn material_uv_seam_and_affine_stretch_keep_the_diagonal() {
    let original = quad(0.0,0.0,DVec2::ZERO);
    let mut cases = vec![original.clone(), original.clone(), original];
    cases[0][1].mat = 5;
    // Even an integer tile shift is an explicit UV seam.
    for u in &mut cases[1][1].uv { *u += DVec2::X; }
    // Shared UV endpoints agree, but a different third corner changes the Jacobian.
    cases[2][1].uv[2] += DVec2::X * 0.25;
    for tris in cases {
        let r = regions(&tris);
        assert_eq!(r.len(),2);
        assert!(r.iter().all(|p| p.triangles.len() == 1 && p.boundary.len() == 3));
    }
}

#[test]
fn folds_and_nonmanifold_edges_remain_boundaries() {
    let mut tris = quad(0.0,0.0,DVec2::ZERO);
    let mut p = tris[1].p;
    p[2].z = 0.005; // under one degree, but not a common plane
    tris[1] = tri(p,tris[1].uv,4);
    assert_eq!(regions(&tris).len(),2);
    let q = quad(0.0,0.0,DVec2::ZERO);
    let tris = vec![q[0].clone(),q[1].clone(),q[1].clone()];
    assert_eq!(regions(&tris).len(),3);
}

#[test]
fn disconnected_overlapping_uvs_are_separate_regions() {
    let mut tris = quad(0.0,0.0,DVec2::ZERO).to_vec();
    tris.extend(quad(3.0,0.0,DVec2::new(-3.0,0.0)));
    let r = regions(&tris);
    assert_eq!(r.len(),2);
    assert_eq!(r[0].triangles,vec![0,1]);
    assert_eq!(r[1].triangles,vec![2,3]);
}

#[test]
fn window_hole_keeps_all_directed_boundary_sides() {
    let mut tris = Vec::new();
    for y in 0..3 {
        for x in 0..3 {
            if x == 1 && y == 1 { continue; }
            tris.extend(quad(x as f64,y as f64,DVec2::new(-500.0,499.0)));
        }
    }
    let r = regions(&tris);
    assert_eq!(r.len(),1);
    assert_eq!(r[0].triangles.len(),16);
    assert_eq!(r[0].boundary.len(),16); // twelve exterior + four hole sides
    let mut hole_sides = 0;
    let mut signed_area = 0.0;
    let offset = DVec2::new(-500.0,499.0);
    for s in &r[0].boundary {
        let t = &tris[s.triangle];
        let a = t.uv[s.side]-offset;
        let b = t.uv[(s.side+1)%3]-offset;
        let on_hole = |p: DVec2| (1.0..=2.0).contains(&p.x) && (1.0..=2.0).contains(&p.y);
        if on_hole(a) && on_hole(b) { hole_sides += 1; }
        signed_area += a.perp_dot(b)*0.5;
    }
    assert_eq!(hole_sides,4);
    assert!((signed_area-8.0).abs() < 1e-10); // outer CCW, inner CW
    assert!((r[0].projection.unwrap().map(offset+DVec2::new(2.5,0.5))
        -DVec3::new(2.5,0.5,0.0)).length() < 1e-10);
}

#[test]
fn mirrored_uv_chart_joins_without_changing_original_normal() {
    let mut tris = quad(0.0,0.0,DVec2::ZERO);
    for t in &mut tris { for uv in &mut t.uv { uv.x = -uv.x; } }
    let r = regions(&tris);
    assert_eq!(r.len(),1);
    assert_eq!(r[0].normal,DVec3::Z);
    assert!((r[0].projection.unwrap().map(DVec2::new(-0.2,0.7))
        -DVec3::new(0.2,0.7,0.0)).length() < 1e-10);
}

#[test]
fn degenerate_uv_is_a_singleton_without_projection() {
    let mut tris = quad(0.0,0.0,DVec2::ZERO);
    tris[1] = tri(tris[1].p,[DVec2::ZERO;3],4);
    let r = regions(&tris);
    assert_eq!(r.len(),2);
    assert!(r[0].projection.is_some());
    assert!(r[1].projection.is_none());
}
