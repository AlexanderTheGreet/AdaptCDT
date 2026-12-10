//! Step 6 (spatial-hash welding) and the end-to-end pipeline driver.

use crate::cdt::{process_tri, BoundaryPoint, CdtCtx, OutVert};
use crate::image_analysis::{analyze, residual_normal_map, Gray};
use crate::mask::LockGrid;
use crate::params::Params;
use crate::topology::{build_edge_map, classify_edges, sample_edges, triangulate, MeshInput, EDGE_QUANTUM_M};
use glam::DVec3;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub engine: &'static str,
    pub qem_regions: usize,
    pub qem_tiles_built: usize,
    pub qem_grid: usize,
    pub qem_tile_triangles: usize,
    pub qem_stamps: usize,
    pub qem_boundary_triangles: usize,
    pub qem_shared_edges: usize,
    pub qem_inserted_boundary_samples: usize,
    pub qem_epsilon_m: f64,
    pub qem_target_detail_local: f64,
    pub tris_in: usize,
    pub tris_out: usize,
    pub verts_out: usize,
    pub degenerate_tris: usize,
    pub edges_total: usize,
    pub edges_locked: usize,
    pub edge_points: usize,
    /// The hard vertex budget was exceeded, so the engine returned the un-refined mesh.
    pub fallback_unrefined: bool,
}

pub struct MeshOutput {
    pub positions: Vec<f32>,    // M*3 (flat, un-displaced)
    pub loop_verts: Vec<u32>,   // K = 3*tris
    pub loop_uvs: Vec<f32>,     // K*2
    pub poly_mat_ids: Vec<u16>, // tris
    pub disp_mask: Vec<f32>,    // M
    pub residual_normal_map: Option<Vec<u8>>, // H*W*3
    pub stats: Stats,
}

const UV_QUANTUM: f64 = 1e-5;

/// Step 6: quantised-position(+UV) welding of the per-face outputs, in deterministic face order.
pub fn weld(
    faces: &[Vec<[OutVert; 3]>],
    mats: &[u16],
    include_uv: bool,
) -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<u16>, Vec<f32>) {
    let mut map: HashMap<(i64, i64, i64, i32, i32), u32> = HashMap::new();
    let mut positions = Vec::new();
    let mut mask = Vec::new();
    let mut loop_verts = Vec::new();
    let mut loop_uvs = Vec::new();
    let mut out_mats = Vec::new();
    for (face, mat) in faces.iter().zip(mats) {
        for t in face {
            for v in t {
                let q = |x: f64| (x / EDGE_QUANTUM_M).round() as i64;
                let (qu, qv) = if include_uv {
                    ((v.uv.x / UV_QUANTUM).round() as i32, (v.uv.y / UV_QUANTUM).round() as i32)
                } else {
                    (0, 0)
                };
                let key = (q(v.pos.x), q(v.pos.y), q(v.pos.z), qu, qv);
                let next = positions.len() as u32 / 3;
                let id = *map.entry(key).or_insert_with(|| {
                    positions.extend_from_slice(&[v.pos.x as f32, v.pos.y as f32, v.pos.z as f32]);
                    mask.push(v.mask);
                    next
                });
                loop_verts.push(id);
                loop_uvs.extend_from_slice(&[v.uv.x as f32, v.uv.y as f32]);
            }
            out_mats.push(*mat);
        }
    }
    (positions, loop_verts, loop_uvs, out_mats, mask)
}

pub fn process_mesh(inp: &MeshInput, params: &Params) -> Result<MeshOutput, String> {
    inp.validate()?;
    if params.use_qem {
        return crate::qem_pipeline::process_qem(inp, params)
            .map_err(|e| format!("QEM: {e}"));
    }
    let height = inp.disp_height_m as f64;
    let raw = Gray::new(inp.disp_w, inp.disp_h, inp.disp_map.to_vec());
    let have_map = inp.disp_w > 0 && inp.disp_h > 0 && height > 0.0;

    // Step 1
    let analysis = have_map.then(|| analyze(&raw, params.blur_sigma_px));
    let empty = Gray::new(0, 0, vec![]);
    let residual = if params.compute_residual_normal {
        analysis.as_ref().map(|a| residual_normal_map(&a.micro_disp, params.normal_strength))
    } else {
        None
    };

    // Step 2
    let tris = triangulate(inp);

    let mut out = run(inp, params, &tris, analysis.as_ref(), &empty, have_map)?;
    if out.stats.verts_out > params.max_total_verts as usize && have_map {
        // hard budget: fall back to the un-refined (pass-through) mesh
        out = run(inp, params, &tris, analysis.as_ref(), &empty, false)?;
        out.stats.fallback_unrefined = true;
    }
    out.residual_normal_map = residual;
    Ok(out)
}

fn run(
    inp: &MeshInput,
    params: &Params,
    tris: &[crate::topology::Tri],
    analysis: Option<&crate::image_analysis::ImageAnalysis>,
    empty: &Gray,
    refine: bool,
) -> Result<MeshOutput, String> {
    let height = inp.disp_height_m as f64;
    let macro_img = analysis.map(|a| &a.macro_disp).unwrap_or(empty);

    // Steps 2.2 + 3
    let mut em = build_edge_map(tris);
    classify_edges(&mut em, params.corner_angle_deg);
    if refine {
        sample_edges(&mut em, macro_img, height, params);
    }
    let lock_segs: Vec<(DVec3, DVec3)> = em.edges.iter().filter(|e| e.lock).map(|e| (e.a, e.b)).collect();
    let grid = LockGrid::new(lock_segs, params.mask_falloff_m as f64);

    let edge_points: usize = em.edges.iter().map(|e| e.ts.len()).sum();
    let n_verts = inp.positions.len() / 3;
    let interior_budget = (params.max_total_verts as usize)
        .saturating_sub(n_verts + edge_points)
        / tris.len().max(1);

    let dummy_sat = crate::image_analysis::Sat::build(&Gray::new(0, 0, vec![]));
    let ctx = CdtCtx {
        img: macro_img,
        sat_importance: analysis.map(|a| &a.sat_importance).unwrap_or(&dummy_sat),
        height_m: height,
        params,
        grid: &grid,
    };

    // Step 4 + 5, parallel per triangle (rayon preserves order => deterministic)
    let faces: Vec<Vec<[OutVert; 3]>> = tris
        .par_iter()
        .enumerate()
        .map(|(i, tri)| {
            let mut boundary: [Vec<BoundaryPoint>; 3] = [vec![], vec![], vec![]];
            for k in 0..3 {
                let (ei, fwd) = em.tri_edges[i][k];
                let e = &em.edges[ei];
                if fwd {
                    for &t in &e.ts {
                        let t = t as f64;
                        boundary[k].push(BoundaryPoint { pos: e.a + (e.b - e.a) * t, s: t });
                    }
                } else {
                    for &t in e.ts.iter().rev() {
                        let t = t as f64;
                        boundary[k].push(BoundaryPoint { pos: e.a + (e.b - e.a) * t, s: 1.0 - t });
                    }
                }
            }
            process_tri(tri, &boundary, refine, interior_budget, &ctx)
        })
        .collect();

    // Step 6
    let mats: Vec<u16> = tris.iter().map(|t| t.mat).collect();
    let (positions, loop_verts, loop_uvs, poly_mat_ids, disp_mask) = weld(&faces, &mats, params.weld_include_uv);

    let stats = Stats {
        tris_in: tris.len(),
        tris_out: poly_mat_ids.len(),
        verts_out: positions.len() / 3,
        degenerate_tris: tris.iter().filter(|t| t.degenerate).count(),
        edges_total: em.edges.len(),
        edges_locked: em.edges.iter().filter(|e| e.lock).count(),
        edge_points,
        fallback_unrefined: false,
        engine: "greedy_cdt",
        ..Stats::default()
    };
    Ok(MeshOutput { positions, loop_verts, loop_uvs, poly_mat_ids, disp_mask, residual_normal_map: None, stats })
}
