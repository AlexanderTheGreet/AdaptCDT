//! adaptcdt-core: UV-space adaptive CDT remesher (planar output + `disp_mask`).
//!
//! Python entry point: `process_mesh(...)`. See docs/ENGINE_SPEC.md.

pub mod cdt;
pub mod contours;
pub mod image_analysis;
pub mod mask;
pub mod params;
pub mod pipeline;
pub mod qem_tile;
pub mod qem_pipeline;
pub mod seam_sync;
pub mod tile_clip;
pub mod topology;

use numpy::{PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use params::Params;
use topology::MeshInput;

fn contiguous<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'_, T>, name: &str) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))
}
fn contiguous2<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>, name: &str) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))
}

/// ENGINE_SPEC §2 → §2. Returns a dict with `out_positions` (M,3 f32), `out_loop_verts` (K u32),
/// `out_loop_uvs` (K,2 f32), `out_poly_mat_ids` (tris u16), `out_disp_mask` (M f32),
/// `residual_normal_map` (H,W,3 u8 or None) and `stats` (dict).
///
/// `disp_map` row 0 corresponds to v = 0. `midlevel` is accepted for contract completeness;
/// the planar remesher only needs height *differences*, so it cancels out.
#[pyfunction]
#[pyo3(signature = (positions, normals, loop_verts, loop_uvs, poly_starts, poly_totals, poly_mat_ids,
                    vert_epsilon, disp_map, disp_height_m, midlevel=0.5, params=None))]
#[allow(clippy::too_many_arguments)]
fn process_mesh<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f32>,
    normals: PyReadonlyArray2<'py, f32>,
    loop_verts: PyReadonlyArray1<'py, u32>,
    loop_uvs: PyReadonlyArray2<'py, f32>,
    poly_starts: PyReadonlyArray1<'py, u32>,
    poly_totals: PyReadonlyArray1<'py, u32>,
    poly_mat_ids: PyReadonlyArray1<'py, u16>,
    vert_epsilon: PyReadonlyArray1<'py, f32>,
    disp_map: PyReadonlyArray2<'py, f32>,
    disp_height_m: f32,
    midlevel: f32,
    params: Option<Params>,
) -> PyResult<Bound<'py, PyDict>> {
    if positions.shape()[1] != 3 || normals.shape()[1] != 3 {
        return Err(PyValueError::new_err("positions/normals must be float32[N, 3]"));
    }
    if loop_uvs.shape()[1] != 2 {
        return Err(PyValueError::new_err("loop_uvs must be float32[L, 2]"));
    }
    let params = params.unwrap_or_default();
    let (dh, dw) = (disp_map.shape()[0], disp_map.shape()[1]);
    let input = MeshInput {
        positions: contiguous2(&positions, "positions")?,
        normals: contiguous2(&normals, "normals")?,
        loop_verts: contiguous(&loop_verts, "loop_verts")?,
        loop_uvs: contiguous2(&loop_uvs, "loop_uvs")?,
        poly_starts: contiguous(&poly_starts, "poly_starts")?,
        poly_totals: contiguous(&poly_totals, "poly_totals")?,
        poly_mat_ids: contiguous(&poly_mat_ids, "poly_mat_ids")?,
        vert_epsilon: contiguous(&vert_epsilon, "vert_epsilon")?,
        disp_map: contiguous2(&disp_map, "disp_map")?,
        disp_w: dw,
        disp_h: dh,
        disp_height_m,
        midlevel,
    };
    // Release the GIL while the engine runs (inputs are read-only borrows).
    let out = py
        .detach(|| pipeline::process_mesh(&input, &params))
        .map_err(PyValueError::new_err)?;

    let m = out.positions.len() / 3;
    let k = out.loop_verts.len();
    let d = PyDict::new(py);
    d.set_item(
        "out_positions",
        out.positions.to_pyarray(py).reshape([m, 3])?,
    )?;
    d.set_item("out_loop_verts", out.loop_verts.to_pyarray(py))?;
    d.set_item("out_loop_uvs", out.loop_uvs.to_pyarray(py).reshape([k, 2])?)?;
    d.set_item("out_poly_mat_ids", out.poly_mat_ids.to_pyarray(py))?;
    d.set_item("out_disp_mask", out.disp_mask.to_pyarray(py))?;
    match out.residual_normal_map {
        Some(v) => d.set_item("residual_normal_map", v.to_pyarray(py).reshape([dh, dw, 3])?)?,
        None => d.set_item("residual_normal_map", py.None())?,
    }
    let s = PyDict::new(py);
    s.set_item("tris_in", out.stats.tris_in)?;
    s.set_item("tris_out", out.stats.tris_out)?;
    s.set_item("verts_out", out.stats.verts_out)?;
    s.set_item("degenerate_tris", out.stats.degenerate_tris)?;
    s.set_item("edges_total", out.stats.edges_total)?;
    s.set_item("edges_locked", out.stats.edges_locked)?;
    s.set_item("edge_points", out.stats.edge_points)?;
    s.set_item("fallback_unrefined", out.stats.fallback_unrefined)?;
    s.set_item("engine", out.stats.engine)?;
    s.set_item("qem_regions", out.stats.qem_regions)?;
    s.set_item("qem_tiles_built", out.stats.qem_tiles_built)?;
    s.set_item("qem_grid", out.stats.qem_grid)?;
    s.set_item("qem_tile_triangles", out.stats.qem_tile_triangles)?;
    s.set_item("qem_stamps", out.stats.qem_stamps)?;
    s.set_item("qem_boundary_triangles", out.stats.qem_boundary_triangles)?;
    s.set_item("qem_shared_edges", out.stats.qem_shared_edges)?;
    s.set_item("qem_inserted_boundary_samples", out.stats.qem_inserted_boundary_samples)?;
    s.set_item("qem_epsilon_m", out.stats.qem_epsilon_m)?;
    d.set_item("stats", s)?;
    Ok(d)
}

#[pymodule]
fn adaptcdt_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(process_mesh, m)?)?;
    m.add_class::<Params>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
