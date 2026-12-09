use pyo3::prelude::*;

/// ENGINE_SPEC.md §2 `params` (+ a few engine tunables with sane defaults).
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Clone, Debug)]
pub struct Params {
    pub min_edge_len_m: f32,
    pub corner_angle_deg: f32,
    pub mask_falloff_m: f32,
    pub max_verts_per_face: u32,
    pub max_total_verts: u32,
    /// Gaussian sigma (px) of the macro/micro frequency split (spec: 1.5–2.0).
    pub blur_sigma_px: f32,
    /// Produce the optional residual normal map (uint8[H, W, 3]).
    pub compute_residual_normal: bool,
    /// Slope scale of the residual normal map.
    pub normal_strength: f32,
    /// Weld key. false (default): quantised position only, which keeps UV seams watertight
    /// because UVs live on loops. true: position + UV (literal spec §3.6).
    pub weld_include_uv: bool,
    /// Explicit opt-in; the legacy CDT entry point remains the default.
    pub use_qem: bool,
    /// 0 = automatic grid; positive values override the grid for reproducible tests.
    pub qem_grid: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            min_edge_len_m: 0.002,
            corner_angle_deg: 45.0,
            mask_falloff_m: 0.02,
            max_verts_per_face: 4096,
            max_total_verts: 8_000_000,
            blur_sigma_px: 1.75,
            compute_residual_normal: false,
            normal_strength: 2.0,
            weld_include_uv: false,
            use_qem: false,
            qem_grid: 0,
        }
    }
}

#[pymethods]
impl Params {
    #[new]
    #[pyo3(signature = (
        min_edge_len_m=0.002, corner_angle_deg=45.0, mask_falloff_m=0.02,
        max_verts_per_face=4096, max_total_verts=8_000_000,
        blur_sigma_px=1.75, compute_residual_normal=false, normal_strength=2.0,
        weld_include_uv=false, use_qem=false, qem_grid=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        min_edge_len_m: f32,
        corner_angle_deg: f32,
        mask_falloff_m: f32,
        max_verts_per_face: u32,
        max_total_verts: u32,
        blur_sigma_px: f32,
        compute_residual_normal: bool,
        normal_strength: f32,
        weld_include_uv: bool,
        use_qem: bool,
        qem_grid: u32,
    ) -> Self {
        Self {
            min_edge_len_m,
            corner_angle_deg,
            mask_falloff_m,
            max_verts_per_face,
            max_total_verts,
            blur_sigma_px,
            compute_residual_normal,
            normal_strength,
            weld_include_uv,
            use_qem,
            qem_grid,
        }
    }
}
