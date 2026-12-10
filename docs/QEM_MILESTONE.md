# QEM milestone verification

This branch adds an experimental explicit QEM route; the default is still
Greedy CDT. The main branch, camera selection, shader auto-detection and
native GN structure are not refactored in this milestone.

## Entry points

- Rust: set Params { use_qem: true, ..Params::default() } and call
  pipeline::process_mesh. Errors are prefixed QEM: and never fall back.
- Python: adaptcdt_core.process_mesh(..., params=adaptcdt_core.Params(use_qem=True)).
  Optional qem_grid=24 overrides the auto grid (0 = image dimension, 16..256).
- Blender: Sidebar > AdaptCDT > Engine > Remesh Engine > Periodic UV QEM
  (experimental), use a supported shader displacement chain or assign the optional manual override image, then press
  Generate Adaptive LODs. For scripting set
  bpy.context.scene.adaptcdt.remesh_engine = "QEM".
  The old Greedy CDT route remains explicitly selectable.
- A freshly built native wheel is required. Generate rejects a stale wheel
  or a result missing QEM diagnostics. A Base-only LOD logs that no engine
  executed and returns empty engine_stats, not a QEM success.

Each processed tier reports engine=qem, qem_regions, qem_tiles_built,
qem_grid, qem_tile_triangles, qem_stamps, qem_boundary_triangles,
qem_shared_edges, qem_inserted_boundary_samples, qem_epsilon_m, tris_in,
tris_out, verts_out and fallback_unrefined=false. The same values appear in
the returned report's engine_stats dictionary keyed by tier.

## Reproduce

From the repository root:

    cd core
    cargo test --locked --test qem_pipeline_tests
    cargo test --locked
    maturin build --release --locked
    cd ..

Install the freshly built wheel into Blender's Python or into an isolated
directory using pip --target. If using a target directory, set
ADAPTCDT_TEST_SITE to its path. Run both headless tests from the repo:

    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate_qem.py

The second script asserts real QEM diagnostics for the narrow groove,
two adjacent different material / UV charts, and a negative-UV wall with a
window hole. It also checks native displacement, locked borders, a timeline
LOD/fade, in-place geometry, repeated Generate, Restore, and explicit error
propagation. Both scripts return an error on failed checks when launched
with --python-exit-code 1.

## Scope / limitations

- The original common-map entry point remains available. The subsequent
  process_mesh_materials route supports independent material maps; see
  MATERIAL_DISPLACEMENT_MILESTONE.md.
- Step 0 now uses a conservative world-space SOURCE AABB per object and frame.
  Per-tier uniform epsilon is max-pooled across cameras and instances, in
  mesh-local units. See CAMERA_LOD_MILESTONE.md.
- QEM builds one tile per process_mesh call, using the largest physical UV
  axis scale. The input grid is capped; full-resolution fidelity for arbitrary
  narrow features on very large textures is not guaranteed by this milestone.
- UV/material discontinuities are conservatively locked in disp_mask because
  the current GN reads point-domain averaged loop UVs. Continuous same-material
  region splits are not additionally locked.
- Degenerate charts, ambiguous contours, missing incident regions, invalid
  welded float32 geometry and budget overflow are explicit QEM errors.
- Existing CAD T-junctions with partially overlapping source edges are not
  repaired by the canonical full-edge map.
- max_verts_per_face remains a legacy CDT setting; QEM uses the global
  max_total_verts and tile/clipped-triangle budgets. The current legacy
  min_edge_len_m is only a soft QEM preference.
- GN continues to sample the existing raw image; QEM uses the macro image
  for topology, as in the prior engine. Multi-image GN, exact macro/micro
  synchronization, simpler UI remain out of scope. See SHADER_DISPLACEMENT_MILESTONE.md for the subsequent automatic affine shader-discovery milestone.
