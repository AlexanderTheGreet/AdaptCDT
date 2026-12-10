# Heterogeneous material displacement milestone

The QEM route now accepts independently discovered supported displacement
specifications for the used material slots of one mesh. Manual override
and homogeneous shaders retain the existing common-map route. Greedy CDT
continues to reject heterogeneous automatic specifications explicitly.

## Geometry and shader contract

- Generate selects the original displacement UV layer separately for each
  polygon's material slot and passes these loop UVs plus all original
  named UV layers to the new native entry point.
- Rust process_mesh_materials accepts material_maps as (slot, transformed
  contiguous float32[H,W] heightmap, positive local displacement scale)
  tuples, and uv_layers in source loop order. One tile per used slot/LOD
  is generated using that map and its own resolution. All regions share
  one canonical geometric edge map and one synchronization/welding pass.
- Named UV layers are reconstructed by exact affine chart maps (within
  source float32 tolerances), checking all original triangle corners in
  each merged region before decimation. Incompatible auxiliary UV seams
  or non-affine chart mappings explicitly skip the object; no fabricated
  replacement UVs are used. The existing homogeneous route is unchanged.
- Material IDs, original named loop UVs, active and render UV selections
  are retained. The multi-material GN group reads a compact integer
  point-domain route attribute, never an averaged material index.
  Each native branch samples its own image and named UV and applies its
  own affine transform, midlevel, signed scale and OBJECT/WORLD conversion.
  The existing per-object camera fade applies to all branches, using the
  largest material displacement amplitude for LOD/fade.
- Shared material boundaries are position-welded and locked. Mixed-material
  vertices route to a zero-offset branch as an additional safeguard.
  Base LOD has no displacement mask and remains planar. Per-mesh GN
  groups hold image pointers on nodes, not modifier ID-pointer inputs.
- The existing original-material isolation, SOURCE backup, shared mesh
  guard and Restore remain in effect. Normal assets are generated per
  slot; automatic normal-blend hookup is not part of this milestone.

Reports have displacement.mode=auto_multi, a material-slot specification
dictionary, engine=qem, qem_tiles_built equal to the number of used
material slots, and qem_materials diagnostics with each tile's image
shape, grid size, scale, region count and triangles. Missing maps,
unsupported shader chains, object-linked material slots, incompatible
extra UVs, partial linked-mesh selection, and stale native wheels are
explicit skips or errors. No silent fallback.

This is still the supported affine shader subset, not arbitrary shader
baking. The first implementation caps automatic multi-material mode at
64 used slots (sparse uint16 slot indices supported). Degenerate input,
existing partial CAD edge overlaps and problematic geometry remain
subject to the earlier QEM constraints. All output geometry is planar.

## Verification

    cd core
    cargo test --locked --test material_qem_tests
    cargo test --locked
    maturin build --release --locked
    cd ..

Install the freshly built native wheel into Blender or set
ADAPTCDT_TEST_SITE to its isolated installation directory. Then run:

    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_material_displacement.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_shader_displacement.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_camera_lod.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate_qem.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate.py

    python -m pytest tests/test_sse.py tests/test_camera_lod.py

The material integration test uses a vertical groove and horizontal groove
on 24x24 and 16x16 images, different UV names, a third auxiliary UV layer,
sparse material slots, different affine transformations, OBJECT/WORLD
scales, actual Rust input and native GN Z samples. It checks edge incidence,
locked/welded seams, exact named loop UV preservation, unselected objects,
repeat Generate, Restore and an explicit non-affine auxiliary UV skip.
