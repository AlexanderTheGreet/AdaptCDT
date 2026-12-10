# Object-level camera / LOD milestone

The Rust QEM and legacy CDT entry points are unchanged. Step 0 now evaluates
a single world-space AABB per object and timeline sample, not the original
vertices' individual visibility or density.

## Algorithm

- Calculate the SOURCE mesh's local AABB once. Transform its center and
  extent using the object's sampled world matrix. Rotation, anisotropic
  scale and shear yield a conservative world AABB.
- Derive perspective or orthographic frustum half-spaces from Blender
  Camera.view_frame(scene=scene), including lens shift, render aspect,
  pixel aspect, clip_start and clip_end. Expand the side planes using
  the existing frustum margin.
- Reject an AABB only if it lies fully outside one plane (support-point
  test). This is a conservative broad phase: it can retain false
  positives, but cannot reject a box that intersects the frustum merely
  because its corners are outside.
- The scalar perspective PPM is the camera's pixel focal factor divided
  by the Euclidean closest distance to the AABB, clamped to clip_start.
  Orthographic PPM is constant. A visible AABB within clip_start forces
  LOD0, including bypassing the hysteresis band.
- Keep max-pooling across cameras, priority and the existing offscreen
  floor. For compatibility the grazing control is now an object-wide
  conservative upper bound (1+k), not a sampled normal field.
- Pool scalar local PPM across every sampled frame and instance requiring
  a tier. The local conversion uses the largest singular value of the
  sampled world linear transform. Broadcast one float32 epsilon to the
  existing Rust vert_epsilon interface. No per-vertex variation remains.
- Preserve timeline sampling, camera modes, hysteresis, LOD slots and
  native GN fade. The fade still follows the active camera; perspective
  fade distances use the same camera pixel focal factor (without the
  grazing boost, as before).

For a visible object below the screen-space displacement threshold,
Base is still a valid intentional LOD, not a frustum rejection.
The existing coarsest-LOD override and offscreen floor remain supported.
Unsupported nonplanar camera projections are conservatively retained with
an approximate perspective PPM; their accurate optical SSE is out of scope.

Generate reports camera_analysis (per object / sampled frame: ppm,
visible, visible_cameras, distance_m, near_clip, tier), epsilon_local_by_tier
and the existing engine_stats. No geometry engine runs for Base-only
objects. The per-mesh single-map contract, native GN displacement,
SOURCE/Restore and existing UI settings are otherwise unchanged.

## Reproduce

From the repository root:

    python -m pytest tests/test_sse.py tests/test_camera_lod.py
    cd core
    cargo test --locked
    maturin build --release --locked
    cd ..

Install the native wheel into Blender or set ADAPTCDT_TEST_SITE to
its isolated installation directory. Then run:

    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_camera_lod.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate_qem.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate.py

The new headless test uses a close 16 x 16 wall filling the view while
every original corner lies outside. An identical translated wall is
truly offscreen. The first must generate QEM LOD0, the second must
report Base/no engine, and the real Rust epsilon buffer is inspected
for exact uniformity. It also checks camera modes, active camera
markers, shifted perspective and orthographic projection and fade.
