# Automatic shader displacement milestone (part 1)

Historical scope of part 1: the subsequent heterogeneous QEM support is
specified in MATERIAL_DISPLACEMENT_MILESTONE.md. Legacy CDT still uses
one image and retains the heterogeneous skip.

Auto detection is the default when the object's optional manual override
image is empty. The old explicit manual image/height/midlevel fields remain
compatible with existing scenes/scripts. Setting an image explicitly
overrides all used material slots; the report records manual mode.

## Supported automatic chains

Exactly one active Material Output -> scalar Displacement -> a single
opaque grayscale Non-Color image, with Flat / Repeat / Linear sampling.
The arrow here denotes backwards traversal from the output. Direct UV,
Texture Coordinate UV, or an explicit UV Map are supported. Reroutes may
occur between stages. The following height stages are accepted:

- RGB to BW of the supported grayscale chain.
- Math ADD, SUBTRACT, MULTIPLY, DIVIDE (constant nonzero denominator),
  MULTIPLY_ADD, with exactly one texture-dependent input and all other
  inputs constant. Clamp is accepted only when inactive for the image range.
- Scalar LINEAR Map Range with constant endpoints and nonzero source
  interval. Clamp must be inactive over the actual input range.
- Two-stop, LINEAR RGB Color Ramp with opaque grayscale stops and the
  actual input range contained in the stop interval.

The chain reduces to height = a * image + b. The Rust engine receives the
transformed heightfield; native Geometry Nodes applies the same affine
transform before its existing Midlevel subtraction, Strength and fade.
There is no intermediate baked image or nonlinear approximation.
Shader OBJECT/WORLD space and a static positive uniform object transform
are supported. The original Scale/Midlevel are recorded. Negative Scale is
represented in Rust by a signed heightfield with positive magnitude.
Automatic camera amplitude uses both transformed variation and peak offset.

## Explicit unsupported cases

Procedural/colored/transparent images, UDIM/sequence/movie, non-Repeat
or non-Linear sampling, non-UV coordinates and Mapping transforms, linked
Scale/Midlevel or Normal, multiple active renderer-specific outputs,
nonlinear Math/Map Range/Color Ramp (including active clamping),
animated/driven node trees, constant heightfields, non-uniform or
animated auto object scale, ambiguous chains, missing UV maps. These
report a concrete skip reason without applying a common image or altering
the material.

Every *used* material slot is checked. An object with missing/unsupported
displacement in a used slot or different image/UV/affine coefficients,
Scale, Midlevel or space across slots is skipped as a whole. Separate
material IDs with equivalent specifications work. The native engine/GN
still has one image per mesh, so heterogeneous per-material maps are a
separate verified milestone, not a silent fallback. The explicit manual
override is intentionally a common map; the report states this.

## Material and mesh ownership

On successful geometry generation only, linked displacement materials
are copied for the working mesh and all LOD helpers. All Material Output
Displacement links are removed on the copies. The original materials and
their node trees are untouched, including the SOURCE backup and unselected
objects with shared materials. Restore recovers the original slots from
SOURCE. Repeated Generate discovers from SOURCE, not the disconnected
copies. A Base-only result keeps the original shader; if previously
generated, it restores the original first.

Linked mesh instances are processed as a group only when all users are
included and their displacement specifications agree. Partial Generate
or Restore of a linked mesh group is skipped to avoid modifying an
unselected user. Object-linked material overrides are explicitly skipped.

Reports add status (generated/base/skipped) and displacement details
(mode, image, UV map, a/b, scale, midlevel, space). Skips log reasons.
The previous engine diagnostics, camera diagnostics, GN input/keyframe
conventions, position-only weld and planar SOURCE contract remain.

## Reproduce

From repository root, with the native wheel installed in Blender or
ADAPTCDT_TEST_SITE set to its isolated installation path:

    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_shader_displacement.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_camera_lod.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate_qem.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate.py

    python -m pytest tests/test_sse.py tests/test_camera_lod.py
    cd core && cargo test --locked

The new shader test checks the actual transformed Rust input and the
native GN evaluated Z values against the affine height equation, QEM
diagnostics, rerun, timeline helper materials, Restore, untouched users,
unsupported chains, explicit manual override, equivalent/heterogeneous
material slots and Base-only behavior.

This is not the final UI simplification or multi-image-per-mesh milestone.
It does not automatically connect the normal-blend group into existing
material graphs; generated normal assets remain available as before.
