# Simple workflow and physical soft detail target

New scene defaults select QEM, automatic displacement discovery, and the
existing automatic camera/timeline LOD settings. The main sidebar has a
selected-mesh count, **Target Detail (cm)** (default 0.5), Generate and
Restore. Advanced/manual override is a default-closed subpanel. Existing
technical properties and the explicitly selectable legacy CDT engine remain
for compatibility. Existing files that explicitly selected CDT keep that
selection.

## Selection

The public addon.generate.generate(context, objects=None) and
restore(bpy, objects=None) functions intersect any supplied object list
with the actual view-layer selection, deduplicate it, and reject
unselected mesh objects. The operators cannot run without the appropriate
selected mesh/backup. Linked-mesh groups still require every user to be
included; unselected shared materials remain untouched. Internal LOD
helpers and SOURCE backups continue to be managed by the existing workflow.

## Target size

0.5 cm = 5 mm. The target is always entered in centimetres (not scene
display units). Convert to mesh-local length:

    target_local = target_cm * 0.01 / (scene.scale_length * max_world_stretch)

Here scene.scale_length is scene.unit_settings.scale_length, and the
maximum stretch is the largest singular value of the sampled world linear
transforms across the mesh group and timeline. The existing Rust
min_edge_len_m parameter carries this local **soft** target on the QEM
route only. Its legacy CDT meaning remains unchanged.

QEM orders shorter-than-target collapse candidates ahead of longer ones,
then by the existing quadric/length cost. The original height-error,
topology, winding, aspect-ratio and periodic-boundary checks remain
mandatory for both candidate classes. The target does not stop refinement
or prohibit small edges, and it does not cap long edges in flat regions.
Actual local physical edge length is estimated using the existing tile's
conservative isotropic UV scale; irregular/anisotropic charts and clipping
can retain shorter edges. This is not a guaranteed edge-length distribution
or a monotonically decreasing triangle-count slider. Image-grid caps,
finite precision and source-mesh restrictions remain.

Native stats include qem_target_detail_local, and Generate reports
target_detail_cm and target_detail_local. QEM rejects stale native wheels
that do not confirm the requested local target.

## Regression commands

    python -m pytest tests/test_sse.py tests/test_camera_lod.py tests/test_detail_target.py
    cd core
    cargo test --locked
    maturin build --release --locked
    cd ..

Install the freshly built wheel into Blender or set ADAPTCDT_TEST_SITE.
From the repository root:

    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_simple_generate.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_material_displacement.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_shader_displacement.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_camera_lod.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate_qem.py
    blender --factory-startup -b --python-exit-code 1 --python tests/blender/test_generate.py

The new headless test checks the new default, collapsed advanced panel,
actual selection enforcement even when explicit object lists include
unselected objects, physical unit conversion reaching the real QEM core,
repeat Generate with a changed target, planar mesh storage and Restore.
Rust unit tests check queue preference and preservation of a 1.25 mm groove
with a 5 mm soft target at the specified error tolerance.
