# AdaptCDT

UV-space **periodic QEM adaptive displacement remesher** and native LOD system for **Blender 5.3+** (legacy per-triangle CDT remains available).

* `core/` – Rust engine (`adaptcdt-core`, PyO3 + rust-numpy): adaptive planar QEM / legacy CDT + `disp_mask` only.
* `addon/` – Blender extension: Step 0 (multi-camera / timeline SSE, LOD tiers, fade distances),
  in-place mesh replacement with a `*_SOURCE` backup, and the native `Adaptive_LOD_Switch` Geometry Nodes setup.
* `docs/` – `ARCHITECTURE.md`, `ENGINE_SPEC.md` (source of truth).
* `tests/` – NumPy/pytest tests and headless Blender tests (`tests/blender`).

The output is 100 % native Blender data (meshes, a Geometry Nodes modifier, `disp_mask` / `disp_fade`
attributes, normal-map images): it renders in Cycles / EEVEE without the add-on installed.

## Build

```powershell
# 1. Rust engine
cd core
cargo test                       # unit + fail-safe tests
maturin build --release          # -> core/target/wheels/adaptcdt_core-*.whl (abi3, CPython >= 3.11)

# 2. Package the Blender extension (bundles the wheel)
copy core\target\wheels\*.whl addon\wheels\
blender --command extension build --source-dir addon --output-dir dist
# install dist/adaptcdt-*.zip via Preferences > Get Extensions > Install from Disk
```

For development, install the wheel into any Python (`maturin develop --release`) or into a folder on
Blender's `sys.path`.

## Tests

```powershell
python -m pytest tests                       # engine round-trip + Step 0 math (needs the wheel installed)
blender --factory-startup -b --python tests/blender/test_generate.py   # end-to-end in Blender 5.3
```

## Usage

1. Select the mesh objects. Use a supported UV-mapped displacement shader and a scene camera. The **Advanced / Manual override** panel is optional (and collapsed by default).
2. In *3D View > Sidebar > AdaptCDT*, leave **Target Detail (cm)** at the default **0.5 cm** or adjust it, then press **Generate**. QEM is the default. The detail size is a preference, not a hard minimum: narrow height features can retain finer edges. **Restore** works on selected generated objects only.
3. The object keeps its identity: its mesh is replaced in place (LOD tier of highest quality used), the
   original lives on as `Name_SOURCE` (fake user). Further tiers are hidden helper objects `Name_LODn`
   referenced by the `Adaptive_LOD_Switch` modifier. `LOD_Slot`, `Fade_Start`, `Fade_End` are keyframed
   when the camera / focal length animates.
4. In materials, use the `AdaptCDT_Normal_Blend` node group: `disp_fade` (written by Geometry Nodes)
   cross-fades the Residual and Full normal maps (`<image>_ResidualN`, `<image>_FullN`).

See [Simple workflow and detail target](docs/SIMPLE_WORKFLOW_MILESTONE.md) for the selection contract, unit conversion and regression commands.

## Notes / limits

* Blender 5.3 stores modifier inputs as `mod.properties.inputs[id]["value"]`; image / LOD-object references are stored
  on the nodes of a per-source-mesh copy of the group (assigning ID pointers as modifier inputs hangs depsgraph evaluation in 5.3).
* Displacement is evaluated per vertex from the point-domain UV; at UV seams the UV is the corner average.
* Distance fade uses the *Active Camera* (follows camera markers); object scale is taken into account.
