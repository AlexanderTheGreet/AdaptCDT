"""Add-on properties (scene settings + per-object displacement settings)."""
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from bpy.types import PropertyGroup


class AdaptCDTSceneSettings(PropertyGroup):
    # The only primary quality control. Explicit centimetres keep the
    # physical target independent of Blender's display unit system.
    target_detail_cm: FloatProperty(name="Target Detail (cm)", default=0.5,
        min=0.001, soft_min=0.05, soft_max=10.0, precision=3,
        description="Soft QEM edge-size preference in centimetres; important features may require smaller triangles")
    # Step 0
    camera_mode: EnumProperty(
        name="Cameras",
        items=[("ACTIVE", "Active (timeline)", "Scene camera at each sampled frame (follows camera markers)"),
               ("SELECTED", "Selected", "All selected camera objects"),
               ("ALL", "All", "Every camera object in the scene")],
        default="ACTIVE")
    use_timeline: BoolProperty(name="Use Timeline", default=True,
                               description="Sample the whole frame range; otherwise only the current frame")
    frame_step: IntProperty(name="Frame Step", default=5, min=1, soft_max=50)
    grazing_k: FloatProperty(name="Grazing Factor k", default=1.0, min=0.0, soft_max=4.0,
                             description="Conservative object-wide grazing detail boost (1 + k); no vertex-wise density variation")
    frustum_margin: FloatProperty(name="Frustum Margin", default=0.1, min=0.0, max=2.0,
                                  description="Extra screen margin (fraction) still counted as visible")
    outside_min_ppm: FloatProperty(name="Off-screen Min PPM", default=0.0, min=0.0,
                                   description="Pixels-per-meter assumed for surfaces outside every frustum "
                                               "(raise for mirrors / GI)")
    max_tiers: IntProperty(name="Max LOD Tiers", default=4, min=2, max=6,
                           description="Number of LOD tiers including the Base (un-subdivided) tier")
    hysteresis: FloatProperty(name="LOD Hysteresis", default=0.15, min=0.0, max=0.5, subtype="FACTOR")
    fade_start_px: FloatProperty(name="Fade Start (px)", default=3.0, min=0.01,
                                 description="Displacement height in pixels where the fade starts")
    fade_end_px: FloatProperty(name="Fade End (px)", default=1.0, min=0.001,
                               description="Displacement height in pixels where the surface is flat")
    min_fade_floor: FloatProperty(name="Min Fade Floor", default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    # Advanced / compatibility controls
    remesh_engine: EnumProperty(name="Remesh Engine", items=[
        ("CDT", "Greedy CDT (legacy)", "Existing per-triangle refinement"),
        ("QEM", "Periodic UV QEM", "Region clipping and synchronized seams; no fallback")], default="QEM")
    min_edge_len_m: FloatProperty(name="Legacy CDT Min Edge Length (m)", default=0.002, min=1e-5, unit="LENGTH")
    corner_angle_deg: FloatProperty(name="Corner Angle", default=45.0, min=0.0, max=180.0)
    mask_falloff_m: FloatProperty(name="Mask Falloff (m)", default=0.02, min=0.0, unit="LENGTH")
    max_verts_per_face: IntProperty(name="Max Verts / Face", default=4096, min=4)
    max_total_verts: IntProperty(name="Max Total Verts", default=8_000_000, min=100)
    blur_sigma_px: FloatProperty(name="Macro Blur σ (px)", default=1.75, min=0.0, max=8.0)
    generate_normal_maps: BoolProperty(name="Generate Normal Maps", default=True,
                                       description="Create Full + Residual normal map images and the "
                                                   "AdaptCDT_Normal_Blend shader group")
    normal_strength: FloatProperty(name="Normal Strength", default=2.0, min=0.0)


class AdaptCDTObjectSettings(PropertyGroup):
    disp_image: PointerProperty(name="Manual Override Image", type=bpy.types.Image,
                                description="Optional explicit override for all used material slots; empty = auto from shader")
    disp_height_m: FloatProperty(name="Height (m)", default=0.05, min=1e-5, unit="LENGTH",
                                 description="Physical displacement height (map 0..1 -> this many meters)")
    midlevel: FloatProperty(name="Midlevel", default=0.5, min=0.0, max=1.0)
    priority: FloatProperty(name="Priority", default=1.0, min=0.01, soft_max=10.0,
                            description="Detail multiplier (e.g. roof tiles seen at grazing angles)")
    max_lod_index: IntProperty(name="Coarsest LOD (-1 = off)", default=-1, min=-1, max=5,
                               description="force_min_detail: never use a coarser LOD tier than this")
    uv_map: StringProperty(name="UV Map", default="",
                           description="UV map used for displacement (empty = active UV map)")
    source_mesh: PointerProperty(name="Source Mesh", type=bpy.types.Mesh,
                                 description="Untouched backup of the original mesh")


classes = (AdaptCDTSceneSettings, AdaptCDTObjectSettings)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.adaptcdt = PointerProperty(type=AdaptCDTSceneSettings)
    bpy.types.Object.adaptcdt = PointerProperty(type=AdaptCDTObjectSettings)


def unregister():
    del bpy.types.Object.adaptcdt
    del bpy.types.Scene.adaptcdt
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
