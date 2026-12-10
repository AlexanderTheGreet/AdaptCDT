"""Operators and UI panel."""
import bpy
from bpy.types import Operator, Panel

from . import generate


class ADAPTCDT_OT_generate(Operator):
    bl_idname = "adaptcdt.generate"
    bl_label = "Generate Adaptive LODs"
    bl_description = "Run the selected remesher on the selected objects and set up the Geometry Nodes LOD switch"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls,context):
        return any(o.type=="MESH" for o in context.selected_objects)

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            reps = generate.generate(context, context.selected_objects, log=lambda m: self.report({"INFO"}, m))
        except Exception as e:  # report instead of crashing the UI
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        count = sum(len(r["objects"]) for r in reps if r.get("status") == "generated")
        skipped = sum(len(r["objects"]) for r in reps if r.get("status") != "generated")
        self.report({"INFO"}, f"AdaptCDT: generated {count}, skipped/Base {skipped} object(s)")
        return {"FINISHED"} if count or any(r.get("status") == "base" for r in reps) else {"CANCELLED"}


class ADAPTCDT_OT_restore(Operator):
    bl_idname = "adaptcdt.restore"
    bl_label = "Restore Original Mesh"
    bl_description = "Put the untouched SOURCE mesh back and remove the LOD setup"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls,context):
        return any(o.type=="MESH" and o.adaptcdt.source_mesh is not None
                   for o in context.selected_objects)

    def execute(self, context):
        if context.mode!="OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            count=generate.restore(bpy,list(context.selected_objects),
                log=lambda m:self.report({"INFO"},m),context=context)
        except Exception as e:
            self.report({"ERROR"},str(e))
            return {"CANCELLED"}
        self.report({"INFO"},f"AdaptCDT: restored {count} object(s)")
        return {"FINISHED"} if count else {"CANCELLED"}


class ADAPTCDT_PT_panel(Panel):
    bl_idname = "ADAPTCDT_PT_panel"
    bl_label = "AdaptCDT"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AdaptCDT"

    def draw(self, context):
        layout = self.layout
        st = context.scene.adaptcdt
        selected = [o for o in context.selected_objects if o.type=="MESH"]
        manual = sum(o.adaptcdt.disp_image is not None for o in selected)
        layout.label(text=f"Selected meshes: {len(selected)}",icon="RESTRICT_SELECT_OFF")
        row = layout.row()
        row.enabled = st.remesh_engine=="QEM"
        row.prop(st,"target_detail_cm")
        layout.label(text="Finer detail allowed when needed")
        if st.remesh_engine!="QEM":
            layout.label(text="Legacy CDT active",icon="INFO")
        else:
            layout.label(text="Automatic shader and camera LOD")
        if manual:
            layout.label(text=f"Manual overrides: {manual}",icon="INFO")
        if st.camera_mode=="ACTIVE" and context.scene.camera is None:
            layout.label(text="No active camera",icon="ERROR")
        col = layout.column(align=True)
        col.operator("adaptcdt.generate",text="Generate",icon="MOD_REMESH")
        col.operator("adaptcdt.restore",text="Restore",icon="LOOP_BACK")


class ADAPTCDT_PT_advanced(Panel):
    bl_idname = "ADAPTCDT_PT_advanced"
    bl_label = "Advanced / Manual override"
    bl_parent_id = "ADAPTCDT_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AdaptCDT"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        st = context.scene.adaptcdt
        obj = context.active_object
        if obj and obj.type=="MESH" and obj.select_get():
            o = obj.adaptcdt
            box = layout.box()
            box.label(text=f"Object: {obj.name}")
            box.label(text="Auto: shader displacement" if o.disp_image is None else "Manual displacement override")
            box.template_ID(o,"disp_image",open="image.open")
            if o.disp_image is not None:
                box.prop(o,"disp_height_m")
                box.prop(o,"midlevel")
            box.prop(o,"priority")
            box.prop(o,"max_lod_index")
            if obj.data.uv_layers:
                box.prop_search(o,"uv_map",obj.data,"uv_layers")
            if o.source_mesh:
                box.label(text=f"Source: {o.source_mesh.name}",icon="MESH_DATA")
        col=layout.column(align=True)
        col.label(text="Cameras / timeline")
        col.prop(st,"camera_mode")
        col.prop(st,"use_timeline")
        if st.use_timeline:
            col.prop(st,"frame_step")
        col.prop(st,"max_tiers")
        col.prop(st,"hysteresis")
        col.prop(st,"grazing_k")
        col.prop(st,"frustum_margin")
        col.prop(st,"outside_min_ppm")
        col=layout.column(align=True)
        col.label(text="Fade")
        col.prop(st,"fade_start_px")
        col.prop(st,"fade_end_px")
        col.prop(st,"min_fade_floor")
        col=layout.column(align=True)
        col.label(text="Engine")
        col.prop(st,"remesh_engine")
        if st.remesh_engine=="CDT":
            col.prop(st,"min_edge_len_m")
            col.prop(st,"max_verts_per_face")
        col.prop(st,"corner_angle_deg")
        col.prop(st,"mask_falloff_m")
        col.prop(st,"max_total_verts")
        col.prop(st,"blur_sigma_px")
        col.prop(st,"generate_normal_maps")
        if st.generate_normal_maps:
            col.prop(st,"normal_strength")


classes = (ADAPTCDT_OT_generate, ADAPTCDT_OT_restore, ADAPTCDT_PT_panel, ADAPTCDT_PT_advanced)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
