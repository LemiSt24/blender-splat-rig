# SPDX-License-Identifier: GPL-3.0-or-later

import os

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import export, importer, rig


def _active_splat(context):
    obj = context.active_object
    return obj if rig.is_splat(obj) else None


class SPLATRIG_OT_import_ply(bpy.types.Operator, ImportHelper):
    """Import a Gaussian splat PLY, including SuperSplat variants"""

    bl_idname = "splat_rig.import_ply"
    bl_label = "Import Gaussian Splat"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    upright: BoolProperty(
        name="Upright",
        description="Convert from the common splat convention (-Y up, Z forward) to Blender's Z up",
        default=True,
    )

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name] or [self.filepath]
        for path in paths:
            try:
                importer.import_splat(context, path, upright=self.upright)
            except importer.SplatFormatError as err:
                self.report({"ERROR"}, f"{os.path.basename(path)}: {err}")
                return {"CANCELLED"}
        return {"FINISHED"}


class SPLATRIG_OT_export_ply(bpy.types.Operator, ExportHelper):
    """Export the active splat as it is deformed now, or one PLY per frame"""

    bl_idname = "splat_rig.export_ply"
    bl_label = "Export Gaussian Splat"

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})
    use_frame_range: BoolProperty(
        name="Frame Range",
        description="Write one file per frame of the scene's frame range (name_0001.ply, ...)",
        default=False,
    )
    space: EnumProperty(
        name="Space",
        items=(
            ("WORLD", "World", "Include the object's transform, so moving the object shows in the export"),
            ("LOCAL", "Local", "Splat coordinates without the object's transform"),
        ),
        default="WORLD",
    )
    splat_convention: BoolProperty(
        name="Splat Convention (-Y Up)",
        description="Convert from Blender's Z up to the -Y up used by most splat tools (reverses Upright import)",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        return _active_splat(context) is not None

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "use_frame_range")
        layout.prop(self, "space")
        row = layout.row()
        row.enabled = self.space == "WORLD"
        row.prop(self, "splat_convention")

    def execute(self, context):
        obj = _active_splat(context)
        scene = context.scene
        if not self.use_frame_range:
            count = export.export_splat(context, obj, self.filepath, self.space, self.splat_convention)
            self.report({"INFO"}, f"Exported {count} splats")
            return {"FINISHED"}

        frames = range(scene.frame_start, scene.frame_end + 1, scene.frame_step)
        current = scene.frame_current
        wm = context.window_manager
        wm.progress_begin(0, len(frames))
        try:
            for i, frame in enumerate(frames):
                scene.frame_set(frame)
                path = export.sequence_path(self.filepath, frame)
                export.export_splat(context, obj, path, self.space, self.splat_convention)
                wm.progress_update(i + 1)
        finally:
            wm.progress_end()
            scene.frame_set(current)
        self.report({"INFO"}, f"Exported {len(frames)} frames")
        return {"FINISHED"}


class SPLATRIG_OT_rig(bpy.types.Operator):
    """Create a proxy mesh with automatic weights and deform the splat with the armature"""

    bl_idname = "splat_rig.rig"
    bl_label = "Rig Splat"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        return splat is not None and splat.splat_rig.armature is not None and not rig.is_rigged(splat)

    def execute(self, context):
        splat = _active_splat(context)
        settings = splat.splat_rig
        info = rig.rig_splat(context, splat, settings.armature, radius=settings.proxy_radius)
        msg = f"Rigged with {info['bones']} bones, proxy has {info['proxy_vertices']} vertices"
        if info["fallback_vertices"]:
            self.report({"WARNING"}, msg + f" in {info['islands']} parts; automatic weights missed "
                f"{info['fallback_vertices']} vertices, they got distance based weights. Check them with Paint Weights")
        else:
            self.report({"INFO"}, msg)
        return {"FINISHED"}


class SPLATRIG_OT_edit_weights(bpy.types.Operator):
    """Enter weight paint mode on the proxy; Ctrl+click bones to pick a group"""

    bl_idname = "splat_rig.edit_weights"
    bl_label = "Paint Weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        return splat is not None and splat.splat_rig.proxy is not None

    def execute(self, context):
        splat = _active_splat(context)
        settings = splat.splat_rig
        proxy = settings.proxy
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        proxy.hide_set(False)
        proxy.hide_viewport = False
        for obj in context.selected_objects:
            obj.select_set(False)
        settings.armature.select_set(True)
        proxy.select_set(True)
        context.view_layer.objects.active = proxy
        if rig.is_rigged(splat):
            rig.set_live_weights(splat, True)
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return {"FINISHED"}


class SPLATRIG_OT_finish_weights(bpy.types.Operator):
    """Leave weight paint mode, bake the weights and select the splat again"""

    bl_idname = "splat_rig.finish_weights"
    bl_label = "Done Painting"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return rig.splat_of_proxy(context.active_object) is not None

    def execute(self, context):
        splat = rig.splat_of_proxy(context.active_object)
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        rig.bake_weights(context, splat)
        for obj in context.selected_objects:
            obj.select_set(False)
        splat.splat_rig.proxy.hide_set(True)
        splat.select_set(True)
        context.view_layer.objects.active = splat
        return {"FINISHED"}


class SPLATRIG_OT_update_bones(bpy.types.Operator):
    """Rebuild the rig after adding, removing or renaming bones"""

    bl_idname = "splat_rig.update_bones"
    bl_label = "Update Bones"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return rig.is_rigged(_active_splat(context))

    def execute(self, context):
        bones = rig.update_bones(_active_splat(context))
        self.report({"INFO"}, f"Rig uses {len(bones)} deform bones")
        return {"FINISHED"}


class SPLATRIG_OT_bake_weights(bpy.types.Operator):
    """Store the weights on the splat and stop the live transfer (faster playback)"""

    bl_idname = "splat_rig.bake_weights"
    bl_label = "Bake Weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return rig.is_rigged(_active_splat(context))

    def execute(self, context):
        count = rig.bake_weights(context, _active_splat(context))
        self.report({"INFO"}, f"Baked {count} weight attributes")
        return {"FINISHED"}


class SPLATRIG_OT_live_weights(bpy.types.Operator):
    """Transfer weights from the proxy live again"""

    bl_idname = "splat_rig.live_weights"
    bl_label = "Live Weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return rig.is_rigged(_active_splat(context))

    def execute(self, context):
        rig.set_live_weights(_active_splat(context), True)
        return {"FINISHED"}


class SPLATRIG_OT_unrig(bpy.types.Operator):
    """Remove the rig, the proxy mesh and all splat weights"""

    bl_idname = "splat_rig.unrig"
    bl_label = "Remove Rig"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        return splat is not None and (rig.is_rigged(splat) or splat.splat_rig.proxy is not None)

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        rig.unrig(_active_splat(context))
        return {"FINISHED"}


classes = (
    SPLATRIG_OT_import_ply,
    SPLATRIG_OT_export_ply,
    SPLATRIG_OT_rig,
    SPLATRIG_OT_edit_weights,
    SPLATRIG_OT_finish_weights,
    SPLATRIG_OT_update_bones,
    SPLATRIG_OT_bake_weights,
    SPLATRIG_OT_live_weights,
    SPLATRIG_OT_unrig,
)
