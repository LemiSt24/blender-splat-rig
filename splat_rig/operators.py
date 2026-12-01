# SPDX-License-Identifier: GPL-3.0-or-later

import os

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import autorig, export, importer, live, rig
from . import proxy as proxy_mod


def _active_splat(context):
    obj = context.active_object
    return obj if rig.is_splat(obj) else None


def _editable(operator, splat):
    if rig.is_editable(splat):
        return True
    operator.poll_message_set(rig.LINKED_MESSAGE)
    return False


def _radius_note(context, splat):
    """Message if the Proxy Radius setting is below what the proxy can use, else an empty string."""
    wanted, smallest = splat.splat_rig.proxy_radius, proxy_mod.min_radius(splat)
    if not wanted or wanted >= smallest:
        return ""
    unit = context.scene.unit_settings
    text = bpy.utils.units.to_string(unit.system, "LENGTH", smallest * unit.scale_length, precision=2)
    return f". Proxy Radius was raised to {text}, the smallest that works for this splat"


def _splat_or_its_reference(context):
    """The active splat, or the splat whose auto-rig mesh is active (while editing it)."""
    splat = _active_splat(context)
    if splat is not None:
        return splat
    obj = context.active_object
    return next((o for o in bpy.data.objects if rig.is_splat(o) and o.splat_rig.autorig_reference == obj), None)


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
        if splat is None or splat.splat_rig.armature is None or rig.is_rigged(splat):
            return False
        return _editable(cls, splat)

    def execute(self, context):
        splat = _active_splat(context)
        settings = splat.splat_rig
        try:
            info = rig.rig_splat(context, splat, settings.armature, radius=settings.proxy_radius)
        except proxy_mod.EmptyProxyError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        msg = f"Rigged with {info['bones']} bones, proxy has {info['proxy_vertices']} vertices"
        note = _radius_note(context, splat) if info["islands"] else ""  # only if the proxy was built from the splat
        if info["fallback_vertices"]:
            self.report({"WARNING"}, msg + f" in {info['islands']} parts; automatic weights missed "
                f"{info['fallback_vertices']} vertices, they got distance based weights. Check them with Paint Weights"
                + note)
        else:
            self.report({"INFO"}, msg + note)
        return {"FINISHED"}


class SPLATRIG_OT_export_autorig(bpy.types.Operator, ExportHelper):
    """Export a closed mesh of the splat for an auto-rigger such as Mixamo (FBX or OBJ)"""

    bl_idname = "splat_rig.export_autorig"
    bl_label = "Export for Auto-Rigging"

    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx;*.obj", options={"HIDDEN"})
    check_extension = False
    facing: EnumProperty(
        name="Character Faces",
        description="Where the character looks in Blender; the file is turned to face the front (-Y)",
        items=(
            ("-Y", "-Y (Front View)", "Looks at you in the front view (numpad 1)"),
            ("+X", "+X", ""),
            ("+Y", "+Y", ""),
            ("-X", "-X", ""),
        ),
        default="-Y",
    )

    rebuild: BoolProperty(
        name="Rebuild Mesh",
        description="Build the mesh from the splat again; off keeps your edits from Edit Auto-Rig Mesh",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        splat = _splat_or_its_reference(context)
        return splat is not None and not rig.is_rigged(splat)

    def invoke(self, context, event):
        reference = _splat_or_its_reference(context).splat_rig.autorig_reference
        self.rebuild = reference is None or not reference.get(autorig.EDITED, False)
        return super().invoke(context, event)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "facing")
        layout.prop(self, "rebuild")

    def execute(self, context):
        splat = _splat_or_its_reference(context)
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not self.filepath.lower().endswith((".fbx", ".obj")):
            self.filepath += ".fbx"
        reference = splat.splat_rig.autorig_reference
        note = ""
        if self.rebuild or reference is None:
            try:
                reference = autorig.build_reference(context, splat, radius=splat.splat_rig.proxy_radius)
            except proxy_mod.EmptyProxyError as err:
                self.report({"ERROR"}, str(err))
                return {"CANCELLED"}
            note = _radius_note(context, splat)
        autorig.export_reference(context, reference, self.filepath, facing=self.facing)
        reference.hide_set(True)
        for obj in context.selected_objects:
            obj.select_set(False)
        splat.select_set(True)
        context.view_layer.objects.active = splat
        self.report({"INFO"}, f"Exported {os.path.basename(self.filepath)}. Rig it, import the result, then use "
                              "Rig with Auto-Rig Result" + note)
        return {"FINISHED"}


class SPLATRIG_OT_edit_autorig(bpy.types.Operator):
    """Edit the mesh for the auto-rigger, e.g. cut a hand apart that touches the body in the scan"""

    bl_idname = "splat_rig.edit_autorig"
    bl_label = "Edit Auto-Rig Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        return splat is not None and not rig.is_rigged(splat)

    def execute(self, context):
        try:
            autorig.edit_reference(context, _active_splat(context))
        except proxy_mod.EmptyProxyError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        self.report({"INFO"}, "Separate touching limbs, then Export for Auto-Rigging with Rebuild Mesh off")
        return {"FINISHED"}


class SPLATRIG_OT_rig_autorig(bpy.types.Operator):
    """Align the auto-rigger's armature and mesh to the splat and rig the splat with them"""

    bl_idname = "splat_rig.rig_autorig"
    bl_label = "Rig with Auto-Rig Result"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        if splat is None or rig.is_rigged(splat) or splat.splat_rig.armature is None:
            return False
        return autorig.skinned_mesh(splat.splat_rig.armature) is not None and _editable(cls, splat)

    def execute(self, context):
        splat = _active_splat(context)
        armature = splat.splat_rig.armature
        try:
            mesh, error, size = autorig.align_result(context, splat, armature)
        except proxy_mod.EmptyProxyError as err:
            self.report({"ERROR"}, str(err))
            return {"CANCELLED"}
        info = rig.rig_splat(context, splat, armature, proxy=mesh)
        msg = f"Rigged with {info['bones']} bones from {armature.name}; alignment error {error / size:.1%} of the height"
        self.report({"WARNING"} if error > 0.02 * size else {"INFO"}, msg)
        return {"FINISHED"}


def _animation_sources(self, context):
    splat = _active_splat(context)
    target = splat.splat_rig.armature if splat is not None else None
    items = [(o.name, o.name, f"Action {o.animation_data.action.name}")
             for o in autorig.armatures_with_action(exclude=target)]
    return items or [("", "None", "")]


class SPLATRIG_OT_apply_animation(bpy.types.Operator):
    """Use the animation of another armature with the same bones, e.g. a second Mixamo download"""

    bl_idname = "splat_rig.apply_animation"
    bl_label = "Apply Animation From"
    bl_options = {"REGISTER", "UNDO"}

    source: EnumProperty(name="From", items=_animation_sources)
    remove_source: BoolProperty(name="Remove Source", description="Delete the source armature afterwards",
                                default=True)

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        return rig.is_rigged(splat) and bool(autorig.armatures_with_action(exclude=splat.splat_rig.armature))

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        target = _active_splat(context).splat_rig.armature
        source = bpy.data.objects.get(self.source)
        if source is None:
            return {"CANCELLED"}
        action = autorig.apply_animation(context, source, target, remove_source=self.remove_source)
        self.report({"INFO"}, f"{target.name} plays {action.name}")
        return {"FINISHED"}


class SPLATRIG_OT_edit_weights(bpy.types.Operator):
    """Enter weight paint mode on the proxy; Ctrl+click bones to pick a group"""

    bl_idname = "splat_rig.edit_weights"
    bl_label = "Paint Weights"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        return splat is not None and splat.splat_rig.proxy is not None and _editable(cls, splat)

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
            live.start(splat)
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return {"FINISHED"}


class SPLATRIG_OT_finish_weights(bpy.types.Operator):
    """Leave weight paint mode, update the splat's weights and select it again"""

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
        live.stop(splat)
        live.sync(splat)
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
        splat = _active_splat(context)
        return rig.is_rigged(splat) and _editable(cls, splat)

    def execute(self, context):
        bones = rig.update_bones(context, _active_splat(context))
        self.report({"INFO"}, f"Rig uses {len(bones)} deform bones")
        return {"FINISHED"}


class SPLATRIG_OT_unrig(bpy.types.Operator):
    """Remove the rig, the proxy mesh and all splat weights"""

    bl_idname = "splat_rig.unrig"
    bl_label = "Remove Rig"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        splat = _active_splat(context)
        if splat is None or not (rig.is_rigged(splat) or splat.splat_rig.proxy is not None):
            return False
        return _editable(cls, splat)

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        rig.unrig(_active_splat(context))
        return {"FINISHED"}


classes = (
    SPLATRIG_OT_import_ply,
    SPLATRIG_OT_export_ply,
    SPLATRIG_OT_export_autorig,
    SPLATRIG_OT_edit_autorig,
    SPLATRIG_OT_rig_autorig,
    SPLATRIG_OT_apply_animation,
    SPLATRIG_OT_rig,
    SPLATRIG_OT_edit_weights,
    SPLATRIG_OT_finish_weights,
    SPLATRIG_OT_update_bones,
    SPLATRIG_OT_unrig,
)
