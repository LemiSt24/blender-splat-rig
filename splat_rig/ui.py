# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
from bpy.props import BoolProperty, FloatProperty, PointerProperty

from . import autorig, importer, layouts, live, rig


class SplatRigSettings(bpy.types.PropertyGroup):
    armature: PointerProperty(
        name="Armature",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
    )
    proxy: PointerProperty(
        name="Proxy",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "MESH",
    )
    bone_frames: PointerProperty(
        name="Bone Frames",
        description="Hidden helper mesh carrying the bone matrices for the skinning",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "MESH",
    )
    proxy_owned: BoolProperty(
        name="Proxy Owned",
        description="The proxy was built by the add-on and is removed with the rig",
        default=True,
    )
    autorig_reference: PointerProperty(
        name="Auto-Rig Mesh",
        description="Mesh exported for an external auto-rigger; its result is aligned to it",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "MESH",
    )
    show_weights: BoolProperty(
        name="Show Weights on Splats",
        description="While painting, color the splats by the weight of the bone being painted",
        default=True,
        update=lambda self, context: live.set_show_weights(self.id_data),
    )
    preserve_volume: BoolProperty(
        name="Preserve Volume",
        description="Blend bone rotations as dual quaternions, so twisted limbs keep their volume "
                    "(like the Armature modifier option)",
        default=False,
        update=lambda self, context: rig.update_skin_group(self.id_data),
        override={"LIBRARY_OVERRIDABLE"},  # can be switched in a shot that links the character
    )
    proxy_radius: FloatProperty(
        name="Proxy Radius",
        description="Largest sphere radius when building the proxy volume; smaller values keep narrow gaps "
                    "open, larger ones close holes. 0 picks 1% of the object size; values below 0.2% "
                    "are raised to it",
        default=0.0,
        min=0.0,
        subtype="DISTANCE",
    )


class SPLATRIG_PT_main(bpy.types.Panel):
    bl_label = "Splat Rig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Splat Rig"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        edited_for = next((o for o in bpy.data.objects
                           if rig.is_splat(o) and o.splat_rig.autorig_reference == obj), None) if obj else None
        if edited_for is not None:
            col = layout.column(align=True)
            col.label(text=f"Auto-rig mesh of {edited_for.name}", icon="MESH_DATA")
            col.label(text="Separate limbs that touch the body")
            layout.operator("splat_rig.export_autorig", icon="EXPORT")
            return
        painted = rig.splat_of_proxy(obj)
        if painted is not None:
            col = layout.column(align=True)
            col.label(text=f"Weights of {painted.name}", icon="WPAINT_HLT")
            col.label(text="Ctrl+click a bone to pick it")
            layout.prop(painted.splat_rig, "show_weights")
            layout.operator("splat_rig.finish_weights", icon="CHECKMARK")
            return
        if not rig.is_splat(obj):
            reason = layouts.unsupported_reason(obj)
            if reason:
                col = layout.column(align=True)
                col.alert = True
                for line in reason.split(". "):
                    col.label(text=line)
            else:
                layout.label(text="Select a Gaussian splat")
            if importer.has_native_splats():
                layout.operator("splat_rig.import_ply", icon="IMPORT")
            return

        settings = obj.splat_rig
        if not rig.is_rigged(obj):
            layout.prop(settings, "armature")
            layout.prop(settings, "proxy_radius")
            if settings.armature is not None and autorig.skinned_mesh(settings.armature) is not None:
                layout.operator("splat_rig.rig_autorig", icon="ARMATURE_DATA")
            else:
                layout.operator("splat_rig.rig", icon="ARMATURE_DATA")
            box = layout.box()
            box.label(text="No armature yet?", icon="QUESTION")
            box.operator("splat_rig.export_autorig", icon="EXPORT")
            box.operator("splat_rig.edit_autorig", icon="EDITMODE_HLT")
            layout.separator()
            layout.operator("splat_rig.export_ply", icon="EXPORT")
            return

        col = layout.column(align=True)
        if not rig.is_editable(obj):
            col.label(text=rig.LINKED_MESSAGE, icon="LINKED")
        col.label(text=f"Armature: {settings.armature.name if settings.armature else '-'}", icon="ARMATURE_DATA")
        col.label(text=f"Proxy: {settings.proxy.name if settings.proxy else '-'}", icon="MESH_DATA")
        layout.prop(settings, "preserve_volume")
        layout.operator("splat_rig.edit_weights", icon="WPAINT_HLT")

        layout.operator("splat_rig.update_bones", icon="BONE_DATA")
        if autorig.armatures_with_action(exclude=settings.armature):
            layout.operator("splat_rig.apply_animation", icon="ACTION")
        layout.operator("splat_rig.unrig", icon="X")
        layout.separator()
        layout.operator("splat_rig.export_ply", icon="EXPORT")


def menu_import(self, context):
    if importer.has_native_splats():
        self.layout.operator("splat_rig.import_ply", text="Gaussian Splat (.ply)")


def menu_export(self, context):
    self.layout.operator("splat_rig.export_ply", text="Gaussian Splat (.ply)")


classes = (SplatRigSettings, SPLATRIG_PT_main)
