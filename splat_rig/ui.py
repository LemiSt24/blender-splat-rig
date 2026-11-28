# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
from bpy.props import FloatProperty, PointerProperty

from . import importer, layouts, rig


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
    proxy_radius: FloatProperty(
        name="Proxy Radius",
        description="Radius around each splat when building the proxy volume; 0 picks 1% of the object size",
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
        painted = rig.splat_of_proxy(obj)
        if painted is not None:
            col = layout.column(align=True)
            col.label(text=f"Weights of {painted.name}", icon="WPAINT_HLT")
            col.label(text="Ctrl+click a bone to pick it")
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
            layout.operator("splat_rig.rig", icon="ARMATURE_DATA")
            layout.separator()
            layout.operator("splat_rig.export_ply", icon="EXPORT")
            return

        col = layout.column(align=True)
        col.label(text=f"Armature: {settings.armature.name if settings.armature else '-'}", icon="ARMATURE_DATA")
        col.label(text=f"Proxy: {settings.proxy.name if settings.proxy else '-'}", icon="MESH_DATA")
        layout.operator("splat_rig.edit_weights", icon="WPAINT_HLT")

        live = obj.modifiers[rig.WEIGHTS_MODIFIER].show_viewport
        row = layout.row(align=True)
        if live:
            row.operator("splat_rig.bake_weights", icon="CHECKMARK")
        else:
            row.operator("splat_rig.live_weights", icon="FILE_REFRESH")
        layout.operator("splat_rig.update_bones", icon="BONE_DATA")
        layout.operator("splat_rig.unrig", icon="X")
        layout.separator()
        layout.operator("splat_rig.export_ply", icon="EXPORT")


def menu_import(self, context):
    if importer.has_native_splats():
        self.layout.operator("splat_rig.import_ply", text="Gaussian Splat (.ply)")


def menu_export(self, context):
    self.layout.operator("splat_rig.export_ply", text="Gaussian Splat (.ply)")


classes = (SplatRigSettings, SPLATRIG_PT_main)
