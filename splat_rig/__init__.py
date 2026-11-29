# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Lennard Strohmeyer and contributors

"""Splat Rig: deform 3D Gaussian Splats with armatures in Blender."""

import bpy

from . import live, operators, ui

_classes = ui.classes + operators.classes


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.splat_rig = bpy.props.PointerProperty(type=ui.SplatRigSettings, override={"LIBRARY_OVERRIDABLE"})
    bpy.types.TOPBAR_MT_file_import.append(ui.menu_import)
    bpy.types.TOPBAR_MT_file_export.append(ui.menu_export)
    live.register()


def unregister():
    live.unregister()
    bpy.types.TOPBAR_MT_file_export.remove(ui.menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(ui.menu_import)
    del bpy.types.Object.splat_rig
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
