# SPDX-License-Identifier: GPL-3.0-or-later
"""Set up, update and remove a splat rig."""

import bpy
import numpy as np

from . import layouts
from . import proxy as proxy_mod
from .nodeutil import set_modifier_input
from .skinning import WEIGHT_PREFIX, build_skinning_group
from .transfer import build_transfer_group

WEIGHTS_MODIFIER = "SplatRig Weights"
SKIN_MODIFIER = "SplatRig Skin"


def is_splat(obj):
    return layouts.detect(obj) is not None


def is_rigged(obj):
    return is_splat(obj) and SKIN_MODIFIER in obj.modifiers


def _group_names(armature, layout):
    suffix = "" if layout == layouts.NATIVE else f", {layout.title()}"
    return f"SplatRig Weights ({armature.name})", f"SplatRig Skin ({armature.name}{suffix})"


def _move_to_top(splat, names):
    """Our modifiers must run before others, e.g. KIRI's render or decimate modifiers."""
    for index, name in enumerate(names):
        current = list(splat.modifiers).index(splat.modifiers[name])
        if current != index:
            splat.modifiers.move(current, index)


def update_bones(splat):
    """Rebuild the node groups for the armature's current deform bones."""
    settings = splat.splat_rig
    layout = layouts.detect(splat)
    bones = proxy_mod.deform_bones(settings.armature)
    weights_name, skin_name = _group_names(settings.armature, layout)
    build_transfer_group(weights_name, bones)
    build_skinning_group(skin_name, bones, layout)
    for mod_name, input_name, value in (
        (WEIGHTS_MODIFIER, "Proxy", settings.proxy),
        (SKIN_MODIFIER, "Armature", settings.armature),
        (SKIN_MODIFIER, "Pose Source", settings.proxy),
    ):
        mod = splat.modifiers.get(mod_name)
        if mod is not None:
            set_modifier_input(mod, input_name, value)
    return bones


def rig_splat(context, splat, armature, radius=0.0):
    """Create proxy, weights and modifiers. Returns a dict with info for reporting."""
    settings = splat.splat_rig
    settings.armature = armature

    proxy, islands = proxy_mod.build_proxy(context, splat, radius=radius or None)
    proxy_mod.add_rest_modifier(proxy)
    fallback = proxy_mod.assign_weights(context, proxy, armature)
    settings.proxy = proxy

    world = splat.matrix_world.copy()
    splat.parent = armature
    splat.matrix_world = world

    bones = update_bones(splat)
    weights_name, skin_name = _group_names(armature, layouts.detect(splat))
    weights_mod = splat.modifiers.get(WEIGHTS_MODIFIER) or splat.modifiers.new(WEIGHTS_MODIFIER, "NODES")
    weights_mod.node_group = bpy.data.node_groups[weights_name]
    set_modifier_input(weights_mod, "Proxy", proxy)
    skin_mod = splat.modifiers.get(SKIN_MODIFIER) or splat.modifiers.new(SKIN_MODIFIER, "NODES")
    skin_mod.node_group = bpy.data.node_groups[skin_name]
    set_modifier_input(skin_mod, "Armature", armature)
    set_modifier_input(skin_mod, "Pose Source", proxy)
    _move_to_top(splat, (WEIGHTS_MODIFIER, SKIN_MODIFIER))

    # Posing is much faster with stored weights; painting switches the live transfer on.
    bake_weights(context, splat)

    for obj in context.selected_objects:
        obj.select_set(False)
    splat.select_set(True)
    context.view_layer.objects.active = splat
    return {"bones": len(bones), "islands": islands, "fallback_vertices": fallback,
            "proxy_vertices": len(proxy.data.vertices)}


def bake_weights(context, splat):
    """Store the transferred weights on the splat and switch off the live transfer."""
    # Evaluate only the weight transfer; other modifiers (skinning, KIRI's
    # render instancing) would change or replace the points.
    weights_mod = splat.modifiers[WEIGHTS_MODIFIER]
    others = [m for m in splat.modifiers if m != weights_mod and m.show_viewport]
    weights_mod.show_viewport = True
    for mod in others:
        mod.show_viewport = False
    try:
        evaluated = splat.evaluated_get(context.evaluated_depsgraph_get()).data
        baked = {}
        for attr in evaluated.attributes:
            if attr.name.startswith(WEIGHT_PREFIX):
                values = np.empty(len(attr.data), dtype=np.float32)
                attr.data.foreach_get("value", values)
                baked[attr.name] = values
    finally:
        for mod in others:
            mod.show_viewport = True
    for name, values in baked.items():
        attr = splat.data.attributes.get(name) or splat.data.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", values)
    set_live_weights(splat, False)
    return len(baked)


def set_live_weights(splat, live):
    mod = splat.modifiers[WEIGHTS_MODIFIER]
    mod.show_viewport = mod.show_render = live


def unrig(splat):
    """Remove modifiers, proxy, parenting and weight attributes."""
    settings = splat.splat_rig
    for name in (WEIGHTS_MODIFIER, SKIN_MODIFIER):
        mod = splat.modifiers.get(name)
        if mod is not None:
            splat.modifiers.remove(mod)
    for attr in [a.name for a in splat.data.attributes if a.name.startswith(WEIGHT_PREFIX)]:
        splat.data.attributes.remove(splat.data.attributes[attr])
    if settings.proxy is not None:
        mesh = settings.proxy.data
        bpy.data.objects.remove(settings.proxy)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    if splat.parent is not None and splat.parent == settings.armature:
        world = splat.matrix_world.copy()
        splat.parent = None
        splat.matrix_world = world
    settings.proxy = None
    settings.armature = None
