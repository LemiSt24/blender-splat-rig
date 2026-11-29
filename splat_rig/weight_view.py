# SPDX-License-Identifier: GPL-3.0-or-later
"""Show the weights of one bone directly on the splats while painting.

A Geometry Nodes modifier after the skin modifier replaces the splat colors
with Blender's weight colors (blue 0, green 0.5, red 1) for the bone given as
input, and clears the view dependent color, so it is visible which splats a
brush stroke really affects. Opacity, position and shape stay as they are.
"""

import bpy

from . import frames, layouts
from .nodeutil import Builder, new_geometry_tree, set_modifier_input
from .skinning import INFLUENCES, bone_attribute, weight_attribute

VIEW_MODIFIER = "SplatRig Weight View"
_shown = {}  # splat name -> bone index the view shows
SH_C0 = 0.28209479177387814  # DC color = 0.5 + SH_C0 * f_dc
KIRI_DC = ("f_dc_0", "f_dc_1", "f_dc_2")
# Blender's weight paint colors.
RAMP = ((0.0, (0.0, 0.0, 1.0)), (0.25, (0.0, 1.0, 1.0)), (0.5, (0.0, 1.0, 0.0)),
        (0.75, (1.0, 1.0, 0.0)), (1.0, (1.0, 0.0, 0.0)))


def view_group_name(layout, sh_degree):
    return f"SplatRig Weight View v2 ({layout.title()}, SH{sh_degree})"


def build_view_group(name, layout, sh_degree):
    # Splats store bone frame rows; a B-bone has one row per segment (frames.py).
    tree = new_geometry_tree(name, [("First Row", "NodeSocketInt"), ("Row Count", "NodeSocketInt")])
    b = Builder(tree)
    first = b.group_in.outputs["First Row"]
    end = b.math("ADD", first, b.group_in.outputs["Row Count"])

    weight = None
    for k in range(INFLUENCES):
        row = b.named_attribute(bone_attribute(k), "INT")
        inside = b.math("MULTIPLY", b.math("GREATER_THAN", row, b.math("SUBTRACT", first, 0.5)),
                        b.math("LESS_THAN", row, b.math("SUBTRACT", end, 0.5)))
        part = b.math("MULTIPLY", inside, b.named_attribute(weight_attribute(k), "FLOAT"))
        weight = part if weight is None else b.math("ADD", weight, part)

    ramp = b.node("ShaderNodeValToRGB", {"Fac": weight})
    elements = ramp.color_ramp.elements
    while len(elements) < len(RAMP):
        elements.new(0.5)
    for element, (position, color) in zip(elements, RAMP):
        element.position = position
        element.color = (*color, 1.0)
    # The DC term the splat renderers expect: f_dc = (color - 0.5) / SH_C0.
    dc = b.vmath("SCALE", b.vmath("SUBTRACT", ramp.outputs["Color"], (0.5, 0.5, 0.5)), scale=1.0 / SH_C0)

    geo = b.group_in.outputs["Geometry"]
    if layout == layouts.NATIVE:
        alpha = b.node("FunctionNodeSeparateColor", {"Color": b.named_attribute("radiance:base", "FLOAT_COLOR")})
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": dc})
        base = b.node("FunctionNodeCombineColor", {"Red": sep.outputs[0], "Green": sep.outputs[1],
                                                   "Blue": sep.outputs[2], "Alpha": alpha.outputs["Alpha"]})
        geo = b.store(geo, "radiance:base", base.outputs[0], "FLOAT_COLOR")
    else:
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": dc})
        for i, attribute in enumerate(KIRI_DC):
            geo = b.store(geo, attribute, sep.outputs[i], "FLOAT")
    if sh_degree:
        from .sh import COEFFICIENTS

        geo = layouts.write_sh(b, geo, layout, [(0.0, 0.0, 0.0)] * COEFFICIENTS[sh_degree], None)
    b.link(geo, b.group_out.inputs["Geometry"])
    return tree


def _group(splat):
    layout, degree = layouts.detect(splat), layouts.sh_degree(splat)
    name = view_group_name(layout, degree)
    return bpy.data.node_groups.get(name) or build_view_group(name, layout, degree)


def bone_index(splat):
    """Index of the proxy's active vertex group among the deform bones, or -1."""
    from .proxy import deform_bones

    settings = splat.splat_rig
    proxy, armature = settings.proxy, settings.armature
    if proxy is None or armature is None or proxy.vertex_groups.active is None:
        return -1
    bones = deform_bones(armature)
    name = proxy.vertex_groups.active.name
    return bones.index(name) if name in bones else -1


def show(splat):
    """Add the weight view after the skin modifier and point it at the active bone."""
    from .rig import SKIN_MODIFIER

    mod = splat.modifiers.get(VIEW_MODIFIER) or splat.modifiers.new(VIEW_MODIFIER, "NODES")
    mod.node_group = _group(splat)
    _shown.pop(splat.name, None)
    names = [m.name for m in splat.modifiers]
    target = names.index(SKIN_MODIFIER) + 1 if SKIN_MODIFIER in names else 0
    current = names.index(VIEW_MODIFIER)
    if current != target:
        splat.modifiers.move(current, target)
    update(splat)
    return mod


def update(splat):
    """Follow the proxy's active group; returns True if the shown bone changed."""
    mod = splat.modifiers.get(VIEW_MODIFIER)
    if mod is None:
        return False
    index = bone_index(splat)
    if _shown.get(splat.name) == index:
        return False
    _shown[splat.name] = index
    first, count = -1, 0
    if index >= 0:
        bone_frames = splat.splat_rig.bone_frames
        first, count = frames.bone_rows(bone_frames, index) if frames.is_current(bone_frames) else (index, 1)
    set_modifier_input(mod, "First Row", first)
    set_modifier_input(mod, "Row Count", count)
    return True


def hide(splat):
    _shown.pop(splat.name, None)
    mod = splat.modifiers.get(VIEW_MODIFIER)
    if mod is not None:
        splat.modifiers.remove(mod)
