# SPDX-License-Identifier: GPL-3.0-or-later
"""Set up, update and remove a splat rig."""

import bmesh
import bpy

from . import autorig, frames, layouts, live, weight_view, weights
from . import proxy as proxy_mod
from .nodeutil import set_modifier_input
from .skinning import build_skinning_group, skin_group_name

SKIN_MODIFIER = "SplatRig Skin"
LEGACY_MODIFIERS = ("SplatRig Weights",)


def is_splat(obj):
    return layouts.detect(obj) is not None


def is_rigged(obj):
    return is_splat(obj) and SKIN_MODIFIER in obj.modifiers


LINKED_MESSAGE = "Linked splat: change its rig in the file it comes from"


def is_editable(splat):
    """False for a splat linked from another file, also through a library override.

    An override makes the objects local, but their data (points, proxy mesh,
    bone frames) stays linked and read only, so weights and the rig itself
    can only change in the source file. Posing and animation work anywhere.
    """
    settings = splat.splat_rig
    ids = [splat, splat.data, settings.proxy, settings.bone_frames]
    ids += [obj.data for obj in (settings.proxy, settings.bone_frames) if obj is not None]
    return all(item.is_editable for item in ids if item is not None)


def splat_of_proxy(obj):
    """The rigged splat whose proxy is ``obj``, or None."""
    if obj is None or obj.type != "MESH":
        return None
    return next((o for o in bpy.data.objects if is_splat(o) and o.splat_rig.proxy == obj), None)


def _skin_group(splat):
    """The skinning group fits any armature, so splats of the same kind share it."""
    layout, degree = layouts.detect(splat), layouts.sh_degree(splat)
    volume = splat.splat_rig.preserve_volume
    name = skin_group_name(layout, degree, volume)
    return bpy.data.node_groups.get(name) or build_skinning_group(name, layout, degree, volume)


def update_skin_group(splat):
    """Switch the skin modifier to the group matching the splat's settings, e.g. Preserve Volume."""
    mod = splat.modifiers.get(SKIN_MODIFIER)
    if mod is None:
        return
    settings = splat.splat_rig
    frames_obj = settings.bone_frames
    if frames_obj is not None and not frames.is_current(frames_obj) and settings.armature and is_editable(splat):
        # Rigged with an older add-on version: the current skin group needs the current bone frames.
        bones = proxy_mod.deform_bones(settings.armature)
        settings.bone_frames = frames.build_frames(splat, settings.armature, bones, existing=frames_obj)
        weights.compute_weights(splat)
    old = mod.node_group
    mod.node_group = _skin_group(splat)
    # Setting the input again also refreshes the dependencies of the node group.
    set_modifier_input(mod, "Bone Frames", splat.splat_rig.bone_frames)
    if old is not None and old != mod.node_group and old.users == 0:
        bpy.data.node_groups.remove(old)


def _move_to_top(splat, name):
    """The rig must run before other modifiers, e.g. KIRI's render or decimate modifiers."""
    current = list(splat.modifiers).index(splat.modifiers[name])
    if current != 0:
        splat.modifiers.move(current, 0)


def update_bones(context, splat):
    """Rebuild bone frames, proxy mapping and weights for the armature's current deform bones."""
    settings = splat.splat_rig
    bones = proxy_mod.deform_bones(settings.armature)
    settings.bone_frames = frames.build_frames(splat, settings.armature, bones, existing=settings.bone_frames)
    weights.compute_mapping(context, splat, settings.proxy)
    weights.compute_weights(splat)
    mod = splat.modifiers.get(SKIN_MODIFIER)
    if mod is not None:
        mod.node_group = _skin_group(splat)
        # Setting the input again also refreshes the dependencies of the node group.
        set_modifier_input(mod, "Bone Frames", settings.bone_frames)
    return bones


def _edited_reference_proxy(splat):
    """A copy of the auto-rig mesh if the user edited it, e.g. to cut a hand off the body."""
    reference = splat.splat_rig.autorig_reference
    if reference is None or not reference.get(autorig.EDITED):
        return None
    if reference.mode == "EDIT":
        reference.update_from_editmode()
    proxy = bpy.data.objects.new(f"{splat.name} Proxy", reference.data.copy())
    proxy.data.name = proxy.name
    # Deleting only faces leaves edges behind, which would stretch across the cut when posed.
    bm = bmesh.new()
    bm.from_mesh(proxy.data)
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context="VERTS")
    bm.to_mesh(proxy.data)
    bm.free()
    for collection in splat.users_collection:
        collection.objects.link(proxy)
    proxy.matrix_world = reference.matrix_world
    proxy.display_type = "WIRE"
    proxy.hide_render = True
    return proxy


def rig_splat(context, splat, armature, radius=0.0, proxy=None):
    """Create proxy, weights and the skin modifier. Returns a dict with info for reporting.

    ``proxy`` may be a mesh that already has skin weights for ``armature``,
    e.g. from an auto-rigger; it is then used instead of building one. Without
    it, a hand-edited auto-rig mesh is used as the proxy shape if there is one.
    """
    settings = splat.splat_rig
    settings.armature = armature

    islands = fallback = 0
    settings.proxy_owned = proxy is None
    if proxy is None:
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        proxy = _edited_reference_proxy(splat)
        if proxy is None:
            proxy, islands = proxy_mod.build_proxy(context, splat, radius=radius or None)
        proxy_mod.add_rest_modifier(proxy)
        fallback = proxy_mod.assign_weights(context, proxy, armature)
    else:
        proxy_mod.add_rest_modifier(proxy)
    settings.proxy = proxy

    world = splat.matrix_world.copy()
    splat.parent = armature
    splat.matrix_world = world

    if SKIN_MODIFIER not in splat.modifiers:
        splat.modifiers.new(SKIN_MODIFIER, "NODES")
    bones = update_bones(context, splat)
    _move_to_top(splat, SKIN_MODIFIER)

    # The proxy only matters while painting; Paint Weights shows it again.
    proxy.hide_set(True)
    for obj in context.selected_objects:
        obj.select_set(False)
    splat.select_set(True)
    context.view_layer.objects.active = splat
    return {"bones": len(bones), "islands": islands, "fallback_vertices": fallback,
            "proxy_vertices": len(proxy.data.vertices)}


def unrig(splat):
    """Remove modifier, proxy, bone frames, parenting and weight attributes."""
    settings = splat.splat_rig
    live.stop(splat)
    for name in (SKIN_MODIFIER, weight_view.VIEW_MODIFIER) + LEGACY_MODIFIERS:
        mod = splat.modifiers.get(name)
        if mod is not None:
            group = mod.node_group
            splat.modifiers.remove(mod)
            if group is not None and group.users == 0:
                bpy.data.node_groups.remove(group)
    weights.remove_attributes(splat)
    frames.remove_frames(settings.bone_frames)
    settings.bone_frames = None
    if settings.proxy is not None and settings.proxy_owned:
        mesh = settings.proxy.data
        bpy.data.objects.remove(settings.proxy)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    elif settings.proxy is not None:
        # A mesh from an auto-rigger belongs to the user: keep it, only undo our changes.
        rest = settings.proxy.modifiers.get(proxy_mod.REST_MODIFIER)
        if rest is not None:
            settings.proxy.modifiers.remove(rest)
        settings.proxy.hide_set(False)
    if splat.parent is not None and splat.parent == settings.armature:
        world = splat.matrix_world.copy()
        splat.parent = None
        splat.matrix_world = world
    settings.proxy = None
    settings.armature = None
