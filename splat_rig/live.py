# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep splats in sync with their proxy, and show weights while painting.

A depsgraph handler notices changes to the proxy mesh of every rigged splat,
however they were made (weight brush, Weights menu, edit mode, Python), and
schedules a sync after a short delay, so a brush stroke with many updates
triggers only a few. A sync remaps the splats if the proxy's shape changed
and otherwise recomputes the splats on the changed part of the proxy.
While painting, the splats show the weights of the bone being painted
(weight_view.py); a timer follows the proxy's active group, which changes
without a depsgraph update.
"""

import bpy
from bpy.app.handlers import persistent

from . import weight_view, weights
from .proxy import deform_bones

DELAY = 0.15
FOLLOW_INTERVAL = 0.2
HISTORY = 8  # proxy weight states kept per splat, so a sync after undo can still be incremental
_painting = set()  # names of the splats whose proxy is weight painted
_pending = set()  # names of the splats whose proxy changed since their last sync
_history = {}  # splat name -> {weights fingerprint: dense proxy weights}
_overlay = {}  # 3D view space -> its weight paint opacity before Show Weights on Splats
_display = {}  # proxy name -> its display type before Show Weights on Splats


def start(splat):
    # Also remembers the current proxy weights, so the first stroke only updates what it touched.
    sync(splat)
    _painting.add(splat.name)
    set_show_weights(splat)
    if not bpy.app.timers.is_registered(_follow_active_group):
        bpy.app.timers.register(_follow_active_group, first_interval=FOLLOW_INTERVAL)


def stop(splat):
    _painting.discard(splat.name)
    _show_on_proxy(splat)


def set_show_weights(splat):
    """Apply the splat's Show Weights on Splats setting while painting."""
    if not is_painting(splat):
        return
    if splat.splat_rig.show_weights:
        _show_on_splat(splat)
    else:
        _show_on_proxy(splat)


def _view_spaces():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                yield area.spaces.active


def _show_on_splat(splat):
    # The proxy only shows as a wireframe to paint on, the splats show the colors.
    weight_view.show(splat)
    proxy = splat.splat_rig.proxy
    if proxy is not None and proxy.name not in _display:
        _display[proxy.name] = proxy.display_type
        proxy.display_type = "WIRE"
    for space in _view_spaces():
        if space not in _overlay:
            _overlay[space] = space.overlay.weight_paint_mode_opacity
            space.overlay.weight_paint_mode_opacity = 0.0


def _show_on_proxy(splat):
    weight_view.hide(splat)
    proxy = splat.splat_rig.proxy
    if proxy is not None and proxy.name in _display:
        proxy.display_type = _display.pop(proxy.name)
    if not any(bpy.data.objects.get(name) and bpy.data.objects[name].splat_rig.show_weights for name in _painting):
        for space, opacity in list(_overlay.items()):
            try:
                space.overlay.weight_paint_mode_opacity = opacity
            except ReferenceError:  # the view was closed meanwhile
                pass
        _overlay.clear()


def _follow_active_group():
    if not _painting:
        return None
    for name in list(_painting):
        splat = bpy.data.objects.get(name)
        proxy = splat.splat_rig.proxy if splat is not None else None
        if proxy is None or proxy.mode != "WEIGHT_PAINT":
            # Weight paint mode was left some other way than Done Painting (e.g. Ctrl+Tab).
            if splat is not None:
                flush()
                stop(splat)
            else:
                _painting.discard(name)
            continue
        weight_view.update(splat)
    return FOLLOW_INTERVAL if _painting else None


def is_painting(splat):
    return splat.name in _painting


def _remember(splat, dense, bones):
    states = _history.setdefault(splat.name, {})
    states[weights.weights_key(dense, bones)] = dense
    while len(states) > HISTORY:
        del states[next(iter(states))]


def sync(splat):
    """Bring the splat's mapping and weights up to date with its proxy, however the proxy was changed.

    If the proxy's vertices, faces or placement changed, every splat is
    mapped again. If only weights changed, the splats on the changed part of
    the proxy are recomputed, compared to the proxy weights the splat was
    last computed from; if those are unknown (e.g. right after loading a
    file), all splats are.
    """
    from .rig import is_editable, is_rigged

    settings = splat.splat_rig
    proxy = settings.proxy
    if proxy is None or settings.armature is None or not is_rigged(splat) or not is_editable(splat):
        return
    if proxy.mode == "EDIT":
        return  # edits reach the mesh when edit mode ends, which updates the proxy again
    bones = deform_bones(settings.armature)
    previous = None
    if splat.get(weights.SHAPE_KEY) != weights.shape_key(splat, proxy):
        weights.compute_mapping(bpy.context, splat, proxy)
    else:
        dense = weights.proxy_weights(proxy, bones)
        stored = splat.get(weights.WEIGHTS_KEY)
        if stored == weights.weights_key(dense, bones):
            _remember(splat, dense, bones)
            return
        previous = _history.get(splat.name, {}).get(stored)
    _remember(splat, weights.compute_weights(splat, previous=previous), bones)


def flush():
    """Sync all pending splats now (used by tests and when painting ends)."""
    for name in list(_pending):
        _pending.discard(name)
        splat = bpy.data.objects.get(name)
        if splat is not None:
            sync(splat)


def _run():
    flush()
    return None


@persistent
def _on_depsgraph_update(scene, depsgraph):
    meshes = {u.id.original for u in depsgraph.updates if isinstance(u.id, bpy.types.Mesh)}
    if not meshes:
        return
    for obj in bpy.data.objects:
        proxy = obj.splat_rig.proxy
        if proxy is not None and proxy.data in meshes:
            _pending.add(obj.name)
    if _pending and not bpy.app.timers.is_registered(_run):
        bpy.app.timers.register(_run, first_interval=DELAY)


def _painted_splat():
    """The rigged splat whose proxy is being weight painted right now, or None."""
    from .rig import is_rigged, splat_of_proxy

    proxy = bpy.context.view_layer.objects.active if bpy.context.view_layer else None
    if proxy is None or proxy.mode != "WEIGHT_PAINT":
        return None
    splat = splat_of_proxy(proxy)
    return splat if splat is not None and is_rigged(splat) else None


@persistent
def _on_undo(*_args):
    """Undo restores Blender's data but not this module's state: make them agree again.

    E.g. undoing Done Painting returns to weight paint mode without live
    updates, and undoing Paint Weights leaves the splat colored and the
    weight overlay hidden.
    """
    painted = _painted_splat()
    for obj in bpy.data.objects:
        if obj.type not in ("POINTCLOUD", "MESH") or obj == painted:
            continue
        if is_painting(obj) or weight_view.VIEW_MODIFIER in obj.modifiers:
            stop(obj)
    if painted is not None:
        _painting.discard(painted.name)
        start(painted)


@persistent
def _on_load(*_args):
    _painting.clear()
    _pending.clear()
    _history.clear()
    _overlay.clear()
    _display.clear()


def register():
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    bpy.app.handlers.load_post.append(_on_load)
    bpy.app.handlers.undo_post.append(_on_undo)
    bpy.app.handlers.redo_post.append(_on_undo)


def unregister():
    for handlers, func in ((bpy.app.handlers.depsgraph_update_post, _on_depsgraph_update),
                           (bpy.app.handlers.load_post, _on_load),
                           (bpy.app.handlers.undo_post, _on_undo),
                           (bpy.app.handlers.redo_post, _on_undo)):
        if func in handlers:
            handlers.remove(func)
    _on_load()
