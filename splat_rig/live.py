# SPDX-License-Identifier: GPL-3.0-or-later
"""Update splat weights while the proxy is weight painted.

A depsgraph handler notices changes to the proxy of every splat in painting
mode and schedules a recompute after a short delay, so a brush stroke with
many updates triggers only a few recomputes. While painting, the splats show
the weights of the bone being painted (weight_view.py); a timer follows the
proxy's active group, which changes without a depsgraph update.
"""

import bpy
from bpy.app.handlers import persistent

from . import weight_view, weights
from .proxy import deform_bones

DELAY = 0.15
FOLLOW_INTERVAL = 0.2
_painting = {}  # splat name -> proxy weights of the last update (or None)
_pending = set()
_overlay = {}  # 3D view space -> its weight paint opacity before Show Weights on Splats
_display = {}  # proxy name -> its display type before Show Weights on Splats


def start(splat):
    # Remember the current proxy weights, so the first stroke only updates what it touched.
    settings = splat.splat_rig
    _painting[splat.name] = weights.proxy_weights(settings.proxy, deform_bones(settings.armature))
    set_show_weights(splat)
    if not bpy.app.timers.is_registered(_follow_active_group):
        bpy.app.timers.register(_follow_active_group, first_interval=FOLLOW_INTERVAL)


def stop(splat):
    _painting.pop(splat.name, None)
    _pending.discard(splat.name)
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
                _painting.pop(name, None)
            continue
        weight_view.update(splat)
    return FOLLOW_INTERVAL if _painting else None


def is_painting(splat):
    return splat.name in _painting


def flush():
    """Recompute all pending splats now (used by tests and when painting ends)."""
    for name in list(_pending):
        _pending.discard(name)
        splat = bpy.data.objects.get(name)
        if name in _painting and splat is not None and splat.splat_rig.proxy is not None:
            _painting[name] = weights.compute_weights(splat, previous=_painting[name])


def _run():
    flush()
    return None


@persistent
def _on_depsgraph_update(scene, depsgraph):
    if not _painting:
        return
    changed = {u.id.original for u in depsgraph.updates if u.is_updated_geometry}
    for name in list(_painting):
        splat = bpy.data.objects.get(name)
        proxy = splat.splat_rig.proxy if splat is not None else None
        if proxy is None:
            _painting.pop(name, None)
            continue
        if (proxy in changed or proxy.data in changed) and name not in _pending:
            _pending.add(name)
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
        _pending.discard(painted.name)
        _painting.pop(painted.name, None)
        start(painted)


@persistent
def _on_load(*_args):
    _painting.clear()
    _pending.clear()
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
