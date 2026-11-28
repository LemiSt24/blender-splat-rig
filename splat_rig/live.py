# SPDX-License-Identifier: GPL-3.0-or-later
"""Update splat weights while the proxy is weight painted.

A depsgraph handler notices changes to the proxy of every splat in painting
mode and schedules a recompute after a short delay, so a brush stroke with
many updates triggers only a few recomputes.
"""

import bpy
from bpy.app.handlers import persistent

from . import weights
from .proxy import deform_bones

DELAY = 0.15
_painting = {}  # splat name -> proxy weights of the last update (or None)
_pending = set()


def start(splat):
    # Remember the current proxy weights, so the first stroke only updates what it touched.
    settings = splat.splat_rig
    _painting[splat.name] = weights.proxy_weights(settings.proxy, deform_bones(settings.armature))


def stop(splat):
    _painting.pop(splat.name, None)
    _pending.discard(splat.name)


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


@persistent
def _on_load(*_args):
    _painting.clear()
    _pending.clear()


def register():
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    bpy.app.handlers.load_post.append(_on_load)


def unregister():
    for handlers, func in ((bpy.app.handlers.depsgraph_update_post, _on_depsgraph_update),
                           (bpy.app.handlers.load_post, _on_load)):
        if func in handlers:
            handlers.remove(func)
    _on_load()
