# SPDX-License-Identifier: GPL-3.0-or-later
"""Undo and redo through rigging and weight painting, in a real Blender window.

Undo needs a window, so this is not part of the test suite. Run it with
    blender --factory-startup --python tools/check_undo.py -- [native|kiri]
It prints the state after every step and quits; every state should match
the step (e.g. no weight colors on the splat outside weight paint mode).
"""

import math
import pathlib
import sys
import traceback

import bpy
import numpy as np

R = str(pathlib.Path(__file__).resolve().parents[1])
sys.path[:0] = [R, R + '/tests', R + '/tools']
import splat_rig; splat_rig.register()
import helpers
from splat_rig import rig, live, weight_view, layouts
def say(*a): print(*a, flush=True)
def ctx():
    win=bpy.context.window_manager.windows[0]
    area=next(a for a in win.screen.areas if a.type=='VIEW_3D'); region=next(r for r in area.regions if r.type=='WINDOW')
    return dict(window=win, area=area, region=region)
def op(name, *args, **kw):
    with bpy.context.temp_override(**ctx()):
        return getattr(bpy.ops.splat_rig, name)('EXEC_DEFAULT', True, *args, **kw)
def undo(n=1):
    with bpy.context.temp_override(**ctx()):
        for _ in range(n): bpy.ops.ed.undo()
def redo():
    with bpy.context.temp_override(**ctx()): bpy.ops.ed.redo()
def splat(): return bpy.data.objects.get(NAME)
def tip():
    s=splat(); d=s.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    return np.round(helpers.read(d,"position",3)[-1],3)
def state(label):
    s=splat(); arm=bpy.data.objects.get("Arm")
    space=ctx()['area'].spaces.active
    helpers.pose_bend(arm, 90); bpy.context.view_layer.update()
    t=tip(); helpers.pose_bend(arm, 0); bpy.context.view_layer.update()
    say(f"STATE {label}: mode {bpy.context.mode}, rigged {rig.is_rigged(s)}, modifiers {[m.name for m in s.modifiers]}, "
        f"objects {sorted(o.name for o in bpy.data.objects)}, painting {live.is_painting(s)}, "
        f"overlay opacity {space.overlay.weight_paint_mode_opacity}, posed tip {t.tolist()}, "
        f"mean lower weight {(helpers.weight_of(s.data,1).mean() if 'splat_rig_bone_0' in s.data.attributes else -1):.3f}" + (f", rest weight of splat 0 shown red {colour0()}" if weight_view.VIEW_MODIFIER in s.modifiers else ""))
def colour0():
    s=splat(); d=s.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    if "radiance:base" not in d.attributes:
        return round(float(0.5+0.2820948*helpers.read(d,"f_dc_0")[0]),2)
    a=d.attributes["radiance:base"]; v=np.empty(len(a.data)*4,np.float32); a.data.foreach_get("color" if a.data_type=="FLOAT_COLOR" else "vector",v)
    return round(float(0.5+0.2820948*v[0]),2)
def push(msg):
    with bpy.context.temp_override(**ctx()): bpy.ops.ed.undo_push(message=msg)
def steps():
    global NAME
    bpy.context.preferences.edit.undo_steps=64
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    s=helpers.make_row(layouts.NATIVE if sys.argv[-1]=='native' else layouts.KIRI); NAME=s.name
    arm=helpers.make_two_bone_armature(); s.splat_rig.armature=arm
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active=s; s.select_set(True)
    push("setup"); yield 0.5
    state("start")
    # 1 rig, undo, redo
    say("OP rig", op("rig")); yield 0.5; state("after rig")
    undo(); yield 0.5; state("rig undone")
    redo(); yield 0.5; state("rig redone")
    # 2 paint: enter, change weights, undo inside paint mode, then undo the mode switch
    bpy.context.view_layer.objects.active=splat()
    say("OP edit_weights", op("edit_weights")); yield 0.8; state("painting")
    p=splat().splat_rig.proxy
    everything=list(range(len(p.data.vertices)))
    with bpy.context.temp_override(**ctx()):
        p.vertex_groups["upper"].remove(everything); p.vertex_groups["lower"].add(everything,1.0,'REPLACE'); p.data.update()
        bpy.ops.ed.undo_push(message="stroke")
    yield 0.8; live.flush(); state("after stroke (all lower)")
    # paint a second stroke after undoing the finish: it must still reach the splat
    undo(); yield 0.8; live.flush(); state("stroke undone")
    undo(); yield 0.8; state("paint mode undone")
    # 3 paint again and finish, then undo finish
    bpy.context.view_layer.objects.active=splat()
    say("OP edit_weights", op("edit_weights")); yield 0.8
    with bpy.context.temp_override(**ctx(), active_object=splat().splat_rig.proxy):
        say("OP finish", bpy.ops.splat_rig.finish_weights('EXEC_DEFAULT', True))
    yield 0.8; state("finished painting")
    undo(); yield 0.8; state("finish undone")
    p=splat().splat_rig.proxy
    with bpy.context.temp_override(**ctx()):
        p.vertex_groups["upper"].remove(list(range(len(p.data.vertices)))); p.vertex_groups["lower"].add(list(range(len(p.data.vertices))),1.0,'REPLACE'); p.data.update()
        bpy.ops.ed.undo_push(message="stroke 2")
    yield 0.8; live.flush(); state("stroke after finish undone (all lower)")
    with bpy.context.temp_override(**ctx()):
        if bpy.context.mode!='OBJECT': bpy.ops.object.mode_set(mode='OBJECT')   # like Ctrl+Tab, without Done Painting
    yield 0.8; state("left paint mode without Done Painting")
    # 4 update bones, preserve volume, remove rig with undo
    bpy.context.view_layer.objects.active=splat(); push("before update")
    say("OP update_bones", op("update_bones")); yield 0.5; undo(); yield 0.5; state("update bones undone")
    splat().splat_rig.preserve_volume=True; push("volume on"); yield 0.5; state("volume on")
    undo(); yield 0.5; state("volume undone")
    bpy.context.view_layer.objects.active=splat()
    say("OP unrig", op("unrig")); yield 0.5; state("removed")
    undo(); yield 0.5; state("remove undone")
    bpy.ops.wm.quit_blender()
gen=steps()
def tick():
    try: return next(gen)
    except StopIteration: return None
    except Exception:
        say(traceback.format_exc()); bpy.ops.wm.quit_blender(); return None
bpy.app.timers.register(tick, first_interval=2.0)
