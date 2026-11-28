# SPDX-License-Identifier: GPL-3.0-or-later
"""Round trip through an external auto-rigger such as Mixamo.

1. Export a closed, upright mesh of the splat (the reference mesh).
2. The auto-rigger returns an armature and that mesh with skin weights.
3. The result is aligned to the splat (scale, position and turn around the
   vertical axis may differ) and its weighted mesh becomes the proxy.
"""

import math

import bpy
import numpy as np
from mathutils import Matrix, kdtree

from . import proxy as proxy_mod

ALIGN_SAMPLES = 3000
ICP_ITERATIONS = 12


def reference_name(splat):
    return f"{splat.name} Auto-Rig Mesh"


def build_reference(context, splat, radius=0.0):
    """Closed mesh of the splat in world space, the input for an auto-rigger."""
    old = splat.splat_rig.autorig_reference
    if old is not None:
        mesh = old.data
        bpy.data.objects.remove(old)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    obj, _ = proxy_mod.build_proxy(context, splat, radius=radius or None)
    obj.data.transform(obj.matrix_world)
    obj.matrix_world = Matrix.Identity(4)
    obj.name = obj.data.name = reference_name(splat)
    obj.display_type = "TEXTURED"
    splat.splat_rig.autorig_reference = obj
    return obj


FACING_TURN = {"-Y": 0.0, "+X": -90.0, "+Y": 180.0, "-X": 90.0}  # degrees around Z to face -Y


def export_reference(context, obj, path, facing="-Y"):
    """Write the reference mesh as FBX or OBJ, depending on the file extension.

    ``facing`` is where the character looks in Blender; the file is turned so
    it looks along -Y (Blender's front view), which auto-riggers expect.
    """
    turn = Matrix.Rotation(math.radians(FACING_TURN[facing]), 4, "Z")
    obj.data.transform(turn)
    selected = list(context.selected_objects)
    active = context.view_layer.objects.active
    hidden = obj.hide_get()
    obj.hide_set(False)
    for other in selected:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    try:
        if path.lower().endswith(".obj"):
            bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, export_materials=False,
                                  export_uv=False, export_normals=True)
        else:
            bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"MESH"},
                                     bake_anim=False, add_leaf_bones=False)
    finally:
        obj.data.transform(turn.inverted())
        obj.select_set(False)
        obj.hide_set(hidden)
        for other in selected:
            other.select_set(True)
        context.view_layer.objects.active = active


def skinned_mesh(armature):
    """The mesh an auto-rigger delivered with ``armature``: deformed by it and with vertex groups."""
    bones = {b.name for b in armature.data.bones}
    candidates = [
        obj for obj in bpy.data.objects
        if obj.type == "MESH"
        and any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers)
        and any(g.name in bones for g in obj.vertex_groups)
    ]
    return max(candidates, key=lambda o: len(o.data.vertices), default=None)


def world_vertices(obj):
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _subsample(points, count, seed=0):
    if len(points) <= count:
        return points
    return points[np.random.default_rng(seed).choice(len(points), count, replace=False)]


def _similarity(source, target):
    """Umeyama: scale s, rotation r, translation t minimizing |s r source + t - target|."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    xs, xt = source - mu_s, target - mu_t
    u, d, vt = np.linalg.svd(xt.T @ xs / len(source))
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ sign @ vt
    s = np.trace(np.diag(d) @ sign) / max((xs ** 2).sum() / len(source), 1e-12)
    return s, r, mu_t - s * r @ mu_s


def _matrix(s, r, t):
    m = np.eye(4)
    m[:3, :3] = s * r
    m[:3, 3] = t
    return m


def _height(points):
    return max(float(np.ptp(points[:, 2])), 1e-9)


def align(source_points, target_points):
    """4x4 similarity mapping ``source_points`` onto ``target_points`` and the mean remaining distance.

    Both are expected to be upright (Z up); the turn around Z, scale and
    position are found by trying four turns and refining with ICP.
    """
    source = _subsample(source_points, ALIGN_SAMPLES)
    target = _subsample(target_points, ALIGN_SAMPLES * 4, seed=1)
    tree = kdtree.KDTree(len(target))
    for i, co in enumerate(target):
        tree.insert(co, i)
    tree.balance()

    def nearest(points):
        found = [tree.find(p) for p in points]
        return np.array([f[0] for f in found]), np.array([f[2] for f in found])

    scale = _height(target) / _height(source)
    best = None
    for quarter in range(4):
        # Start: same height, same center, turned by a quarter turn around Z.
        turn = np.array(Matrix.Rotation(quarter * math.pi / 2, 3, "Z"))
        total = _matrix(1.0, np.eye(3), target.mean(0)) @ _matrix(scale, turn, np.zeros(3)) \
            @ _matrix(1.0, np.eye(3), -source.mean(0))
        current = source @ total[:3, :3].T + total[:3, 3]
        for _ in range(ICP_ITERATIONS):
            matched, _ = nearest(current)
            step = _matrix(*_similarity(current, matched))
            total = step @ total
            current = current @ step[:3, :3].T + step[:3, 3]
        _, distance = nearest(current)
        error = float(np.mean(distance))
        if best is None or error < best[1]:
            best = (total, error)
    return Matrix(best[0].tolist()), best[1]


def align_result(context, splat, armature):
    """Move the auto-rig result (armature and its mesh) onto the splat. Returns (mesh, error, size)."""
    mesh = skinned_mesh(armature)
    if mesh is None:
        raise ValueError(f"{armature.name} has no mesh with skin weights")
    reference = splat.splat_rig.autorig_reference
    if reference is not None:
        target = world_vertices(reference)
    else:
        target = world_vertices(build_reference(context, splat))
    matrix, error = align(world_vertices(mesh), target)
    armature.matrix_world = matrix @ armature.matrix_world
    if mesh.parent != armature:
        mesh.matrix_world = matrix @ mesh.matrix_world
    context.view_layer.update()
    return mesh, error, float(np.ptp(target[:, 2]))


def armatures_with_action(exclude=None):
    return [o for o in bpy.data.objects
            if o.type == "ARMATURE" and o != exclude and o.animation_data and o.animation_data.action]


def apply_animation(context, source, target, remove_source=True):
    """Give ``target`` the action of ``source`` (same bone names, e.g. two Mixamo downloads)."""
    action = source.animation_data.action
    if target.animation_data is None:
        target.animation_data_create()
    target.animation_data.action = action
    slots = getattr(action, "slots", None)
    if slots and getattr(target.animation_data, "action_slot", None) is None:
        target.animation_data.action_slot = slots[0]
    start, end = action.frame_range
    context.scene.frame_start, context.scene.frame_end = int(start), int(end)
    if remove_source:
        for obj in [source] + [c for c in source.children_recursive]:
            data = obj.data
            bpy.data.objects.remove(obj)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Armature):
                    bpy.data.armatures.remove(data)
    return action
