# SPDX-License-Identifier: GPL-3.0-or-later
"""Proxy mesh for weight painting.

Splats are points without faces, so Blender's automatic weights and the
weight brush cannot work on them directly. The proxy is a closed mesh built
from the splat volume; weights painted on it are transferred to the splats.
"""

import bmesh
import bpy
import numpy as np

from .nodeutil import Builder, new_geometry_tree, set_modifier_input

REST_ATTRIBUTE = "splat_rig_rest"
REST_MODIFIER = "SplatRig Rest"
MIN_ISLAND_SHARE = 0.01  # islands smaller than this share of vertices are floaters
TARGET_VERTICES = 5000


def default_radius(splat):
    return 0.01 * max(splat.dimensions)


def _volume_mesh(context, splat, radius, voxel_size):
    tree = new_geometry_tree("SplatRig Proxy Volume", [("Object", "NodeSocketObject")])
    b = Builder(tree)
    info = b.node("GeometryNodeObjectInfo", {"Object": b.group_in.outputs["Object"]}, transform_space="RELATIVE")
    # KIRI splats are mesh vertices; native splats are point cloud points.
    as_points = b.node("GeometryNodeMeshToPoints", {"Mesh": info.outputs["Geometry"]}).outputs[0]
    points = b.node("GeometryNodeJoinGeometry")
    b.link(info.outputs["Geometry"], points.inputs[0])
    b.link(as_points, points.inputs[0])
    volume = b.node(
        "GeometryNodePointsToVolume",
        {"Points": points.outputs[0], "Resolution Mode": "Size", "Voxel Size": voxel_size, "Radius": radius},
    )
    mesh = b.node("GeometryNodeVolumeToMesh", {"Volume": volume.outputs[0]})
    b.link(mesh.outputs[0], b.group_out.inputs["Geometry"])

    # Read the splat's original data: its own modifiers (e.g. KIRI render
    # instancing) would otherwise turn every splat into a little mesh.
    source = bpy.data.objects.new("SplatRig Proxy Source", splat.data)
    helper = bpy.data.objects.new("SplatRig Proxy Helper", bpy.data.meshes.new("SplatRig Proxy Helper"))
    for obj in (source, helper):
        context.scene.collection.objects.link(obj)
        obj.matrix_world = splat.matrix_world
    mod = helper.modifiers.new("Volume", "NODES")
    mod.node_group = tree
    set_modifier_input(mod, "Object", source)
    try:
        depsgraph = context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(helper.evaluated_get(depsgraph))
    finally:
        helper_mesh = helper.data
        bpy.data.objects.remove(helper)
        bpy.data.objects.remove(source)
        bpy.data.meshes.remove(helper_mesh)
        bpy.data.node_groups.remove(tree)


def island_labels(mesh):
    """Connected component label per vertex."""
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    labels = np.arange(len(mesh.vertices))
    while True:
        a, b = labels[edges[:, 0]], labels[edges[:, 1]]
        low = np.minimum(a, b)
        new = labels.copy()
        np.minimum.at(new, edges[:, 0], low)
        np.minimum.at(new, edges[:, 1], low)
        new = new[new]  # pointer jumping speeds up convergence
        if np.array_equal(new, labels):
            return labels
        labels = new


def _remove_small_islands(mesh):
    """Delete floater islands, return the number of remaining islands."""
    labels = island_labels(mesh)
    ids, counts = np.unique(labels, return_counts=True)
    keep = set(ids[counts >= MIN_ISLAND_SHARE * len(labels)].tolist())
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if labels[v.index] not in keep], context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    return len(keep)


def build_proxy(context, splat, radius=None):
    """Create a closed proxy mesh object for ``splat``.

    Returns (proxy_object, island_count). Several islands are fine (e.g. a
    hand held away from the body); a larger radius would merge them, but also
    glue limbs together, so the radius is never grown automatically.
    """
    radius = radius or default_radius(splat)
    mesh = _volume_mesh(context, splat, radius, radius / 3.0)
    islands = _remove_small_islands(mesh)

    mesh.name = f"{splat.name} Proxy"
    proxy = bpy.data.objects.new(mesh.name, mesh)
    for collection in splat.users_collection:
        collection.objects.link(proxy)
    proxy.matrix_world = splat.matrix_world

    if len(mesh.vertices) > TARGET_VERTICES:
        decimate = proxy.modifiers.new("Decimate", "DECIMATE")
        decimate.ratio = TARGET_VERTICES / len(mesh.vertices)
        depsgraph = context.evaluated_depsgraph_get()
        decimated = bpy.data.meshes.new_from_object(proxy.evaluated_get(depsgraph))
        proxy.modifiers.remove(decimate)
        proxy.data = decimated
        bpy.data.meshes.remove(mesh)
        decimated.name = proxy.name

    proxy.display_type = "WIRE"
    proxy.hide_render = True
    proxy["splat_rig_radius"] = radius
    return proxy, islands


def add_rest_modifier(proxy):
    """Store undeformed positions so the weight transfer can read the rest shape."""
    tree = bpy.data.node_groups.get(REST_MODIFIER)
    if tree is None:
        tree = new_geometry_tree(REST_MODIFIER)
        b = Builder(tree)
        position = b.node("GeometryNodeInputPosition").outputs[0]
        geo = b.store(b.group_in.outputs["Geometry"], REST_ATTRIBUTE, position, "FLOAT_VECTOR")
        b.link(geo, b.group_out.inputs["Geometry"])
    mod = proxy.modifiers.get(REST_MODIFIER) or proxy.modifiers.new(REST_MODIFIER, "NODES")
    mod.node_group = tree
    proxy.modifiers.move(list(proxy.modifiers).index(mod), 0)
    return mod


def deform_bones(armature):
    return [bone.name for bone in armature.data.bones if bone.use_deform]


def _segment_distances(points, heads, tails):
    """Distance from every point to every bone segment, shape (points, bones)."""
    seg = tails - heads
    rel = points[:, None, :] - heads[None]
    t = np.clip((rel * seg[None]).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-12)[None], 0.0, 1.0)
    closest = heads[None] + t[..., None] * seg[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1)


def assign_weights(context, proxy, armature):
    """Parent the proxy with automatic weights and fill vertices bone heat missed.

    Returns the number of vertices that needed the distance based fallback.
    """
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in context.selected_objects:
        obj.select_set(False)
    proxy.select_set(True)
    armature.select_set(True)
    context.view_layer.objects.active = armature
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    bones = deform_bones(armature)
    groups = {name: proxy.vertex_groups.get(name) or proxy.vertex_groups.new(name=name) for name in bones}
    n = len(proxy.data.vertices)
    total = np.zeros(n)
    index_to_bone = {g.index: name for name, g in groups.items()}
    for v in proxy.data.vertices:
        total[v.index] = sum(g.weight for g in v.groups if g.group in index_to_bone)
    missing = np.nonzero(total < 1e-6)[0]
    if len(missing) == 0:
        return 0

    to_world = proxy.matrix_world
    points = np.array([to_world @ proxy.data.vertices[i].co for i in missing])
    arm_world = armature.matrix_world
    heads = np.array([arm_world @ armature.data.bones[name].head_local for name in bones])
    tails = np.array([arm_world @ armature.data.bones[name].tail_local for name in bones])
    dist = _segment_distances(points, heads, tails)
    weights = 1.0 / np.maximum(dist, 1e-4) ** 4
    weights /= weights.sum(axis=1, keepdims=True)
    for j, name in enumerate(bones):
        group = groups[name]
        for i, w in zip(missing.tolist(), weights[:, j].tolist()):
            if w > 1e-3:
                group.add([i], w, "REPLACE")
    return len(missing)
