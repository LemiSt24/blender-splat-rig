# SPDX-License-Identifier: GPL-3.0-or-later
"""Proxy mesh for weight painting.

Splats are points without faces, so Blender's automatic weights and the
weight brush cannot work on them directly. The proxy is a closed mesh built
from the splat volume; weights painted on it are transferred to the splats.

The volume is a union of spheres, one per splat, with an adaptive radius:
the splat's own size, but at least the local point spacing, so sparse areas
close up while dense areas keep narrow gaps (e.g. arms close to the body)
open. Faint splats are left out; in captured scans they are mostly haze,
often right in such gaps.
"""

import bmesh
import bpy
import numpy as np

from .export import read_evaluated
from .nodeutil import Builder, new_geometry_tree, set_modifier_input

REST_ATTRIBUTE = "splat_rig_rest"
REST_MODIFIER = "SplatRig Rest"
MIN_ISLAND_SHARE = 0.01  # islands smaller than this share of vertices are floaters
TARGET_VERTICES = 10000
MIN_ALPHA = 0.15  # fainter splats are left out of the volume
MAX_RADIUS = 0.01  # share of the object size
MIN_RADIUS = 0.002
VOXEL = 0.002
DENSITY_CELL = 0.01
ADAPTIVITY = 0.3  # Volume to Mesh: fewer faces in flat areas, keeps decimation fast


def default_radius(splat):
    return MAX_RADIUS * max(splat.dimensions)


def sphere_radii(positions, scales, size, max_radius):
    """Per point radius: splat size, at least the local spacing, clamped."""
    cell = DENSITY_CELL * size
    keys = np.floor(positions / cell).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    # Points on a surface: n points in a cell of side c are about c / sqrt(n) apart.
    spacing = cell / np.sqrt(counts[inverse.ravel()])
    return np.clip(np.maximum(scales.max(axis=1), spacing), MIN_RADIUS * size, max_radius)


def _volume_mesh(context, splat, max_radius):
    data = read_evaluated(context, splat)
    size = max(splat.dimensions)
    keep = data.alpha >= MIN_ALPHA
    if keep.sum() < 0.05 * len(keep):
        keep[:] = True  # mostly faint splats: better keep all than lose the shape
    positions = data.position[keep]
    radii = sphere_radii(positions, data.scale[keep], size, max_radius)

    points = bpy.data.meshes.new("SplatRig Proxy Points")
    points.vertices.add(len(positions))
    points.vertices.foreach_set("co", positions.astype(np.float32).ravel())
    points.attributes.new("proxy_radius", "FLOAT", "POINT").data.foreach_set("value", radii.astype(np.float32))

    tree = new_geometry_tree("SplatRig Proxy Volume", [("Object", "NodeSocketObject")])
    b = Builder(tree)
    info = b.node("GeometryNodeObjectInfo", {"Object": b.group_in.outputs["Object"]}, transform_space="RELATIVE")
    spheres = b.node(
        "GeometryNodeMeshToPoints",
        {"Mesh": info.outputs["Geometry"], "Radius": b.named_attribute("proxy_radius", "FLOAT")},
    ).outputs[0]
    volume = b.node(
        "GeometryNodePointsToVolume",
        {"Points": spheres, "Resolution Mode": "Size", "Voxel Size": VOXEL * size,
         "Radius": b.node("GeometryNodeInputRadius").outputs[0]},
    )
    mesh = b.node("GeometryNodeVolumeToMesh", {"Volume": volume.outputs[0], "Adaptivity": ADAPTIVITY})
    b.link(mesh.outputs[0], b.group_out.inputs["Geometry"])

    source = bpy.data.objects.new("SplatRig Proxy Points", points)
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
        bpy.data.meshes.remove(points)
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

    ``radius`` caps the sphere radius (default: 1% of the object size).
    Returns (proxy_object, island_count). Several islands are fine (e.g. a
    hand held away from the body); a larger radius would merge them, but also
    glue limbs together, so the radius is never grown automatically.
    """
    radius = radius or default_radius(splat)
    mesh = _volume_mesh(context, splat, radius)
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
    """Store undeformed positions so the splat mapping can read the rest shape."""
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
