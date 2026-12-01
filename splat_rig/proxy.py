# SPDX-License-Identifier: GPL-3.0-or-later
"""Proxy mesh for weight painting.

Splats are points without faces, so Blender's automatic weights and the
weight brush cannot work on them directly. The proxy is a closed mesh built
from the splat volume; weights painted on it are transferred to the splats.

The shape is a signed distance field of small spheres. Splats on surfaces are
flat discs, so each splat contributes its centre and four points along its
two large axes, with a radius from its thin axis: a sphere of the full splat
size would thicken the surface and close the gaps next to it. The radius is
at least the local point spacing, so sparse areas close up while dense areas
keep narrow gaps (e.g. arms close to the body) open. Faint splats are left
out; in captured scans they are mostly haze, often right in such gaps. So
are isolated floaters, splats with almost no neighbours.

Splats only cover the surface, so spheres alone give a hollow, lumpy shell;
where the shell has holes, inside and outside connect into a surface full of
tunnels, which auto-riggers cannot read as a body. The inside is therefore
filled first: everything a flood from outside cannot reach (on a coarse
voxel grid) gets filler spheres. A morphological opening (shrink, then
grow) then cuts thin bridges and stray bits, a closing (grow, then shrink)
fills small holes and tunnels, smoothing removes the lumps, and leftover
cavity surfaces are deleted, so the proxy is one clean outer surface.
"""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .export import quat_to_matrix, read_evaluated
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
FLOATER_SHARE = 0.03  # splats with fewer neighbours than this share of the median are floaters
CLOSING = 0.0015  # share of the object size; holes and tunnels up to twice this close
OPENING = 0.004  # share of the object size; bridges thinner than twice this are cut
FILL_CELL = 0.005  # share of the object size, voxel grid for filling the inside
FILL_SEAL = 2  # minimum cells the shell is thickened by, so the flood cannot leak through small holes
SMOOTHING = 6  # iterations of the SDF mean filter
ADAPTIVITY = 0.3  # Grid to Mesh: fewer faces in flat areas, keeps decimation fast


class EmptyProxyError(ValueError):
    pass


def default_radius(splat):
    return MAX_RADIUS * max(splat.dimensions)


def min_radius(splat):
    """Smallest usable radius: below it the spheres are finer than the voxels and thin parts vanish."""
    return MIN_RADIUS * max(splat.dimensions)


def neighbourhood_counts(positions, size):
    """Points in the 3x3x3 density cells around every point."""
    keys = np.floor(positions / (DENSITY_CELL * size)).astype(np.int64)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    lookup = {tuple(k): c for k, c in zip(unique.tolist(), counts.tolist())}
    total = np.zeros(len(unique), dtype=np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                shifted = unique + (dx, dy, dz)
                total += np.array([lookup.get(tuple(k), 0) for k in shifted.tolist()], dtype=np.int64)
    return total[inverse.ravel()]


def floaters(positions, size):
    """Isolated splats: far fewer neighbours than is typical for this splat."""
    counts = neighbourhood_counts(positions, size)
    return counts < FLOATER_SHARE * np.median(counts)


def disc_samples(positions, rotations, scales):
    """Points along each splat's two largest axes, so a flat splat stays flat.

    Returns positions (centre plus one sample each way along both large axes,
    at one standard deviation) and the matching thin-axis scale per point.
    """
    axes = quat_to_matrix(rotations) * scales[:, None, :]  # columns: scaled axes
    order = np.argsort(scales, axis=1)  # thin, middle, large
    pick = lambda k: np.take_along_axis(axes, order[:, None, k:k + 1].repeat(3, axis=1), axis=2)[:, :, 0]  # noqa: E731
    thin = np.take_along_axis(scales, order[:, :1], axis=1)[:, 0]
    middle, large = pick(1), pick(2)
    samples = [positions, positions + large, positions - large, positions + middle, positions - middle]
    return np.vstack(samples), np.tile(thin, len(samples))


def sphere_radii(positions, scales, size, max_radius):
    """Per point radius: splat size, at least the local spacing, clamped."""
    cell = DENSITY_CELL * size
    keys = np.floor(positions / cell).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    counts = counts[inverse.ravel()]
    # Points on a surface: n points in a cell of side c are about c / sqrt(n) apart.
    spacing = cell / np.sqrt(counts)
    # A point alone in its cell may be further from the next one: look at the 3x3x3 block.
    alone = counts == 1
    if alone.any():
        block = 3 * cell / np.sqrt(neighbourhood_counts(positions, size)[alone])
        spacing[alone] = np.maximum(spacing[alone], block)
    return np.clip(np.maximum(scales.max(axis=1), spacing), MIN_RADIUS * size, max_radius)


def _dilate(grid, cells):
    out = grid.copy()
    for axis in range(3):
        step = out.copy()
        for shift in range(1, cells + 1):
            step |= np.roll(out, shift, axis) | np.roll(out, -shift, axis)
        out = step
    return out


def interior_points(positions, radii, size):
    """Filler for the hollow inside: centers of voxels enclosed by the splat shell, and their radius."""
    cell = FILL_CELL * size
    # Thicken the shell like its spheres do, so the flood cannot leak through the gaps between them.
    seal = max(FILL_SEAL, int(np.ceil(np.median(radii) / cell)) + 1)
    pad = seal + 2
    origin = positions.min(axis=0) - pad * cell
    index = np.floor((positions - origin) / cell).astype(np.int64)
    shape = index.max(axis=0) + pad + 1
    shell = np.zeros(shape, dtype=bool)
    shell[index[:, 0], index[:, 1], index[:, 2]] = True
    shell = _dilate(shell, seal)

    outside = np.zeros(shape, dtype=bool)
    outside[0, :, :] = outside[-1, :, :] = outside[:, 0, :] = True
    outside[:, -1, :] = outside[:, :, 0] = outside[:, :, -1] = True
    outside &= ~shell
    free = ~shell
    while True:
        # Grow the outside by one cell in all six directions, but never into the shell.
        grown = outside.copy()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown[:, :, 1:] |= outside[:, :, :-1]
        grown[:, :, :-1] |= outside[:, :, 1:]
        grown &= free
        if np.array_equal(grown, outside):
            break
        outside = grown
    inside = np.argwhere(free & ~outside)
    # Reach back to the shell points, so no thin cavity stays between filler and shell.
    return origin + (inside + 0.5) * cell, (seal + 0.5) * cell


def _offset(b, grid, distance, voxel):
    """Grow (positive) or shrink (negative) an SDF grid.

    The SDF only exists in a narrow band around the surface, so larger
    distances are applied in steps of at most 1.5 voxels.
    """
    steps = max(1, int(np.ceil(abs(distance) / (1.5 * voxel))))
    for _ in range(steps):
        grid = b.node("GeometryNodeSDFGridOffset", {"Grid": grid, "Distance": distance / steps}).outputs[0]
    return grid


def _volume_mesh(context, splat, max_radius):
    data = read_evaluated(context, splat)
    size = max(splat.dimensions)
    keep = data.alpha >= MIN_ALPHA
    if keep.sum() < 0.05 * len(keep):
        keep[:] = True  # mostly faint splats: better keep all than lose the shape
    positions, scales, rotations = data.position[keep], data.scale[keep], data.rotation[keep]
    solid = ~floaters(positions, size)
    positions, scales, rotations = positions[solid], scales[solid], rotations[solid]
    positions, thin = disc_samples(positions, rotations, scales)
    scales = np.repeat(thin[:, None], 3, axis=1)
    radii = sphere_radii(positions, scales, size, max_radius)
    filler, filler_radius = interior_points(positions, radii, size)
    if len(filler):
        positions = np.vstack([positions, filler])
        radii = np.concatenate([radii, np.full(len(filler), filler_radius)])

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
    grid = b.node(
        "GeometryNodePointsToSDFGrid",
        {"Points": spheres, "Radius": b.node("GeometryNodeInputRadius").outputs[0], "Voxel Size": VOXEL * size},
    ).outputs[0]
    voxel = VOXEL * size
    if OPENING:
        # Opening: shrink, then grow back; thin bridges and stray bits disappear.
        grid = _offset(b, grid, -OPENING * size, voxel)
        grid = _offset(b, grid, OPENING * size, voxel)
    if CLOSING:
        # Closing: grow, then shrink back; small holes and tunnels fill up.
        grid = _offset(b, grid, CLOSING * size, voxel)
        grid = _offset(b, grid, -CLOSING * size, voxel)
    grid = b.node("GeometryNodeSDFGridMean", {"Grid": grid, "Width": 1, "Iterations": SMOOTHING}).outputs[0]
    mesh = b.node("GeometryNodeGridToMesh", {"Grid": grid, "Threshold": 0.0, "Adaptivity": ADAPTIVITY})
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


def _inside(points, tree):
    """Ray parity test: which points lie inside the closed surface in ``tree``."""
    direction = Vector((0.0123, 0.0371, 1.0)).normalized()  # skew, to avoid grazing edges
    result = []
    for point in points:
        origin, hits = Vector(point), 0
        while True:
            location, _, _, _ = tree.ray_cast(origin + direction * 1e-6, direction)
            if location is None:
                break
            hits += 1
            origin = location
        result.append(hits % 2 == 1)
    return result


def _remove_small_islands(mesh):
    """Delete floater islands and cavity surfaces inside the body; return the remaining island count."""
    labels = island_labels(mesh)
    ids, counts = np.unique(labels, return_counts=True)
    keep = set(ids[counts >= MIN_ISLAND_SHARE * len(labels)].tolist())
    main = ids[counts.argmax()]
    others = [i for i in keep if i != main]
    if others:
        co = [v.co.copy() for v in mesh.vertices]
        tree = BVHTree.FromPolygons(co, [list(f.vertices) for f in mesh.polygons if labels[f.vertices[0]] == main])
        probes = [co[int(np.argmax(labels == i))] for i in others]
        keep -= {i for i, inside in zip(others, _inside(probes, tree)) if inside}
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if labels[v.index] not in keep], context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    return len(keep)


def build_proxy(context, splat, radius=None):
    """Create a closed proxy mesh object for ``splat``.

    ``radius`` caps the sphere radius (default: 1% of the object size); it
    is raised to ``min_radius`` if smaller, the radius used is stored on the
    proxy. Returns (proxy_object, island_count). Several islands are fine (e.g. a
    hand held away from the body); a larger radius would merge them, but also
    glue limbs together, so the radius is never grown automatically.
    """
    radius = max(radius or default_radius(splat), min_radius(splat))
    mesh = _volume_mesh(context, splat, radius)
    if len(mesh.vertices) == 0:
        # E.g. a sparse scan: spheres of this size do not touch, so no volume is left after the cleanup.
        bpy.data.meshes.remove(mesh)
        raise EmptyProxyError("The proxy came out empty, the splats are too far apart for this Proxy Radius; "
                              "raise it")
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
        islands = _remove_small_islands(decimated)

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
