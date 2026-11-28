# SPDX-License-Identifier: GPL-3.0-or-later
"""Bone frames: a hidden helper mesh that carries each bone's skin matrix.

For every deform bone the mesh has four vertices (origin and the three unit
axis tips), fully weighted to that bone and deformed by an Armature modifier.
After deformation the origin holds the matrix translation and the tips minus
the origin hold its columns. The skinning node group reads the matrices from
there instead of using the Bone Info node: in Blender 5.3 that node does not
make the depsgraph wait for the pose, so splats sometimes kept an old pose.
The Armature modifier's dependency is reliable, and its math is exactly the
one splats are meant to follow.

The mesh is parented to the splat with an identity transform, so its local
space is the splat's local space.
"""

import bpy

VERTICES_PER_BONE = 4
UNIT_FRAME = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def frames_name(splat):
    return f"{splat.name} Bone Frames"


def build_frames(splat, armature, bones, existing=None):
    """Create or rebuild the bone frames object for ``splat``."""
    mesh = bpy.data.meshes.new(frames_name(splat))
    mesh.from_pydata([co for _ in bones for co in UNIT_FRAME], [], [])

    obj = existing
    if obj is None:
        obj = bpy.data.objects.new(frames_name(splat), mesh)
        for collection in splat.users_collection:
            collection.objects.link(obj)
    else:
        old = obj.data
        obj.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
        obj.vertex_groups.clear()

    for i, bone in enumerate(bones):
        group = obj.vertex_groups.new(name=bone)
        group.add(list(range(VERTICES_PER_BONE * i, VERTICES_PER_BONE * (i + 1))), 1.0, "REPLACE")

    mod = obj.modifiers.get("Armature") or obj.modifiers.new("Armature", "ARMATURE")
    mod.object = armature
    mod.use_vertex_groups = True
    mod.use_bone_envelopes = False

    obj.parent = splat
    obj.matrix_parent_inverse.identity()
    obj.matrix_basis.identity()
    obj.hide_render = True
    obj.hide_viewport = True
    obj.hide_select = True
    return obj


def remove_frames(obj):
    if obj is None:
        return
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def matrix_lookup(b, frames_geometry):
    """Return ``lookup(index_socket) -> matrix socket`` for per splat bone indices.

    Builds one point per bone whose matrix is assembled from that bone's four
    frame vertices; sampling it by index costs the same for any bone count.
    """
    point_count = b.node("GeometryNodeAttributeDomainSize", {"Geometry": frames_geometry}, component="MESH")
    bone_count = b.math("FLOOR", b.math("DIVIDE", point_count.outputs["Point Count"], VERTICES_PER_BONE))
    bone_points = b.node("GeometryNodePoints", {"Count": bone_count}).outputs[0]

    index = b.node("GeometryNodeInputIndex").outputs[0]
    first = b.math("MULTIPLY", index, VERTICES_PER_BONE)
    position = b.node("GeometryNodeInputPosition").outputs[0]
    points = []
    for k in range(VERTICES_PER_BONE):
        points.append(b.node(
            "GeometryNodeSampleIndex",
            {"Geometry": frames_geometry, "Value": position, "Index": b.math("ADD", first, k)},
            data_type="FLOAT_VECTOR", domain="POINT",
        ).outputs[0])
    combine = b.node("FunctionNodeCombineMatrix")
    columns = [b.vmath("SUBTRACT", tip, points[0]) for tip in points[1:]] + [points[0]]
    for j, column in enumerate(columns):
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": column})
        for row in range(3):
            b.set_input(combine, f"Column {j + 1} Row {row + 1}", sep.outputs[row])

    def lookup(bone_index):
        return b.node(
            "GeometryNodeSampleIndex",
            {"Geometry": bone_points, "Value": combine.outputs[0], "Index": bone_index},
            data_type="FLOAT4X4", domain="POINT",
        ).outputs[0]

    return lookup
