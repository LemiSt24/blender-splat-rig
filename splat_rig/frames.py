# SPDX-License-Identifier: GPL-3.0-or-later
"""Bone frames: a hidden helper mesh that carries each bone's skin matrix.

Every row of the table is a small frame of four vertices (origin o and the
tips o + e x, o + e y, o + e z), fully weighted to one bone and deformed by
an Armature modifier. After deformation the tips minus the origin, divided
by e, are the matrix columns J, and the deformed origin d gives the
translation d - J o. The skinning node group reads the matrices from there
instead of using the Bone Info node: in Blender 5.3 that node does not make
the depsgraph wait for the pose, so splats sometimes kept an old pose. The
Armature modifier's dependency is reliable, and its math is exactly the one
splats are meant to follow.

A plain bone deforms everything with one matrix, so it needs one row. A
B-bone (bbone_segments > 1, e.g. Rigify's DEF bones) bends and twists along
its length: it gets ROWS_PER_SEGMENT rows per segment, evenly along the
bone, and each splat uses the row it lies next to (see segment_rows). A row
measures the local deformation around its center, so the error grows with
the square of the distance to it; several rows per segment keep it small.
Splats store row indices, not bones.

The mesh is parented to the splat with an identity transform, so its local
space is the splat's local space. The attribute REST_ATTRIBUTE holds each
row's rest matrix in that space (origin o, then the bone's three axes),
which dual quaternion skinning needs to scale around the bone like Blender.
"""

import bpy
import numpy as np

VERTICES_PER_BONE = 4  # per row
ROWS_PER_SEGMENT = 4
REST_ATTRIBUTE = "splat_rig_rest"
SIZE_ATTRIBUTE = "splat_rig_frame_size"
ROWS = "splat_rig_rows"  # custom property: per bone first row, row count, head and tail
VERSION = "splat_rig_frames_version"
CURRENT_VERSION = 2  # 1: one frame per bone at the origin, without rows


def frames_name(splat):
    return f"{splat.name} Bone Frames"


def _rows(splat, armature, bones):
    """(bone index, origin, size, rest matrix) per row, and per bone (first row, count, head, tail)."""
    to_splat = splat.matrix_world.inverted() @ armature.matrix_world
    rows, table = [], []
    for b, name in enumerate(bones):
        bone = armature.data.bones[name]
        # Without scale, like the rest matrices in armature space that Blender uses; an object
        # scale (e.g. 0.01 from an FBX in centimeters) would otherwise end up in the rotation.
        rest = (to_splat @ bone.matrix_local).normalized()
        head, tail = np.array(to_splat @ bone.head_local), np.array(to_splat @ bone.tail_local)
        count = 1 if bone.bbone_segments <= 1 else bone.bbone_segments * ROWS_PER_SEGMENT
        table.append((len(rows), count, head, tail))
        if count == 1:
            rows.append((b, head, 1.0, rest))
            continue
        size = 0.5 * float(np.linalg.norm(tail - head)) / count
        for i in range(count):
            rows.append((b, head + (i + 0.5) / count * (tail - head), size, rest))
    return rows, table


def build_frames(splat, armature, bones, existing=None):
    """Create or rebuild the bone frames object for ``splat``."""
    rows, table = _rows(splat, armature, bones)
    axes = np.eye(3)
    vertices, rest, sizes = [], [], []
    for _, origin, size, matrix in rows:
        vertices += [origin] + [origin + size * axis for axis in axes]
        rest += [origin, matrix.col[0][:3], matrix.col[1][:3], matrix.col[2][:3]]
        sizes += [size] * VERTICES_PER_BONE
    mesh = bpy.data.meshes.new(frames_name(splat))
    mesh.from_pydata([tuple(v) for v in vertices], [], [])
    mesh.attributes.new(REST_ATTRIBUTE, "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.asarray(rest, dtype=np.float32).ravel())
    mesh.attributes.new(SIZE_ATTRIBUTE, "FLOAT", "POINT").data.foreach_set(
        "value", np.asarray(sizes, dtype=np.float32))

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

    for name, (first, count, _, _) in zip(bones, table):
        group = obj.vertex_groups.new(name=name)
        group.add(list(range(VERTICES_PER_BONE * first, VERTICES_PER_BONE * (first + count))), 1.0, "REPLACE")
    obj[ROWS] = {
        "first": [t[0] for t in table],
        "count": [t[1] for t in table],
        "head": [float(c) for t in table for c in t[2]],
        "tail": [float(c) for t in table for c in t[3]],
    }
    obj[VERSION] = CURRENT_VERSION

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


def is_current(obj):
    return obj is not None and obj.get(VERSION) == CURRENT_VERSION


def bone_rows(obj, bone):
    """(first row, row count) of a deform bone index."""
    table = obj[ROWS]
    return int(table["first"][bone]), int(table["count"][bone])


def segment_rows(obj, bones, positions):
    """Row index for splats at rest ``positions`` (splat space) influenced by ``bones``.

    A B-bone's row is the one the splat lies next to, from its position along
    the bone at rest, like Blender picks B-bone segments.
    """
    table = obj[ROWS]
    first = np.asarray(table["first"], dtype=np.int64)
    count = np.asarray(table["count"], dtype=np.int64)
    head = np.asarray(table["head"], dtype=np.float64).reshape(-1, 3)
    tail = np.asarray(table["tail"], dtype=np.float64).reshape(-1, 3)
    n = count[bones]
    axis = tail[bones] - head[bones]
    along = np.einsum("...i,...i->...", positions[..., None, :] - head[bones], axis)
    along = along / np.maximum(np.einsum("...i,...i->...", axis, axis), 1e-12)
    segment = np.clip(np.floor(along * n), 0, n - 1).astype(np.int64)
    return (first[bones] + np.where(n > 1, segment, 0)).astype(np.int32)


def remove_frames(obj):
    if obj is None:
        return
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def _combine_columns(b, columns):
    combine = b.node("FunctionNodeCombineMatrix")
    for j, column in enumerate(columns):
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": column})
        for row in range(3):
            b.set_input(combine, f"Column {j + 1} Row {row + 1}", sep.outputs[row])
    return combine.outputs[0]


def _sample(b, frames_geometry, value, index, data_type="FLOAT_VECTOR"):
    return b.node(
        "GeometryNodeSampleIndex",
        {"Geometry": frames_geometry, "Value": value, "Index": index},
        data_type=data_type, domain="POINT",
    ).outputs[0]


def _bone_points(b, frames_geometry, rest=False):
    """One point per row and a field with that row's skin matrix (and rest matrix if ``rest``)."""
    point_count = b.node("GeometryNodeAttributeDomainSize", {"Geometry": frames_geometry}, component="MESH")
    bone_count = b.math("FLOOR", b.math("DIVIDE", point_count.outputs["Point Count"], VERTICES_PER_BONE))
    bone_points = b.node("GeometryNodePoints", {"Count": bone_count}).outputs[0]

    index = b.node("GeometryNodeInputIndex").outputs[0]
    first = b.math("MULTIPLY", index, VERTICES_PER_BONE)
    position = b.node("GeometryNodeInputPosition").outputs[0]
    rest_value = b.named_attribute(REST_ATTRIBUTE, "FLOAT_VECTOR")
    deformed = [_sample(b, frames_geometry, position, b.math("ADD", first, k)) for k in range(VERTICES_PER_BONE)]
    rest_points = [_sample(b, frames_geometry, rest_value, b.math("ADD", first, k)) for k in range(VERTICES_PER_BONE)]
    size = _sample(b, frames_geometry, b.named_attribute(SIZE_ATTRIBUTE, "FLOAT"), first, "FLOAT")
    inverse_size = b.math("DIVIDE", 1.0, b.math("MAXIMUM", size, 1e-12))

    # Columns J from the tips; the translation d - J o puts the frame's rest origin o in place.
    columns = [b.vmath("SCALE", b.vmath("SUBTRACT", tip, deformed[0]), scale=inverse_size) for tip in deformed[1:]]
    linear = _combine_columns(b, columns + [(0.0, 0.0, 0.0)])
    moved_origin = b.node("FunctionNodeTransformDirection", {"Direction": rest_points[0], "Transform": linear})
    translation = b.vmath("SUBTRACT", deformed[0], moved_origin.outputs[0])
    matrix = _combine_columns(b, columns + [translation])
    if not rest:
        return bone_points, matrix
    return bone_points, matrix, _combine_columns(b, rest_points[1:] + [rest_points[0]])


def _sampler(b, bone_points, value, data_type):
    def sample(bone_index):
        return b.node(
            "GeometryNodeSampleIndex",
            {"Geometry": bone_points, "Value": value, "Index": bone_index},
            data_type=data_type, domain="POINT",
        ).outputs[0]
    return sample


def matrix_lookup(b, frames_geometry):
    """Return ``lookup(index_socket) -> matrix socket`` for per splat bone indices.

    Builds one point per bone; sampling it by index costs the same for any
    bone count.
    """
    bone_points, matrix = _bone_points(b, frames_geometry)
    return _sampler(b, bone_points, matrix, "FLOAT4X4")


def _multiply(b, *matrices):
    result = matrices[0]
    for right in matrices[1:]:
        product = b.node("FunctionNodeMatrixMultiply")
        b.set_input(product, 0, result)
        b.set_input(product, 1, right)
        result = product.outputs[0]
    return result


def _transform(b, node, vector, matrix):
    key = "Vector" if node == "FunctionNodeTransformPoint" else "Direction"
    return b.node(node, {key: vector, "Transform": matrix}).outputs[0]


def rotation_scale_lookup(b, frames_geometry):
    """Return ``lookup(index_socket) -> (rotation, translation, scale)`` for dual quaternion skinning.

    Splits every skin matrix like Blender's Preserve Volume (mat4_to_dquat):
    with the rest matrix B, the posed bone M B is orthogonalized keeping the
    bone axis (Y), giving a rigid part R = orth(M B) B^-1 (rotation and
    translation) and a scale part S = R^-1 M around the bone, so M = R S.
    Without bone scale S is the identity and R = M.
    """
    bone_points, matrix, rest = _bone_points(b, frames_geometry, rest=True)
    posed = _multiply(b, matrix, rest)
    point, direction = "FunctionNodeTransformPoint", "FunctionNodeTransformDirection"
    x_axis = _transform(b, direction, (1.0, 0.0, 0.0), posed)
    y_axis = b.vmath("NORMALIZE", _transform(b, direction, (0.0, 1.0, 0.0), posed))
    z_axis = b.vmath("NORMALIZE", b.vmath("CROSS_PRODUCT", y_axis, x_axis))
    x_axis = b.vmath("CROSS_PRODUCT", y_axis, z_axis)
    head = _transform(b, point, (0.0, 0.0, 0.0), posed)
    rest_inverse = b.node("FunctionNodeInvertMatrix", {"Matrix": rest}).outputs["Matrix"]
    rigid = _multiply(b, _combine_columns(b, [x_axis, y_axis, z_axis, head]), rest_inverse)
    rigid_inverse = b.node("FunctionNodeInvertMatrix", {"Matrix": rigid}).outputs["Matrix"]
    scale = _multiply(b, rigid_inverse, matrix)
    parts = b.node("FunctionNodeSeparateTransform", {"Transform": rigid})

    sample_rotation = _sampler(b, bone_points, parts.outputs["Rotation"], "QUATERNION")
    sample_translation = _sampler(b, bone_points, parts.outputs["Translation"], "FLOAT_VECTOR")
    sample_scale = _sampler(b, bone_points, scale, "FLOAT4X4")
    return lambda bone_index: (sample_rotation(bone_index), sample_translation(bone_index), sample_scale(bone_index))
