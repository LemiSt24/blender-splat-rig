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
space is the splat's local space. The attribute REST_ATTRIBUTE holds each
bone's rest matrix in that space (origin, then the three columns), which
dual quaternion skinning needs to scale around the bone like Blender does.
"""

import bpy

VERTICES_PER_BONE = 4
UNIT_FRAME = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
REST_ATTRIBUTE = "splat_rig_rest"


def frames_name(splat):
    return f"{splat.name} Bone Frames"


def build_frames(splat, armature, bones, existing=None):
    """Create or rebuild the bone frames object for ``splat``."""
    mesh = bpy.data.meshes.new(frames_name(splat))
    mesh.from_pydata([co for _ in bones for co in UNIT_FRAME], [], [])
    to_splat = splat.matrix_world.inverted() @ armature.matrix_world
    rest = []
    for name in bones:
        # Without scale, like the rest matrices in armature space that Blender uses; an object
        # scale (e.g. 0.01 from an FBX in centimeters) would otherwise end up in the rotation.
        matrix = (to_splat @ armature.data.bones[name].matrix_local).normalized()
        rest += [matrix.col[3][:3], matrix.col[0][:3], matrix.col[1][:3], matrix.col[2][:3]]
    mesh.attributes.new(REST_ATTRIBUTE, "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", [c for co in rest for c in co])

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


def _combine_columns(b, columns):
    combine = b.node("FunctionNodeCombineMatrix")
    for j, column in enumerate(columns):
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": column})
        for row in range(3):
            b.set_input(combine, f"Column {j + 1} Row {row + 1}", sep.outputs[row])
    return combine.outputs[0]


def _frame_matrix(b, frames_geometry, first, value, offsets):
    """Matrix from four vectors per bone: origin, then the columns (as ``offsets`` from the origin or not)."""
    points = []
    for k in range(VERTICES_PER_BONE):
        points.append(b.node(
            "GeometryNodeSampleIndex",
            {"Geometry": frames_geometry, "Value": value, "Index": b.math("ADD", first, k)},
            data_type="FLOAT_VECTOR", domain="POINT",
        ).outputs[0])
    columns = [b.vmath("SUBTRACT", tip, points[0]) if offsets else tip for tip in points[1:]]
    return _combine_columns(b, columns + [points[0]])


def _bone_points(b, frames_geometry, rest=False):
    """One point per bone and a field with that bone's skin matrix (and rest matrix if ``rest``)."""
    point_count = b.node("GeometryNodeAttributeDomainSize", {"Geometry": frames_geometry}, component="MESH")
    bone_count = b.math("FLOOR", b.math("DIVIDE", point_count.outputs["Point Count"], VERTICES_PER_BONE))
    bone_points = b.node("GeometryNodePoints", {"Count": bone_count}).outputs[0]

    index = b.node("GeometryNodeInputIndex").outputs[0]
    first = b.math("MULTIPLY", index, VERTICES_PER_BONE)
    position = b.node("GeometryNodeInputPosition").outputs[0]
    matrix = _frame_matrix(b, frames_geometry, first, position, offsets=True)
    if not rest:
        return bone_points, matrix
    rest_value = b.named_attribute(REST_ATTRIBUTE, "FLOAT_VECTOR")
    return bone_points, matrix, _frame_matrix(b, frames_geometry, first, rest_value, offsets=False)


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
