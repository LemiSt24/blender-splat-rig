# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry Nodes linear blend skinning for Gaussian splats.

Each splat is deformed by the blended bone matrix
    M = sum_i(w_i * Pose_i * Rest_i^-1) / sum_i(w_i)
Position: p' = M p
Covariance: Sigma' = A Sigma A^T with A = M[:3, :3] and Sigma = (R S)(R S)^T.
We transform the columns of R S by M, then the SVD (U, s, V) of the result
gives the new rotation U and scale s, because Sigma' = U diag(s)^2 U^T.
"""

import bpy

WEIGHT_PREFIX = "w:"
EPSILON = 1e-6


def weight_attribute_name(bone_name):
    return WEIGHT_PREFIX + bone_name


def set_modifier_input(modifier, name, value):
    """Set a Geometry Nodes modifier input by interface socket name."""
    identifier = next(
        item.identifier
        for item in modifier.node_group.interface.items_tree
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name
    )
    props = getattr(modifier, "properties", None)
    if props is not None:  # Blender 5.3+
        getattr(props.inputs, identifier).value = value
    else:
        modifier[identifier] = value


class _Builder:
    def __init__(self, tree):
        self.tree = tree
        self.x = 0

    def node(self, idname, inputs=None, **props):
        node = self.tree.nodes.new(idname)
        for key, value in props.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set_input(node, key, value)
        node.location = (self.x, 0)
        self.x += 30
        return node

    def set_input(self, node, key, value):
        socket = node.inputs[key]
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, a, b=None):
        node = self.node("ShaderNodeMath", operation=op)
        self.set_input(node, 0, a)
        if b is not None:
            self.set_input(node, 1, b)
        return node.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        node = self.node("ShaderNodeVectorMath", operation=op)
        self.set_input(node, 0, a)
        if b is not None:
            self.set_input(node, 1, b)
        if scale is not None:
            self.set_input(node, "Scale", scale)
        return node.outputs[0]


def build_skinning_group(name, bone_names):
    """Create (or rebuild) a node group that skins splats with the given bones."""
    tree = bpy.data.node_groups.get(name)
    if tree is None:
        tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.nodes.clear()
    tree.interface.clear()
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Armature", in_out="INPUT", socket_type="NodeSocketObject")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    b = _Builder(tree)
    group_in = b.node("NodeGroupInput")
    group_out = b.node("NodeGroupOutput")
    armature = group_in.outputs["Armature"]

    position = b.node("GeometryNodeInputPosition").outputs[0]
    rotation = b.node(
        "GeometryNodeInputNamedAttribute", {"Name": "rotation"}, data_type="QUATERNION"
    ).outputs[0]
    scale = b.node(
        "GeometryNodeInputNamedAttribute", {"Name": "scale"}, data_type="FLOAT_VECTOR"
    ).outputs[0]

    # Columns of R S (the splat's principal axes scaled by its radii).
    sep_scale = b.node("ShaderNodeSeparateXYZ", {"Vector": scale})
    axes = []
    for i, axis in enumerate("XYZ"):
        vec = b.node("ShaderNodeCombineXYZ", {axis: sep_scale.outputs[i]}).outputs[0]
        axes.append(
            b.node("FunctionNodeRotateVector", {"Vector": vec, "Rotation": rotation}).outputs[0]
        )

    acc_pos = None
    acc_axes = [None, None, None]
    acc_weight = None

    def accumulate(acc, value):
        return value if acc is None else b.vmath("ADD", acc, value)

    for bone_name in bone_names:
        info = b.node(
            "GeometryNodeBoneInfo",
            {"Armature": armature, "Bone Name": bone_name},
            transform_space="RELATIVE",
        )
        rest_inv = b.node("FunctionNodeInvertMatrix", {"Matrix": info.outputs["Rest Pose"]})
        skin = b.node("FunctionNodeMatrixMultiply")
        b.set_input(skin, 0, info.outputs["Pose"])
        b.set_input(skin, 1, rest_inv.outputs["Matrix"])
        skin_matrix = skin.outputs[0]

        weight = b.node(
            "GeometryNodeInputNamedAttribute",
            {"Name": weight_attribute_name(bone_name)},
            data_type="FLOAT",
        ).outputs[0]

        moved = b.node(
            "FunctionNodeTransformPoint", {"Vector": position, "Transform": skin_matrix}
        ).outputs[0]
        acc_pos = accumulate(acc_pos, b.vmath("SCALE", moved, scale=weight))
        for j in range(3):
            turned = b.node(
                "FunctionNodeTransformDirection", {"Direction": axes[j], "Transform": skin_matrix}
            ).outputs[0]
            acc_axes[j] = accumulate(acc_axes[j], b.vmath("SCALE", turned, scale=weight))
        acc_weight = weight if acc_weight is None else b.math("ADD", acc_weight, weight)

    if acc_weight is None:
        b.tree.links.new(group_in.outputs["Geometry"], group_out.inputs["Geometry"])
        return tree

    # Normalize like the Armature modifier; unweighted splats stay untouched.
    has_weight = b.math("GREATER_THAN", acc_weight, EPSILON)
    inv_weight = b.math("DIVIDE", 1.0, b.math("MAXIMUM", acc_weight, EPSILON))
    new_pos = b.vmath("SCALE", acc_pos, scale=inv_weight)
    new_axes = [b.vmath("SCALE", acc, scale=inv_weight) for acc in acc_axes]

    combine = b.node("FunctionNodeCombineMatrix")
    for j, axis_vec in enumerate(new_axes):
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": axis_vec})
        for row in range(3):
            b.set_input(combine, f"Column {j + 1} Row {row + 1}", sep.outputs[row])
    svd = b.node("FunctionNodeMatrixSVD", {"Matrix": combine.outputs[0]})

    # U may be a reflection; -U together with -V gives the same covariance.
    det = b.node("FunctionNodeMatrixDeterminant", {"Matrix": svd.outputs["U"]}).outputs[0]
    flip = b.node("FunctionNodeCombineTransform", {"Scale": (-1.0, -1.0, -1.0)}).outputs[0]
    flipped = b.node("FunctionNodeMatrixMultiply")
    b.set_input(flipped, 0, svd.outputs["U"])
    b.set_input(flipped, 1, flip)
    u_fixed = b.node(
        "GeometryNodeSwitch",
        {"Switch": b.math("LESS_THAN", det, 0.0), "False": svd.outputs["U"], "True": flipped.outputs[0]},
        input_type="MATRIX",
    ).outputs[0]
    new_rot = b.node("FunctionNodeSeparateTransform", {"Transform": u_fixed}).outputs["Rotation"]

    # Evaluate all results on the input geometry before writing any of them,
    # otherwise later fields would read the already updated rotation.
    capture = b.node("GeometryNodeCaptureAttribute")
    for socket_type, item_name in (
        ("BOOLEAN", "Selection"),
        ("VECTOR", "Position"),
        ("ROTATION", "Rotation"),
        ("VECTOR", "Scale"),
    ):
        capture.capture_items.new(socket_type, item_name)
    b.set_input(capture, "Geometry", group_in.outputs["Geometry"])
    b.set_input(capture, "Selection", has_weight)
    b.set_input(capture, "Position", new_pos)
    b.set_input(capture, "Rotation", new_rot)
    b.set_input(capture, "Scale", svd.outputs["S"])
    sel = capture.outputs["Selection"]

    geo = b.node(
        "GeometryNodeSetPosition",
        {"Geometry": capture.outputs["Geometry"], "Selection": sel, "Position": capture.outputs["Position"]},
    ).outputs[0]
    geo = b.node(
        "GeometryNodeStoreNamedAttribute",
        {"Geometry": geo, "Selection": sel, "Name": "rotation", "Value": capture.outputs["Rotation"]},
        data_type="QUATERNION",
        domain="POINT",
    ).outputs[0]
    geo = b.node(
        "GeometryNodeStoreNamedAttribute",
        {"Geometry": geo, "Selection": sel, "Name": "scale", "Value": capture.outputs["Scale"]},
        data_type="FLOAT_VECTOR",
        domain="POINT",
    ).outputs[0]
    b.tree.links.new(geo, group_out.inputs["Geometry"])
    return tree
