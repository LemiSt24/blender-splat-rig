# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry Nodes linear blend skinning for Gaussian splats.

Each splat is deformed by the blended bone matrix
    M = sum_i(w_i * M_i) / sum_i(w_i)
where M_i is the bone's skin matrix as the Armature modifier applies it
(read from the bone frames helper, see frames.py).
Position: p' = M p
Covariance: Sigma' = A Sigma A^T with A = M[:3, :3] and Sigma = (R S)(R S)^T.
We transform the columns of R S by M, then the SVD (U, s, V) of the result
gives the new rotation U and scale s, because Sigma' = U diag(s)^2 U^T.
View dependent color (SH) turns with the rotation part of A (polar
decomposition), see sh.py.
"""

from . import frames, layouts, sh
from .nodeutil import Builder, new_geometry_tree

WEIGHT_PREFIX = "w:"
EPSILON = 1e-6


def weight_attribute_name(bone_name):
    return WEIGHT_PREFIX + bone_name


def _rotation_part(b, columns):
    """Rotation of the polar decomposition A = R P, from the SVD A = U S V^T: R = U V^T."""
    combine = b.node("FunctionNodeCombineMatrix")
    for j, column in enumerate(columns):
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": column})
        for row in range(3):
            b.set_input(combine, f"Column {j + 1} Row {row + 1}", sep.outputs[row])
    svd = b.node("FunctionNodeMatrixSVD", {"Matrix": combine.outputs[0]})
    v_t = b.node("FunctionNodeTransposeMatrix", {"Matrix": svd.outputs["V"]}).outputs[0]
    rotation = b.node("FunctionNodeMatrixMultiply")
    b.set_input(rotation, 0, svd.outputs["U"])
    b.set_input(rotation, 1, v_t)
    return rotation.outputs[0]


def build_skinning_group(name, bone_names, layout=layouts.NATIVE, sh_degree=0):
    """Create (or rebuild) a node group that skins splats with the given bones."""
    tree = new_geometry_tree(name, [("Bone Frames", "NodeSocketObject")])
    b = Builder(tree)
    frames_info = b.node(
        "GeometryNodeObjectInfo", {"Object": b.group_in.outputs["Bone Frames"]}, transform_space="ORIGINAL"
    )
    frames_geometry = frames_info.outputs["Geometry"]

    position = b.node("GeometryNodeInputPosition").outputs[0]
    rotation, scale = layouts.read_rotation_scale(b, layout)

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
    acc_frame = [None, None, None]  # columns of the blended matrix A, for the SH rotation
    acc_weight = None

    def accumulate(acc, value):
        return value if acc is None else b.vmath("ADD", acc, value)

    for bone_index, bone_name in enumerate(bone_names):
        skin_matrix = frames.skin_matrix(b, frames_geometry, bone_index)

        weight = b.named_attribute(weight_attribute_name(bone_name), "FLOAT")

        moved = b.node(
            "FunctionNodeTransformPoint", {"Vector": position, "Transform": skin_matrix}
        ).outputs[0]
        acc_pos = accumulate(acc_pos, b.vmath("SCALE", moved, scale=weight))
        for j in range(3):
            turned = b.node(
                "FunctionNodeTransformDirection", {"Direction": axes[j], "Transform": skin_matrix}
            ).outputs[0]
            acc_axes[j] = accumulate(acc_axes[j], b.vmath("SCALE", turned, scale=weight))
            if sh_degree:
                unit = tuple(1.0 if i == j else 0.0 for i in range(3))
                column = b.node(
                    "FunctionNodeTransformDirection", {"Direction": unit, "Transform": skin_matrix}
                ).outputs[0]
                acc_frame[j] = accumulate(acc_frame[j], b.vmath("SCALE", column, scale=weight))
        acc_weight = weight if acc_weight is None else b.math("ADD", acc_weight, weight)

    if acc_weight is None:
        b.link(b.group_in.outputs["Geometry"], b.group_out.inputs["Geometry"])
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

    new_sh = []
    if sh_degree:
        frame = [b.vmath("SCALE", acc, scale=inv_weight) for acc in acc_frame]
        coeffs = layouts.read_sh(b, layout, sh.COEFFICIENTS[sh_degree])
        rotate = b.node("GeometryNodeGroup")
        rotate.node_tree = sh.rotation_group(sh_degree)
        b.link(_rotation_part(b, frame), rotate.inputs["Rotation"])
        for k, coeff in enumerate(coeffs):
            b.link(coeff, rotate.inputs[f"SH {k}"])
        new_sh = [rotate.outputs[f"SH {k}"] for k in range(len(coeffs))]

    # Evaluate all results on the input geometry before writing any of them,
    # otherwise later fields would read the already updated rotation.
    capture = b.node("GeometryNodeCaptureAttribute")
    items = (
        ("BOOLEAN", "Weighted", has_weight),
        ("VECTOR", "New Position", new_pos),
        ("ROTATION", "New Rotation", new_rot),
        ("VECTOR", "New Scale", svd.outputs["S"]),
    ) + tuple(("VECTOR", f"New SH {k}", value) for k, value in enumerate(new_sh))
    for socket_type, item_name, _ in items:
        capture.capture_items.new(socket_type, item_name)
    b.set_input(capture, "Geometry", b.group_in.outputs["Geometry"])
    # Address items by name: the built-in sockets differ between Blender versions.
    for _, item_name, value in items:
        b.link(value, capture.inputs[item_name])
    out = {item_name: capture.outputs[item_name] for _, item_name, _ in items}
    sel = out["Weighted"]

    geo = b.node(
        "GeometryNodeSetPosition",
        {"Geometry": capture.outputs["Geometry"], "Selection": sel, "Position": out["New Position"]},
    ).outputs[0]
    geo = layouts.write_rotation_scale(b, geo, layout, out["New Rotation"], out["New Scale"], sel)
    if new_sh:
        geo = layouts.write_sh(b, geo, layout, [out[f"New SH {k}"] for k in range(len(new_sh))], sel)
    b.link(geo, b.group_out.inputs["Geometry"])
    return tree
