# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry Nodes linear blend skinning for Gaussian splats.

Each splat stores its INFLUENCES strongest bones (index and weight) and is
deformed by the blended bone matrix
    M = sum_k(w_k * M_k) / sum_k(w_k)
where M_k is the bone's skin matrix as the Armature modifier applies it
(read from the bone frames helper by index, see frames.py). The cost per
splat does not depend on the number of bones.
Position: p' = M p
Covariance: Sigma' = A Sigma A^T with A = M[:3, :3] and Sigma = (R S)(R S)^T.
We transform the columns of R S by M, then the SVD (U, s, V) of the result
gives the new rotation U and scale s, because Sigma' = U diag(s)^2 U^T.
View dependent color (SH) turns with the rotation part of A (polar
decomposition), see sh.py.

With preserve_volume, rotations and translations are blended as dual
quaternions instead (like the Armature modifier's Preserve Volume), so a
twisted limb keeps its thickness instead of collapsing ("candy wrapper").
Each bone matrix is split into a rigid part and a scale, M = R_k S_k
(frames.py), and blended as Blender's Armature modifier does it. With fixed
weights this is again an affine map per splat, A = R S, so covariance and SH
follow as above.
"""

from . import frames, layouts, sh
from .nodeutil import Builder, new_geometry_tree

INFLUENCES = 4
EPSILON = 1e-6


def bone_attribute(k):
    return f"splat_rig_bone_{k}"


def weight_attribute(k):
    return f"splat_rig_weight_{k}"


def skin_group_name(layout, sh_degree, preserve_volume=False):
    # Bump the version when the generated nodes change, so files do not keep a stale copy.
    kind = "Volume " if preserve_volume else ""
    return f"SplatRig Skin v2 ({kind}{layout.title()}, SH{sh_degree})"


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


def _accumulate(b, acc, value):
    return value if acc is None else b.vmath("ADD", acc, value)


def _add(b, acc, value):
    return value if acc is None else b.math("ADD", acc, value)


def _linear_blend(b, frames_geometry, position, axes, sh_degree):
    """Weighted sums of M_k p, M_k axes and M_k unit vectors (SH frame), plus the weight sum."""
    bone_matrix = frames.matrix_lookup(b, frames_geometry)
    acc_pos, acc_axes, acc_frame, acc_weight = None, [None] * 3, [None] * 3, None
    for k in range(INFLUENCES):
        skin_matrix = bone_matrix(b.named_attribute(bone_attribute(k), "INT"))
        weight = b.named_attribute(weight_attribute(k), "FLOAT")

        moved = b.node(
            "FunctionNodeTransformPoint", {"Vector": position, "Transform": skin_matrix}
        ).outputs[0]
        acc_pos = _accumulate(b, acc_pos, b.vmath("SCALE", moved, scale=weight))
        for j in range(3):
            turned = b.node(
                "FunctionNodeTransformDirection", {"Direction": axes[j], "Transform": skin_matrix}
            ).outputs[0]
            acc_axes[j] = _accumulate(b, acc_axes[j], b.vmath("SCALE", turned, scale=weight))
            if sh_degree:
                unit = tuple(1.0 if i == j else 0.0 for i in range(3))
                column = b.node(
                    "FunctionNodeTransformDirection", {"Direction": unit, "Transform": skin_matrix}
                ).outputs[0]
                acc_frame[j] = _accumulate(b, acc_frame[j], b.vmath("SCALE", column, scale=weight))
        acc_weight = _add(b, acc_weight, weight)
    inv_weight = b.math("DIVIDE", 1.0, b.math("MAXIMUM", acc_weight, EPSILON))
    new_pos = b.vmath("SCALE", acc_pos, scale=inv_weight)
    new_axes = [b.vmath("SCALE", acc, scale=inv_weight) for acc in acc_axes]
    frame = [b.vmath("SCALE", acc, scale=inv_weight) for acc in acc_frame] if sh_degree else []
    return new_pos, new_axes, frame, acc_weight


def _quat_times_vector(b, q_w, q_v, u):
    """Half the quaternion product q (0, u), as (scalar, vector)."""
    w = b.math("MULTIPLY", b.vmath("DOT_PRODUCT", q_v, u), -0.5)
    v = b.vmath("SCALE", b.vmath("ADD", b.vmath("SCALE", u, scale=q_w), b.vmath("CROSS_PRODUCT", q_v, u)), scale=0.5)
    return w, v


def _translation(b, q_w, q_v, d_w, d_v):
    """Translation of a unit dual quaternion: 2 vec(d conj(q)) = 2 (q_w d_v - d_w q_v - d_v x q_v)."""
    t = b.vmath("SUBTRACT", b.vmath("SUBTRACT", b.vmath("SCALE", d_v, scale=q_w), b.vmath("SCALE", q_v, scale=d_w)),
                b.vmath("CROSS_PRODUCT", d_v, q_v))
    return b.vmath("SCALE", t, scale=2.0)


def _dual_quaternion_blend(b, frames_geometry, position, axes, sh_degree):
    """Like _linear_blend, but with Blender's dual quaternion skinning (Preserve Volume).

    A quaternion is handled as a scalar part w and a vector part v; the rigid
    part (q_k, t_k) of bone k has the dual part d_k = 1/2 (0, t_k) q_k. Each bone joins the running sum on the
    side of the hemisphere the sum is on (q and -q are the same rotation);
    the strongest influence comes first. Like Blender, a bone's scale S_k
    acts around the deformed point x itself: it adds the translation
    q_k (S_k x - x) q_k*, so every bone alone still maps x to M_k x. That
    term is linear in x, so the splat axes (tip minus center) get the same
    term from S_k a - a, without the bone translation.
    """
    lookup = frames.rotation_scale_lookup(b, frames_geometry)
    units = [tuple(1.0 if i == j else 0.0 for i in range(3)) for j in range(3)] if sh_degree else []
    vectors = [position] + list(axes) + units
    extra_w, extra_v = [None] * len(vectors), [None] * len(vectors)
    real_w = real_v = dual_w = dual_v = acc_weight = None
    for k in range(INFLUENCES):
        rotation, t, scale = lookup(b.named_attribute(bone_attribute(k), "INT"))
        weight = b.named_attribute(weight_attribute(k), "FLOAT")

        quat = b.node("FunctionNodeRotationToQuaternion", {"Rotation": rotation})
        q_w = quat.outputs["W"]
        q_v = b.node("ShaderNodeCombineXYZ", {"X": quat.outputs["X"], "Y": quat.outputs["Y"],
                                             "Z": quat.outputs["Z"]}).outputs[0]
        d_w = b.math("MULTIPLY", b.vmath("DOT_PRODUCT", t, q_v), -0.5)
        d_v = b.vmath("SCALE", b.vmath("ADD", b.vmath("SCALE", t, scale=q_w), b.vmath("CROSS_PRODUCT", t, q_v)),
                      scale=0.5)

        signed = weight
        if real_w is not None:
            dot = b.math("ADD", b.math("MULTIPLY", q_w, real_w), b.vmath("DOT_PRODUCT", q_v, real_v))
            sign = b.math("SUBTRACT", b.math("MULTIPLY", b.math("GREATER_THAN", dot, -EPSILON), 2.0), 1.0)
            signed = b.math("MULTIPLY", weight, sign)
        real_w = _add(b, real_w, b.math("MULTIPLY", q_w, signed))
        real_v = _accumulate(b, real_v, b.vmath("SCALE", q_v, scale=signed))
        dual_w = _add(b, dual_w, b.math("MULTIPLY", d_w, signed))
        dual_v = _accumulate(b, dual_v, b.vmath("SCALE", d_v, scale=signed))

        for i, vector in enumerate(vectors):
            if i == 0:
                scaled = b.node("FunctionNodeTransformPoint", {"Vector": vector, "Transform": scale}).outputs[0]
            else:
                scaled = b.node("FunctionNodeTransformDirection", {"Direction": vector, "Transform": scale}).outputs[0]
            e_w, e_v = _quat_times_vector(b, q_w, q_v, b.vmath("SUBTRACT", scaled, vector))
            extra_w[i] = _add(b, extra_w[i], b.math("MULTIPLY", e_w, signed))
            extra_v[i] = _accumulate(b, extra_v[i], b.vmath("SCALE", e_v, scale=signed))
        acc_weight = _add(b, acc_weight, weight)

    # Normalize the dual quaternion by the length of its real part.
    length = b.math("SQRT", b.math("ADD", b.math("MULTIPLY", real_w, real_w), b.vmath("DOT_PRODUCT", real_v, real_v)))
    inv_length = b.math("DIVIDE", 1.0, b.math("MAXIMUM", length, EPSILON))
    q_w, q_v = b.math("MULTIPLY", real_w, inv_length), b.vmath("SCALE", real_v, scale=inv_length)
    t = _translation(b, q_w, q_v, b.math("MULTIPLY", dual_w, inv_length), b.vmath("SCALE", dual_v, scale=inv_length))
    sep_q = b.node("ShaderNodeSeparateXYZ", {"Vector": q_v})
    rotation = b.node("FunctionNodeQuaternionToRotation", {"W": q_w, "X": sep_q.outputs[0], "Y": sep_q.outputs[1],
                                                           "Z": sep_q.outputs[2]}).outputs[0]

    results = []
    for i, vector in enumerate(vectors):
        turned = b.node("FunctionNodeRotateVector", {"Vector": vector, "Rotation": rotation}).outputs[0]
        extra = _translation(b, q_w, q_v, b.math("MULTIPLY", extra_w[i], inv_length),
                             b.vmath("SCALE", extra_v[i], scale=inv_length))
        result = b.vmath("ADD", turned, extra)
        results.append(b.vmath("ADD", result, t) if i == 0 else result)
    return results[0], results[1:4], results[4:], acc_weight


def build_skinning_group(name, layout=layouts.NATIVE, sh_degree=0, preserve_volume=False):
    """Create (or rebuild) the skinning node group; it works for any armature."""
    tree = new_geometry_tree(name, [("Bone Frames", "NodeSocketObject")])
    b = Builder(tree)
    frames_info = b.node(
        "GeometryNodeObjectInfo", {"Object": b.group_in.outputs["Bone Frames"]}, transform_space="ORIGINAL"
    )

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

    blend = _dual_quaternion_blend if preserve_volume else _linear_blend
    new_pos, new_axes, frame, acc_weight = blend(b, frames_info.outputs["Geometry"], position, axes, sh_degree)
    # Normalize like the Armature modifier; unweighted splats stay untouched.
    has_weight = b.math("GREATER_THAN", acc_weight, EPSILON)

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
