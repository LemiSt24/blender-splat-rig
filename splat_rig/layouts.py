# SPDX-License-Identifier: GPL-3.0-or-later
"""How different tools store splat rotation and scale.

NATIVE: Blender 5.3+ point clouds of type GAUSSIAN_SPLAT, with a `rotation`
quaternion and a linear `scale` vector.
KIRI: meshes from KIRI 3DGS Render ("vert based"), with the raw PLY values
`rot_0..3` (w, x, y, z, not necessarily normalized) and `scale_0..2` (log).
"""

NATIVE = "NATIVE"
KIRI = "KIRI"

KIRI_ROTATION = ("rot_0", "rot_1", "rot_2", "rot_3")
KIRI_SCALE = ("scale_0", "scale_1", "scale_2")
MIN_SCALE = 1e-30


def detect(obj):
    """Return the layout of ``obj`` or None if it is not a supported splat."""
    if obj is None:
        return None
    if obj.type == "POINTCLOUD" and getattr(obj.data, "type", None) == "GAUSSIAN_SPLAT":
        return NATIVE
    if obj.type == "MESH" and obj.get("3DGS_Mesh_Type", "vert") == "vert":
        names = obj.data.attributes.keys()
        if all(name in names for name in KIRI_ROTATION + KIRI_SCALE):
            return KIRI
    return None


def unsupported_reason(obj):
    """User-facing reason why a splat-like object cannot be rigged, or None."""
    if obj is None:
        return None
    if obj.get("is_gaussian_splat"):
        return "KIRI realtime viewport objects store no geometry. Import as a mesh (Vertices) to rig it"
    if obj.type == "MESH" and obj.get("3DGS_Mesh_Type") == "face":
        return "KIRI face based objects cannot be rigged. Convert to vertex based first"
    return None


def read_rotation_scale(b, layout):
    """Return (rotation socket, linear scale vector socket)."""
    if layout == NATIVE:
        return b.named_attribute("rotation", "QUATERNION"), b.named_attribute("scale", "FLOAT_VECTOR")

    components = [b.named_attribute(name, "FLOAT") for name in KIRI_ROTATION]
    squared = [b.math("MULTIPLY", c, c) for c in components]
    length = b.math("SQRT", b.math("ADD", b.math("ADD", squared[0], squared[1]), b.math("ADD", squared[2], squared[3])))
    inv_length = b.math("DIVIDE", 1.0, b.math("MAXIMUM", length, MIN_SCALE))
    quat = b.node("FunctionNodeQuaternionToRotation")
    for socket, c in zip("WXYZ", components):
        b.set_input(quat, socket, b.math("MULTIPLY", c, inv_length))

    scale = b.node("ShaderNodeCombineXYZ")
    for axis, name in zip("XYZ", KIRI_SCALE):
        b.set_input(scale, axis, b.math("EXPONENT", b.named_attribute(name, "FLOAT")))
    return quat.outputs[0], scale.outputs[0]


def write_rotation_scale(b, geo, layout, rotation, scale, selection):
    """Store rotation and linear scale in the layout's attributes, return geometry."""
    if layout == NATIVE:
        geo = b.store(geo, "rotation", rotation, "QUATERNION", selection=selection)
        return b.store(geo, "scale", scale, "FLOAT_VECTOR", selection=selection)

    quat = b.node("FunctionNodeRotationToQuaternion", {"Rotation": rotation})
    for socket, name in zip("WXYZ", KIRI_ROTATION):
        geo = b.store(geo, name, quat.outputs[socket], "FLOAT", selection=selection)
    sep = b.node("ShaderNodeSeparateXYZ", {"Vector": scale})
    for i, name in enumerate(KIRI_SCALE):
        log_scale = b.math("LOGARITHM", b.math("MAXIMUM", sep.outputs[i], MIN_SCALE), 2.718281828459045)
        geo = b.store(geo, name, log_scale, "FLOAT", selection=selection)
    return geo


def sh_degree(obj):
    """Spherical harmonics degree (0 to 3) stored on the splat."""
    from .sh import DEGREE_OF_COUNT

    names = obj.data.attributes.keys()
    if detect(obj) == NATIVE:
        count = sum(1 for name in names if name.startswith("radiance:sh_"))
    else:
        count = sum(1 for name in names if name.startswith("f_rest_")) // 3
    return DEGREE_OF_COUNT.get(count, 0)


def _kiri_rest_names(k, count):
    # PLY files store f_rest channel by channel: all red coefficients, then green, then blue.
    return [f"f_rest_{channel * count + k}" for channel in range(3)]


def read_sh(b, layout, count):
    """SH coefficients as RGB vector sockets."""
    if layout == NATIVE:
        return [b.named_attribute(f"radiance:sh_{k}", "FLOAT_VECTOR") for k in range(count)]
    coeffs = []
    for k in range(count):
        combine = b.node("ShaderNodeCombineXYZ")
        for axis, name in zip("XYZ", _kiri_rest_names(k, count)):
            b.set_input(combine, axis, b.named_attribute(name, "FLOAT"))
        coeffs.append(combine.outputs[0])
    return coeffs


def write_sh(b, geo, layout, coeffs, selection):
    count = len(coeffs)
    for k, coeff in enumerate(coeffs):
        if layout == NATIVE:
            geo = b.store(geo, f"radiance:sh_{k}", coeff, "FLOAT_VECTOR", selection=selection)
            continue
        sep = b.node("ShaderNodeSeparateXYZ", {"Vector": coeff})
        for i, name in enumerate(_kiri_rest_names(k, count)):
            geo = b.store(geo, name, sep.outputs[i], "FLOAT", selection=selection)
    return geo
