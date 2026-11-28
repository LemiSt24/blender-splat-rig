# SPDX-License-Identifier: GPL-3.0-or-later
"""Export evaluated (e.g. posed) splats as standard 3DGS PLY files.

The PLY layout is the one of the reference implementation: position, zero
normals, f_dc_0..2, f_rest_* (channel by channel), opacity (logit),
scale_0..2 (log) and rot_0..3 (w, x, y, z).
"""

import numpy as np
from mathutils import Matrix

from . import layouts, sh

# Inverse of the import's "Upright" conversion: Blender Z up back to the splat convention (-Y up).
TO_SPLAT_CONVENTION = Matrix.Rotation(np.pi / 2, 4, "X")
MIN_ALPHA = 1e-6
MIN_SCALE = 1e-30
SKIP_MODIFIER_PREFIX = "KIRI_3DGS_"  # KIRI's render and colour modifiers do not change splats


def _read(attributes, name, width):
    attr = attributes[name]
    out = np.empty(len(attr.data) * width, dtype=np.float32)
    prop = "value" if width == 1 or attr.data_type == "QUATERNION" else "vector"
    attr.data.foreach_get(prop, out)
    return out.reshape(-1, width) if width > 1 else out


def quat_to_matrix(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_quat(m):
    """Rotation matrices (n, 3, 3) to unit quaternions (n, 4), w >= 0."""
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.empty((len(m), 4))
    candidates = np.stack([trace, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1)
    pick = np.argmax(candidates, axis=1)
    for case in range(4):
        sel = pick == case
        if not sel.any():
            continue
        r = m[sel]
        if case == 0:
            s = np.sqrt(1.0 + trace[sel]) * 2
            q[sel] = np.stack([0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s,
                               (r[:, 1, 0] - r[:, 0, 1]) / s], -1)
        elif case == 1:
            s = np.sqrt(1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2
            q[sel] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s, (r[:, 0, 1] + r[:, 1, 0]) / s,
                               (r[:, 0, 2] + r[:, 2, 0]) / s], -1)
        elif case == 2:
            s = np.sqrt(1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]) * 2
            q[sel] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, 0.25 * s,
                               (r[:, 1, 2] + r[:, 2, 1]) / s], -1)
        else:
            s = np.sqrt(1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]) * 2
            q[sel] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s,
                               (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s], -1)
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


class SplatData:
    """Splat values in the conventions of the PLY format, but linear scale and alpha."""

    def __init__(self, position, rotation, scale, alpha, f_dc, f_rest):
        self.position = position  # (n, 3)
        self.rotation = rotation  # (n, 4) w, x, y, z, normalized
        self.scale = scale  # (n, 3) linear
        self.alpha = alpha  # (n,) 0..1
        self.f_dc = f_dc  # (n, 3)
        self.f_rest = f_rest  # (n, k, 3) SH coefficients, k = 0, 3, 8 or 15

    def transformed(self, matrix):
        """Apply an object or world transform, including covariance and SH."""
        m = np.array(matrix, dtype=np.float64)
        linear, offset = m[:3, :3], m[:3, 3]
        position = self.position @ linear.T + offset
        u, s, vt = np.linalg.svd(linear)
        turn = u @ vt  # rotation part, used for the view dependent color
        if np.allclose(s, s[0], rtol=1e-6):
            rotation = matrix_to_quat(turn[None] @ quat_to_matrix(self.rotation))
            scale = self.scale * s[0]
        else:
            axes = linear[None] @ quat_to_matrix(self.rotation) @ (self.scale[:, :, None] * np.eye(3)[None])
            u_all, s_all, _ = np.linalg.svd(axes)
            u_all *= np.where(np.linalg.det(u_all) < 0, -1.0, 1.0)[:, None, None]
            rotation, scale = matrix_to_quat(u_all), s_all
        f_rest = self.f_rest
        if f_rest.shape[1]:
            # One rotation for all splats: rotate the identity to get the band matrices once.
            mixing = sh.rotate_numpy(np.eye(f_rest.shape[1]), turn)
            f_rest = np.einsum("ij,njc->nic", mixing, f_rest)
        return SplatData(position, rotation, scale, self.alpha, self.f_dc, f_rest)


def read_evaluated(context, obj):
    """Splat values of ``obj`` after its modifiers (but without KIRI's render modifiers)."""
    layout = layouts.detect(obj)
    disabled = [
        m for m in obj.modifiers
        if layout == layouts.KIRI and m.name.startswith(SKIP_MODIFIER_PREFIX) and m.show_viewport
    ]
    for mod in disabled:
        mod.show_viewport = False
    try:
        attributes = obj.evaluated_get(context.evaluated_depsgraph_get()).data.attributes
        position = _read(attributes, "position", 3).astype(np.float64)
        count = sh.COEFFICIENTS[layouts.sh_degree(obj)]
        if layout == layouts.NATIVE:
            rotation = _read(attributes, "rotation", 4).astype(np.float64)
            scale = _read(attributes, "scale", 3).astype(np.float64)
            base = _read(attributes, "radiance:base", 4).astype(np.float64)
            f_dc, alpha = base[:, :3], base[:, 3]
            f_rest = np.stack([_read(attributes, f"radiance:sh_{k}", 3) for k in range(count)], 1) if count else None
        else:
            rotation = np.column_stack([_read(attributes, n, 1) for n in layouts.KIRI_ROTATION]).astype(np.float64)
            scale = np.exp(np.column_stack([_read(attributes, n, 1) for n in layouts.KIRI_SCALE]).astype(np.float64))
            f_dc = np.column_stack([_read(attributes, f"f_dc_{c}", 1) for c in range(3)]).astype(np.float64)
            alpha = 1.0 / (1.0 + np.exp(-_read(attributes, "opacity", 1).astype(np.float64)))
            f_rest = None
            if count:
                rest = [_read(attributes, f"f_rest_{i}", 1) for i in range(3 * count)]
                f_rest = np.stack([np.column_stack([rest[c * count + k] for c in range(3)]) for k in range(count)], 1)
    finally:
        for mod in disabled:
            mod.show_viewport = True
    if f_rest is None:
        f_rest = np.zeros((len(position), 0, 3))
    rotation /= np.maximum(np.linalg.norm(rotation, axis=1, keepdims=True), MIN_SCALE)
    return SplatData(position, rotation, scale, alpha, f_dc, f_rest.astype(np.float64))


def write_ply(path, data):
    n, count = len(data.position), data.f_rest.shape[1]
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(3 * count)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    alpha = np.clip(data.alpha, MIN_ALPHA, 1.0 - MIN_ALPHA)
    columns = [data.position, np.zeros((n, 3)), data.f_dc]
    if count:
        columns.append(data.f_rest.transpose(0, 2, 1).reshape(n, 3 * count))  # channel by channel
    columns += [np.log(alpha / (1.0 - alpha))[:, None], np.log(np.maximum(data.scale, MIN_SCALE)), data.rotation]
    table = np.ascontiguousarray(np.concatenate(columns, axis=1), dtype="<f4")
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {n}\n".encode("ascii"))
        for name in names:
            f.write(f"property float {name}\n".encode("ascii"))
        f.write(b"end_header\n")
        table.tofile(f)


def export_matrix(obj, space, splat_convention):
    if space == "LOCAL":
        return Matrix.Identity(4)
    matrix = obj.matrix_world.copy()
    return TO_SPLAT_CONVENTION @ matrix if splat_convention else matrix


def export_splat(context, obj, path, space="WORLD", splat_convention=True):
    data = read_evaluated(context, obj)
    matrix = export_matrix(obj, space, splat_convention)
    if matrix != Matrix.Identity(4):
        data = data.transformed(matrix)
    write_ply(path, data)
    return len(data.position)


def sequence_path(path, frame):
    stem = path[:-4] if path.lower().endswith(".ply") else path
    return f"{stem}_{frame:04d}.ply"
