# SPDX-License-Identifier: GPL-3.0-or-later
"""Rotate the view dependent color (spherical harmonics) of deformed splats.

When a splat turns by R, its color seen from direction d must equal the old
color seen from R^T d. Each SH band l is closed under rotation, so the new
coefficients follow exactly from evaluating the band at 2l+1 fixed sample
directions: c' = Y^-1 g with g_j = sum_k c_k Y_k(R^T d_j) and Y_jk = Y_k(d_j).
This avoids building Wigner D-matrices in nodes.

The basis matches the reference 3DGS renderer, so coefficients from PLY files
(f_rest_*) are interpreted the same way.
"""

import numpy as np

C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435)

# Number of coefficients per color channel (without the DC term) for degree 0..3.
COEFFICIENTS = {0: 0, 1: 3, 2: 8, 3: 15}
DEGREE_OF_COUNT = {n: d for d, n in COEFFICIENTS.items()}


def band_basis(l, x, y, z):
    """Real SH basis functions of band ``l``; works on floats, arrays or node expressions."""
    if l == 1:
        return [-C1 * y, C1 * z, -C1 * x]
    xx, yy, zz = x * x, y * y, z * z
    if l == 2:
        return [C2[0] * (x * y), C2[1] * (y * z), C2[2] * (2.0 * zz - xx - yy), C2[3] * (x * z), C2[4] * (xx - yy)]
    if l == 3:
        return [
            C3[0] * y * (3.0 * xx - yy),
            C3[1] * (x * y) * z,
            C3[2] * y * (4.0 * zz - xx - yy),
            C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            C3[4] * x * (4.0 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3.0 * yy),
        ]
    raise ValueError(f"unsupported SH band {l}")


def band_ranges(degree):
    """(band, first coefficient index, count) for every band up to ``degree``."""
    start = 0
    for l in range(1, degree + 1):
        yield l, start, 2 * l + 1
        start += 2 * l + 1


def sample_directions(l):
    """Fixed, well conditioned sample directions and the inverse basis matrix for band ``l``."""
    rng = np.random.default_rng(1234 + l)
    best = None
    for _ in range(200):
        dirs = rng.normal(size=(2 * l + 1, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        y = np.array(band_basis(l, dirs[:, 0], dirs[:, 1], dirs[:, 2])).T
        cond = np.linalg.cond(y)
        if best is None or cond < best[0]:
            best = (cond, dirs, y)
    _, dirs, y = best
    return dirs, np.linalg.inv(y)


def rotate_numpy(coeffs, rotation):
    """Reference implementation: coeffs (n, 3) for one splat, rotation 3x3."""
    degree = DEGREE_OF_COUNT[len(coeffs)]
    out = np.empty_like(coeffs)
    for l, start, count in band_ranges(degree):
        dirs, y_inv = sample_directions(l)
        turned = dirs @ rotation  # rows are R^T d_j
        basis = np.array(band_basis(l, turned[:, 0], turned[:, 1], turned[:, 2])).T
        out[start:start + count] = y_inv @ (basis @ coeffs[start:start + count])
    return out


class _Expr:
    """Wraps a node socket (or float) so the basis polynomials can build math nodes."""

    def __init__(self, b, value):
        self.b, self.value = b, value

    def _op(self, op, other, swap=False):
        other = other.value if isinstance(other, _Expr) else other
        a, c = (other, self.value) if swap else (self.value, other)
        return _Expr(self.b, self.b.math(op, a, c))

    def __mul__(self, other):
        return self._op("MULTIPLY", other)

    __rmul__ = __mul__

    def __add__(self, other):
        return self._op("ADD", other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._op("SUBTRACT", other)

    def __rsub__(self, other):
        return self._op("SUBTRACT", other, swap=True)


def rotate_nodes(b, rotation_matrix, coeffs, degree):
    """Build nodes rotating SH coefficient vectors (RGB per coefficient) by ``rotation_matrix``."""
    inverse = b.node("FunctionNodeTransposeMatrix", {"Matrix": rotation_matrix}).outputs[0]
    out = list(coeffs)
    for l, start, count in band_ranges(degree):
        dirs, y_inv = sample_directions(l)
        band = coeffs[start:start + count]
        samples = []
        for d in dirs:
            turned = b.node(
                "FunctionNodeTransformDirection", {"Direction": tuple(d), "Transform": inverse}
            ).outputs[0]
            xyz = b.node("ShaderNodeSeparateXYZ", {"Vector": turned})
            basis = band_basis(l, *(_Expr(b, xyz.outputs[i]) for i in range(3)))
            value = None
            for weight, coeff in zip(basis, band):
                term = b.vmath("SCALE", coeff, scale=weight.value)
                value = term if value is None else b.vmath("ADD", value, term)
            samples.append(value)
        for m in range(count):
            value = None
            for j, sample in enumerate(samples):
                term = b.vmath("SCALE", sample, scale=float(y_inv[m, j]))
                value = term if value is None else b.vmath("ADD", value, term)
            out[start + m] = value
    return out


def rotation_group(degree):
    """Node group rotating SH coefficients; built once per file and reused by every skin group."""
    import bpy

    from .nodeutil import Builder

    # Bump the version when the generated nodes change, so files do not keep a stale copy.
    name = f"SplatRig SH Rotation v1 (degree {degree})"
    tree = bpy.data.node_groups.get(name)
    if tree is not None:
        return tree
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    count = COEFFICIENTS[degree]
    tree.interface.new_socket("Rotation", in_out="INPUT", socket_type="NodeSocketMatrix")
    for k in range(count):
        tree.interface.new_socket(f"SH {k}", in_out="INPUT", socket_type="NodeSocketVector")
    for k in range(count):
        tree.interface.new_socket(f"SH {k}", in_out="OUTPUT", socket_type="NodeSocketVector")
    b = Builder(tree)
    coeffs = [b.group_in.outputs[f"SH {k}"] for k in range(count)]
    rotated = rotate_nodes(b, b.group_in.outputs["Rotation"], coeffs, degree)
    for k, value in enumerate(rotated):
        b.link(value, b.group_out.inputs[f"SH {k}"])
    return tree
