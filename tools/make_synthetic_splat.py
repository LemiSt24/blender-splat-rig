# SPDX-License-Identifier: GPL-3.0-or-later
"""Write a small synthetic 3DGS PLY file (standard INRIA layout, SH degree 3).

Usage: python tools/make_synthetic_splat.py OUT.ply [--count N]

Produces a straight row of elongated splats along +X, which makes
bending and orientation errors easy to spot when rigged with a bone chain.
"""

import argparse
import math
import struct

PROPS = (
    ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    + [f"f_rest_{i}" for i in range(45)]
    + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
)


def write_row(path, count=100, length=2.0):
    step = length / max(count - 1, 1)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        + "".join(f"property float {p}\n" for p in PROPS)
        + "end_header\n"
    )
    fmt = f"<{len(PROPS)}f"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(count):
            t = i / max(count - 1, 1)
            values = (
                [i * step, 0.0, 0.0, 0.0, 0.0, 0.0]
                + [1.5 * (1 - t) - 0.5, -0.5, 1.5 * t - 0.5]  # f_dc: red -> blue
                + [0.0] * 45
                + [3.0]  # opacity logit
                + [math.log(step * 0.8), math.log(step * 0.2), math.log(step * 0.2)]
                + [1.0, 0.0, 0.0, 0.0]  # rotation quaternion (w, x, y, z)
            )
            f.write(struct.pack(fmt, *values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    write_row(args.out, args.count)
