# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference implementation of the SH rotation (no Blender data involved)."""

import unittest

import numpy as np

from splat_rig import sh


def evaluate(coeffs, dirs):
    out = 0.0
    for l, start, count in sh.band_ranges(3):
        basis = np.array(sh.band_basis(l, dirs[:, 0], dirs[:, 1], dirs[:, 2])).T
        out = out + basis @ coeffs[start:start + count]
    return out


class ShRotationTest(unittest.TestCase):
    def test_rotated_color_matches_rotated_view(self):
        rng = np.random.default_rng(3)
        coeffs = rng.normal(size=(15, 3))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation *= np.sign(np.linalg.det(rotation))
        turned = sh.rotate_numpy(coeffs, rotation)
        dirs = rng.normal(size=(100, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        # The turned splat seen from R d looks like the original seen from d.
        np.testing.assert_allclose(evaluate(turned, dirs @ rotation.T), evaluate(coeffs, dirs), atol=1e-10)

    def test_sample_directions_are_well_conditioned(self):
        for l in (1, 2, 3):
            _, y_inv = sh.sample_directions(l)
            self.assertLess(np.linalg.cond(y_inv), 10.0)


if __name__ == "__main__":
    unittest.main()
