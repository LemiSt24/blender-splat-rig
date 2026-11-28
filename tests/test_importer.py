# SPDX-License-Identifier: GPL-3.0-or-later

import math
import tempfile
import unittest

import bpy
import numpy as np

import helpers
from make_synthetic_splat import write_row
from splat_rig import importer


class ImporterTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return f"{self.tmp.name}/{name}"

    def test_classify(self):
        write_row(self.path("std.ply"), count=5)
        write_row(self.path("ss.ply"), count=5, supersplat=True)
        self.assertEqual(importer.classify(self.path("std.ply")), "standard")
        self.assertEqual(importer.classify(self.path("ss.ply")), "convertible")

    def test_compressed_is_rejected(self):
        with open(self.path("c.ply"), "wb") as f:
            f.write(b"ply\nformat binary_little_endian 1.0\nelement chunk 1\nproperty float min_x\n"
                    b"element vertex 1\nproperty uint packed_position\nend_header\n")
        with self.assertRaisesRegex(importer.SplatFormatError, "Compressed"):
            importer.classify(self.path("c.ply"))

    @helpers.skip_without_native
    def test_supersplat_variant_imports_as_splat(self):
        write_row(self.path("soldier.ply"), count=5, supersplat=True)
        obj = importer.import_splat(bpy.context, self.path("soldier.ply"))
        self.assertEqual(obj.data.type, "GAUSSIAN_SPLAT")
        self.assertEqual(obj.name, "soldier")
        alpha = np.array([v.vector[3] for v in obj.data.attributes["radiance:base"].data])
        expected = 1.0 / (1.0 + math.exp(-3.0))  # generator writes logit 3.0
        np.testing.assert_allclose(alpha, expected, atol=1e-5)

    @helpers.skip_without_native
    def test_upright_rotates_object_not_data(self):
        write_row(self.path("row.ply"), count=5)
        obj = importer.import_splat(bpy.context, self.path("row.ply"), upright=True)
        self.assertAlmostEqual(obj.rotation_euler.x, -math.pi / 2, places=5)
        self.assertEqual(tuple(obj.data.attributes["rotation"].data[0].value), (1.0, 0.0, 0.0, 0.0))

    @unittest.skipIf(helpers.HAS_NATIVE_SPLATS, "only relevant before Blender 5.3")
    def test_clear_error_without_native_splats(self):
        write_row(self.path("row.ply"), count=5)
        with self.assertRaisesRegex(importer.SplatFormatError, "5.3"):
            importer.import_splat(bpy.context, self.path("row.ply"))


if __name__ == "__main__":
    unittest.main()
