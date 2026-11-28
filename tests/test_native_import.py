# SPDX-License-Identifier: GPL-3.0-or-later
"""Sanity checks for the assumptions we make about Blender's native splat import."""

import tempfile
import unittest

import bpy

import helpers
from make_synthetic_splat import write_row


@helpers.skip_without_native
class NativeImportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        path = f"{self.tmp.name}/row.ply"
        write_row(path, count=10)
        bpy.ops.wm.ply_import(filepath=path)
        self.obj = bpy.context.selected_objects[0]

    def tearDown(self):
        self.tmp.cleanup()

    def test_imports_as_gaussian_splat_pointcloud(self):
        self.assertEqual(self.obj.type, "POINTCLOUD")
        self.assertEqual(self.obj.data.type, "GAUSSIAN_SPLAT")
        self.assertEqual(len(self.obj.data.points), 10)

    def test_expected_attributes(self):
        attrs = {a.name: a.data_type for a in self.obj.data.attributes}
        self.assertEqual(attrs.get("rotation"), "QUATERNION")
        self.assertEqual(attrs.get("scale"), "FLOAT_VECTOR")
        self.assertEqual(attrs.get("radiance:base"), "FLOAT4")


if __name__ == "__main__":
    unittest.main()
