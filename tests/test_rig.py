# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end workflow: rig a synthetic splat row with a two bone chain."""

import math
import tempfile
import unittest

import bpy
import numpy as np

import splat_rig
from make_synthetic_splat import write_row
from splat_rig import proxy, rig, skinning


def read(data, name, width=1):
    attr = data.attributes[name]
    out = np.empty(len(attr.data) * width, dtype=np.float32)
    attr.data.foreach_get("vector" if width == 3 else "value", out)
    return out.reshape(-1, width) if width > 1 else out


class RigWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        splat_rig.register()

    @classmethod
    def tearDownClass(cls):
        splat_rig.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with tempfile.TemporaryDirectory() as tmp:
            write_row(f"{tmp}/row.ply", count=41, length=2.0)
            bpy.ops.wm.ply_import(filepath=f"{tmp}/row.ply")
        self.splat = bpy.context.selected_objects[0]

        arm_data = bpy.data.armatures.new("Arm")
        self.arm = bpy.data.objects.new("Arm", arm_data)
        bpy.context.scene.collection.objects.link(self.arm)
        bpy.context.view_layer.objects.active = self.arm
        bpy.ops.object.mode_set(mode="EDIT")
        upper = arm_data.edit_bones.new("upper")
        upper.head, upper.tail = (0, 0, 0), (1, 0, 0)
        lower = arm_data.edit_bones.new("lower")
        lower.head, lower.tail = (1, 0, 0), (2, 0, 0)
        lower.parent = upper
        lower.use_connect = True
        bpy.ops.object.mode_set(mode="OBJECT")
        # The row is sparse (5 cm spacing), so pick a radius that closes the gaps.
        self.info = rig.rig_splat(bpy.context, self.splat, self.arm, radius=0.04)

    def evaluated(self):
        return self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data

    def test_proxy_is_one_closed_island(self):
        self.assertEqual(self.info["islands"], 1)
        labels = proxy.island_labels(self.splat.splat_rig.proxy.data)
        self.assertEqual(len(np.unique(labels)), 1)

    def test_live_weights_follow_bones(self):
        data = self.evaluated()
        x = read(self.splat.data, "position", 3)[:, 0]
        upper = read(data, skinning.weight_attribute_name("upper"))
        lower = read(data, skinning.weight_attribute_name("lower"))
        self.assertTrue(np.all(upper[x < 0.6] > 0.9))
        self.assertTrue(np.all(lower[x > 1.4] > 0.9))

    def test_pose_bends_splats(self):
        pb = self.arm.pose.bones["lower"]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0, 0, math.radians(90))
        tip = read(self.evaluated(), "position", 3)[-1]
        np.testing.assert_allclose(tip, (1.0, 1.0, 0.0), atol=0.02)

    def test_update_bones_keeps_rig_working(self):
        rig.update_bones(self.splat)
        rig.set_live_weights(self.splat, True)
        x = read(self.splat.data, "position", 3)[:, 0]
        lower = read(self.evaluated(), skinning.weight_attribute_name("lower"))
        self.assertTrue(np.all(lower[x > 1.4] > 0.9))
        self.test_pose_bends_splats()

    def test_bake_keeps_result_and_disables_transfer(self):
        live = read(self.evaluated(), skinning.weight_attribute_name("upper"))
        self.assertEqual(rig.bake_weights(bpy.context, self.splat), 2)
        self.assertFalse(self.splat.modifiers[rig.WEIGHTS_MODIFIER].show_viewport)
        baked = read(self.splat.data, skinning.weight_attribute_name("upper"))
        np.testing.assert_allclose(baked, live, atol=1e-6)

    def test_unrig_cleans_up(self):
        proxy_name = self.splat.splat_rig.proxy.name
        rig.unrig(self.splat)
        self.assertFalse(rig.is_rigged(self.splat))
        self.assertNotIn(proxy_name, bpy.data.objects)
        self.assertIsNone(self.splat.parent)
        self.assertFalse(any(a.name.startswith(skinning.WEIGHT_PREFIX) for a in self.splat.data.attributes))


if __name__ == "__main__":
    unittest.main()
