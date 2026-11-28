# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Mixamo round trip; runs only when the local test files exist (test_data is not in git).

Expected files:
    test_data/soldier/scene.ply
    test_data/autorig/soldier_for_autorig_rigged.fbx  (Mixamo result for the soldier, exported facing +X)
"""

import os
import tempfile
import unittest

import bpy
import numpy as np

import splat_rig
from splat_rig import importer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLAT = os.path.join(ROOT, "test_data", "soldier", "scene.ply")
RIGGED = os.path.join(ROOT, "test_data", "autorig", "soldier_for_autorig_rigged.fbx")


def setUpModule():
    splat_rig.register()


def tearDownModule():
    splat_rig.unregister()


def positions(data):
    out = np.empty(len(data.attributes["position"].data) * 3, dtype=np.float32)
    data.attributes["position"].data.foreach_get("vector", out)
    return out.reshape(-1, 3)


@unittest.skipUnless(os.path.exists(SPLAT) and os.path.exists(RIGGED), "local Mixamo test files missing")
@unittest.skipUnless(importer.has_native_splats(), "native splats need Blender 5.3+")
class MixamoSoldierTest(unittest.TestCase):
    def test_rig_with_mixamo_result(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        splat = importer.import_splat(bpy.context, SPLAT, upright=True)
        bpy.context.view_layer.objects.active = splat
        with tempfile.TemporaryDirectory() as tmp:
            bpy.ops.splat_rig.export_autorig(filepath=os.path.join(tmp, "ref.fbx"), facing="+X")
        before = set(bpy.data.objects)
        bpy.ops.wm.fbx_import(filepath=RIGGED)
        armature = next(o for o in set(bpy.data.objects) - before if o.type == "ARMATURE")
        splat.splat_rig.armature = armature
        bpy.context.view_layer.objects.active = splat
        self.assertEqual(bpy.ops.splat_rig.rig_autorig(), {"FINISHED"})

        # Mixamo keeps the uploaded pose as rest pose, so nothing may move before posing.
        evaluated = splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        np.testing.assert_allclose(positions(evaluated), positions(splat.data), atol=1e-4)

        armature.pose.bones["mixamorig:LeftForeArm"].rotation_mode = "XYZ"
        armature.pose.bones["mixamorig:LeftForeArm"].rotation_euler = (0.0, 0.0, 1.2)
        evaluated = splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        moved = np.linalg.norm(positions(evaluated) - positions(splat.data), axis=1)
        self.assertGreater(moved.max(), 0.1)  # the forearm moves
        self.assertLess(np.median(moved), 1e-3)  # most of the body does not


if __name__ == "__main__":
    unittest.main()
