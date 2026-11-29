# SPDX-License-Identifier: GPL-3.0-or-later
"""A rigged splat linked into another file, as instance and as library override."""

import os
import tempfile
import unittest

import bpy
import numpy as np

import helpers
import splat_rig
from splat_rig import layouts, rig


def setUpModule():
    splat_rig.register()


def tearDownModule():
    splat_rig.unregister()


class LibraryTest(unittest.TestCase):
    layout = layouts.KIRI  # also runs on Blender 5.1

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.character = os.path.join(self.tmp.name, "character.blend")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        collection = bpy.data.collections.new("Character")
        bpy.context.scene.collection.children.link(collection)
        splat = helpers.make_row(self.layout)
        arm = helpers.make_two_bone_armature()
        for obj in (splat, arm):
            for other in obj.users_collection:
                other.objects.unlink(obj)
            collection.objects.link(obj)
        rig.rig_splat(bpy.context, splat, arm, radius=0.04)
        self.splat_name = splat.name
        bpy.ops.wm.save_as_mainfile(filepath=self.character)
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def tearDown(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp.cleanup()

    def link(self):
        with bpy.data.libraries.load(self.character, link=True) as (_, dst):
            dst.collections = ["Character"]
        return dst.collections[0]

    def override(self):
        collection = self.link()
        bpy.context.scene.collection.children.link(collection)
        local = collection.override_hierarchy_create(bpy.context.scene, bpy.context.view_layer,
                                                     do_fully_editable=True)
        return self.local_splat(), next(o for o in local.all_objects if o.type == "ARMATURE")

    def local_splat(self):
        return next(o for o in bpy.data.objects if o.name == self.splat_name and o.library is None)

    def tip(self, splat):
        data = splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return helpers.read(data, "position", 3)[-1]

    def reopen(self):
        path = os.path.join(self.tmp.name, "shot.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)

    def test_collection_instance(self):
        collection = self.link()
        instance = bpy.data.objects.new("Character", None)
        instance.instance_type = "COLLECTION"
        instance.instance_collection = collection
        bpy.context.scene.collection.objects.link(instance)
        splat = next(o for o in collection.all_objects if o.name == self.splat_name)
        np.testing.assert_allclose(self.tip(splat), (2.0, 0.0, 0.0), atol=1e-4)

    def test_override_follows_pose_and_keeps_animation(self):
        splat, arm = self.override()
        settings = splat.splat_rig
        # The rig points at the overrides, not at the linked originals.
        self.assertEqual(settings.armature, arm)
        self.assertEqual(splat.parent, arm)
        self.assertEqual(settings.bone_frames.modifiers["Armature"].object, arm)
        for frame, degrees in ((1, 90), (10, 45)):
            helpers.pose_bend(arm, degrees)
            arm.pose.bones["lower"].keyframe_insert("rotation_euler", frame=frame)
        bpy.context.scene.frame_set(1)
        np.testing.assert_allclose(self.tip(splat), (1.0, 1.0, 0.0), atol=0.02)
        self.reopen()
        bpy.context.scene.frame_set(10)
        np.testing.assert_allclose(self.tip(self.local_splat()), (1.707, 0.707, 0.0), atol=0.02)

    def test_rig_changes_are_refused_on_linked_data(self):
        splat, _ = self.override()
        self.assertFalse(rig.is_editable(splat))
        bpy.context.view_layer.objects.active = splat
        for operator in ("edit_weights", "update_bones", "unrig"):
            self.assertFalse(getattr(bpy.ops.splat_rig, operator).poll(), operator)
        self.assertTrue(bpy.ops.splat_rig.export_ply.poll())

    def test_preserve_volume_in_override(self):
        splat, _ = self.override()
        splat.splat_rig.preserve_volume = True
        self.reopen()
        splat = self.local_splat()
        self.assertTrue(splat.splat_rig.preserve_volume)
        self.assertIn("Volume", splat.modifiers[rig.SKIN_MODIFIER].node_group.name)


if __name__ == "__main__":
    unittest.main()
