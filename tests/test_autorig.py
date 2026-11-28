# SPDX-License-Identifier: GPL-3.0-or-later
"""Round trip through an auto-rigger, simulated with Blender's own FBX export and import."""

import math
import os
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import helpers
import splat_rig
from splat_rig import autorig, rig


def setUpModule():
    splat_rig.register()


def tearDownModule():
    splat_rig.unregister()


def turn_bone(armature, name, world_axis, degrees):
    """Rotate a pose bone around a world space axis through its head."""
    pb = armature.pose.bones[name]
    axis = (armature.matrix_world.to_3x3().inverted() @ Vector(world_axis)).normalized()
    rest = pb.bone.matrix_local.to_quaternion()
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = rest.inverted() @ Quaternion(axis, math.radians(degrees)) @ rest


class AlignTest(unittest.TestCase):
    def test_recovers_scale_turn_and_offset(self):
        rng = np.random.default_rng(0)
        target = np.vstack([
            np.column_stack([rng.uniform(0, 2, 400), rng.normal(0, 0.05, 400), rng.uniform(0, 1.8, 400)]),
            np.column_stack([rng.uniform(0, 0.4, 100), rng.uniform(0, 0.6, 100), rng.uniform(1.2, 1.5, 100)]),
        ])
        hidden = Matrix.Translation((3, -2, 1)) @ Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Scale(0.01, 4)
        inverse = np.array(hidden.inverted())
        source = target @ inverse[:3, :3].T + inverse[:3, 3]
        matrix, error = autorig.align(source, target)
        np.testing.assert_allclose(np.array(matrix), np.array(hidden), atol=1e-3)
        self.assertLess(error, 1e-3)


class AutoRigRoundTripTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()
        self.splat = helpers.make_asymmetric_row()
        bpy.context.view_layer.objects.active = self.splat

    def tearDown(self):
        self.tmp.cleanup()

    def fake_auto_rigger(self, path, importer):
        """Rig the exported mesh, move it elsewhere, write it as FBX and import it again."""
        reference = self.splat.splat_rig.autorig_reference
        mesh = bpy.data.objects.new("Character", reference.data.copy())
        bpy.context.scene.collection.objects.link(mesh)
        arm = helpers.make_two_bone_armature()
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        mesh.select_set(True)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        arm.matrix_world = Matrix.Translation((4, 1, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Scale(0.5, 4)
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        mesh.select_set(True)
        arm.select_set(True)
        bpy.ops.export_scene.fbx(filepath=path, use_selection=True, object_types={"ARMATURE", "MESH"},
                                 add_leaf_bones=True, bake_anim=False)
        for obj in (mesh, arm):
            bpy.data.objects.remove(obj)
        before = set(bpy.data.objects)
        importer(filepath=path)
        return next(o for o in set(bpy.data.objects) - before if o.type == "ARMATURE")

    def round_trip(self, importer):
        self.assertEqual(bpy.ops.splat_rig.export_autorig(filepath=os.path.join(self.tmp.name, "out.fbx")), {"FINISHED"})
        self.assertTrue(os.path.getsize(os.path.join(self.tmp.name, "out.fbx")) > 0)
        armature = self.fake_auto_rigger(os.path.join(self.tmp.name, "rigged.fbx"), importer)

        self.splat.splat_rig.armature = armature
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.rig_autorig(), {"FINISHED"})
        self.assertFalse(self.splat.splat_rig.proxy_owned)

        turn_bone(armature, "lower", (0, 0, 1), 90)
        data = self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        tip = np.array(data.vertices[40].co)  # end of the row
        np.testing.assert_allclose(tip, (1.0, 1.0, 0.0), atol=0.03)
        return armature

    def test_round_trip_new_fbx_importer(self):
        self.round_trip(bpy.ops.wm.fbx_import)

    def test_round_trip_legacy_fbx_importer(self):
        self.round_trip(bpy.ops.import_scene.fbx)

    def test_round_trip_with_turned_export(self):
        # The file is turned to face -Y; aligning the result must undo that.
        path = os.path.join(self.tmp.name, "out.fbx")
        self.assertEqual(bpy.ops.splat_rig.export_autorig(filepath=path, facing="+X"), {"FINISHED"})
        before = set(bpy.data.objects)
        bpy.ops.wm.fbx_import(filepath=path)
        imported = next(o for o in set(bpy.data.objects) - before if o.type == "MESH")
        points = autorig.world_vertices(imported)
        # The row along +X now runs along Y.
        self.assertGreater(np.ptp(points[:, 1]), 1.8)
        self.assertLess(np.ptp(points[:, 0]), 0.7)
        matrix, error = autorig.align(points, autorig.world_vertices(self.splat.splat_rig.autorig_reference))
        self.assertLess(error, 0.01)

    def test_export_keeps_manual_edits(self):
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.edit_autorig(), {"FINISHED"})
        reference = self.splat.splat_rig.autorig_reference
        bpy.ops.object.mode_set(mode="OBJECT")
        # Stand-in for a manual fix: drop the faces of the spur.
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(reference.data)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y > 0.15], context="VERTS")
        bm.to_mesh(reference.data)
        bm.free()
        edited = len(reference.data.vertices)
        path = os.path.join(self.tmp.name, "edited.obj")
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.export_autorig(filepath=path, rebuild=False), {"FINISHED"})
        with open(path) as f:
            written = sum(1 for line in f if line.startswith("v "))
        self.assertEqual(written, edited)

    def test_rig_splat_uses_the_edited_mesh(self):
        self.assertEqual(bpy.ops.splat_rig.edit_autorig(), {"FINISHED"})
        reference = self.splat.splat_rig.autorig_reference
        bpy.ops.object.mode_set(mode="OBJECT")
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(reference.data)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y > 0.15], context="VERTS")
        # A loose edge, as left behind by deleting only faces, must not reach the proxy.
        bm.edges.new((bm.verts.new((0, 0, 0.5)), bm.verts.new((1, 0, 0.5))))
        bm.to_mesh(reference.data)
        bm.free()
        faces = len(reference.data.polygons)
        self.splat.splat_rig.armature = helpers.make_two_bone_armature()
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.rig(), {"FINISHED"})
        proxy = self.splat.splat_rig.proxy
        self.assertNotEqual(proxy, reference)
        self.assertEqual(len(proxy.data.polygons), faces)
        used = {i for e in proxy.data.edges for i in e.vertices}
        self.assertEqual(len(used), len(proxy.data.vertices))
        self.assertFalse(any(e.is_loose for e in proxy.data.edges))
        self.assertTrue(self.splat.splat_rig.proxy_owned)
        rig.unrig(self.splat)
        self.assertIn(reference.name, bpy.data.objects)

    def test_obj_export(self):
        path = os.path.join(self.tmp.name, "out.obj")
        self.assertEqual(bpy.ops.splat_rig.export_autorig(filepath=path), {"FINISHED"})
        self.assertTrue(os.path.getsize(path) > 0)

    def test_unrig_keeps_the_auto_rig_mesh(self):
        armature = self.round_trip(bpy.ops.wm.fbx_import)
        mesh = self.splat.splat_rig.proxy
        rig.unrig(self.splat)
        self.assertIn(mesh.name, bpy.data.objects)
        self.assertNotIn("SplatRig Rest", mesh.modifiers)
        self.assertIn(armature.name, bpy.data.objects)

    def test_apply_animation_from_second_download(self):
        armature = self.round_trip(bpy.ops.wm.fbx_import)
        armature.pose.bones["lower"].rotation_quaternion = (1, 0, 0, 0)
        # A second "download": same bones, with an action that bends the lower bone.
        source = armature.copy()
        source.data = armature.data.copy()
        source.animation_data_clear()
        bpy.context.scene.collection.objects.link(source)
        for frame, degrees in ((1, 0), (10, 90)):
            turn_bone(source, "lower", (0, 0, 1), degrees)
            source.pose.bones["lower"].keyframe_insert("rotation_quaternion", frame=frame)
        bpy.context.view_layer.objects.active = self.splat
        source_name = source.name
        self.assertEqual(bpy.ops.splat_rig.apply_animation(source=source_name), {"FINISHED"})
        self.assertNotIn(source_name, bpy.data.objects)
        bpy.context.scene.frame_set(10)
        data = self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        np.testing.assert_allclose(np.array(data.vertices[40].co), (1.0, 1.0, 0.0), atol=0.03)

    def test_apply_animation_with_different_rest_pose(self):
        # Like a T-pose animation on an A-pose character: the source's lower bone
        # points up at rest. Its pose must arrive as the same world direction.
        armature = self.round_trip(bpy.ops.wm.fbx_import)
        armature.pose.bones["lower"].rotation_quaternion = (1, 0, 0, 0)
        source = armature.copy()
        source.data = armature.data.copy()
        source.animation_data_clear()
        bpy.context.scene.collection.objects.link(source)
        bpy.context.view_layer.objects.active = source
        bpy.ops.object.mode_set(mode="EDIT")
        lower = source.data.edit_bones["lower"]
        up = (source.matrix_world.to_3x3().inverted() @ Vector((0, 0, 1))).normalized() * lower.length
        lower.use_connect = False
        lower.tail = lower.head + up
        bpy.ops.object.mode_set(mode="OBJECT")
        for frame, degrees in ((1, 0), (10, -90)):
            turn_bone(source, "lower", (1, 0, 0), degrees)  # up, then turned to +Y
            source.pose.bones["lower"].keyframe_insert("rotation_quaternion", frame=frame)
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.apply_animation(source=source.name), {"FINISHED"})
        bpy.context.scene.frame_set(10)
        data = self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        np.testing.assert_allclose(np.array(data.vertices[40].co), (1.0, 1.0, 0.0), atol=0.03)


if __name__ == "__main__":
    unittest.main()
