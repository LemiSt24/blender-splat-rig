# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end workflow: rig a synthetic splat row with a two bone chain."""

import math
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import helpers
import splat_rig
from splat_rig import frames, layouts, live, proxy, rig, skinning, weight_view, weights


def setUpModule():
    splat_rig.register()


def tearDownModule():
    splat_rig.unregister()


class RigWorkflowTests:
    """Mixin; subclasses set ``layout``."""

    layout = None

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.splat = helpers.make_row(self.layout)
        self.prepare()
        self.arm = helpers.make_two_bone_armature()
        # The row is sparse (5 cm spacing), so pick a radius that closes the gaps.
        self.info = rig.rig_splat(bpy.context, self.splat, self.arm, radius=0.04)

    def prepare(self):
        pass

    def evaluated(self):
        return self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data

    def rest_x(self):
        return helpers.read(self.splat.data, "position", 3)[:, 0]

    def test_proxy_is_one_closed_island(self):
        self.assertEqual(self.info["islands"], 1)
        labels = proxy.island_labels(self.splat.splat_rig.proxy.data)
        self.assertEqual(len(np.unique(labels)), 1)

    def test_weights_follow_bones(self):
        x = self.rest_x()
        upper = helpers.weight_of(self.splat.data, 0)
        lower = helpers.weight_of(self.splat.data, 1)
        self.assertTrue(np.all(upper[x < 0.6] > 0.9))
        self.assertTrue(np.all(lower[x > 1.4] > 0.9))

    def test_pose_bends_splats(self):
        helpers.pose_bend(self.arm)
        tip = helpers.read(self.evaluated(), "position", 3)[-1]
        np.testing.assert_allclose(tip, (1.0, 1.0, 0.0), atol=0.02)

    def test_every_pose_change_is_picked_up(self):
        # Regression: with the Bone Info node the splat sometimes kept the previous pose.
        for step in range(1, 13):
            angle = math.radians(7.5 * step)
            helpers.pose_bend(self.arm, math.degrees(angle))
            tip = helpers.read(self.evaluated(), "position", 3)[-1]
            np.testing.assert_allclose(tip, (1 + math.cos(angle), math.sin(angle), 0.0), atol=0.02)

    def test_two_splats_on_one_armature(self):
        second = helpers.make_row(self.layout)  # same place, so it gets the same weights
        rig.rig_splat(bpy.context, second, self.arm, radius=0.04)
        rig.update_bones(bpy.context, self.splat)  # must not disturb the other splat
        helpers.pose_bend(self.arm)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in (self.splat, second):
            tip = helpers.read(obj.evaluated_get(depsgraph).data, "position", 3)[-1]
            np.testing.assert_allclose(tip, (1.0, 1.0, 0.0), atol=0.02, err_msg=obj.name)

    def test_painting_updates_splat_weights(self):
        proxy_obj = self.splat.splat_rig.proxy
        live.start(self.splat)
        # Simulate a stroke: give the whole proxy to the lower bone.
        everything = list(range(len(proxy_obj.data.vertices)))
        proxy_obj.vertex_groups["upper"].remove(everything)
        proxy_obj.vertex_groups["lower"].add(everything, 1.0, "REPLACE")
        proxy_obj.data.update()
        bpy.context.evaluated_depsgraph_get()
        live.flush()
        live.stop(self.splat)
        np.testing.assert_allclose(helpers.weight_of(self.splat.data, 1), 1.0, atol=1e-6)

    def give_proxy_to(self, bone):
        proxy_obj = self.splat.splat_rig.proxy
        everything = list(range(len(proxy_obj.data.vertices)))
        for group in proxy_obj.vertex_groups:
            group.remove(everything)
        proxy_obj.vertex_groups[bone].add(everything, 1.0, "REPLACE")
        proxy_obj.data.update()
        bpy.context.evaluated_depsgraph_get()
        live.flush()

    def test_weights_changed_outside_painting_reach_splat(self):
        # E.g. weight paint mode entered on the proxy directly, or the vertex group tools in edit mode.
        live.sync(self.splat)  # remembers the current proxy weights
        self.give_proxy_to("lower")
        np.testing.assert_allclose(helpers.weight_of(self.splat.data, 1), 1.0, atol=1e-6)
        live._history.clear()  # like a file opened again: all splats are recomputed
        self.give_proxy_to("upper")
        np.testing.assert_allclose(helpers.weight_of(self.splat.data, 0), 1.0, atol=1e-6)

    def test_geometry_added_to_proxy_is_mapped(self):
        # E.g. a thin part the proxy missed, like an antenna: model it into the proxy, assign a bone.
        proxy_obj = self.splat.splat_rig.proxy
        tip = helpers.read(self.splat.data, "position", 3)[-1]
        self.assertGreater(helpers.weight_of(self.splat.data, 1)[-1], 0.9)
        bm = bmesh.new()
        bm.from_mesh(proxy_obj.data)
        first = len(bm.verts)
        bmesh.ops.create_cube(bm, size=0.02, matrix=Matrix.Translation(Vector(tip)))
        bm.to_mesh(proxy_obj.data)
        bm.free()
        added = list(range(first, len(proxy_obj.data.vertices)))
        proxy_obj.vertex_groups["upper"].add(added, 1.0, "REPLACE")
        proxy_obj.data.update()
        bpy.context.evaluated_depsgraph_get()
        live.flush()
        self.assertGreater(helpers.weight_of(self.splat.data, 0)[-1], 0.99)
        corners = helpers.read(self.splat.data, weights.corner_attribute(0)).astype(int)
        self.assertIn(corners[-1], added)

    def test_blender_weight_tools_update_splat(self):
        before = helpers.weight_of(self.splat.data, 1).copy()
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.edit_weights(), {"FINISHED"})
        bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=1.0, repeat=20)
        bpy.context.evaluated_depsgraph_get()
        live.flush()
        self.assertGreater(np.abs(helpers.weight_of(self.splat.data, 1) - before).max(), 0.01)
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=1)
        bpy.context.evaluated_depsgraph_get()
        live.flush()
        # One bone per proxy vertex: splats only blend across the faces where the bones meet.
        upper, lower = helpers.weight_of(self.splat.data, 0), helpers.weight_of(self.splat.data, 1)
        self.assertGreater(np.mean((upper > 0.99) | (lower > 0.99)), 0.8)
        bpy.ops.splat_rig.finish_weights()

    def dc_colors(self):
        """Displayed DC color (0.5 + C0 f_dc) of every splat after all modifiers."""
        data = self.evaluated()
        if self.layout == layouts.NATIVE:
            attribute = data.attributes["radiance:base"]
            key = "color" if attribute.data_type == "FLOAT_COLOR" else "vector"
            raw = np.empty(len(attribute.data) * 4, dtype=np.float32)
            attribute.data.foreach_get(key, raw)
            dc = raw.reshape(-1, 4)[:, :3]
        else:
            dc = np.column_stack([helpers.read(data, name) for name in weight_view.KIRI_DC])
        return 0.5 + weight_view.SH_C0 * dc

    def assert_colors(self, colors, expected):
        self.assertGreater(len(colors), 0)
        np.testing.assert_allclose(colors, np.broadcast_to(expected, colors.shape), atol=1e-4)

    def test_painting_shows_weights_on_splats(self):
        rest = self.dc_colors()
        x = self.rest_x()
        proxy_obj = self.splat.splat_rig.proxy
        proxy_obj.vertex_groups.active_index = proxy_obj.vertex_groups["upper"].index
        proxy_obj.display_type = "TEXTURED"  # like a mesh from an auto-rigger
        live.start(self.splat)
        self.assertIn(weight_view.VIEW_MODIFIER, self.splat.modifiers)
        self.assertEqual(proxy_obj.display_type, "WIRE")  # only a wireframe in front of the splats
        red, blue = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
        self.assert_colors(self.dc_colors()[x < 0.6], red)  # weight 1
        self.assert_colors(self.dc_colors()[x > 1.4], blue)  # weight 0
        # Ctrl+click on another bone changes the active group; the view follows.
        proxy_obj.vertex_groups.active_index = proxy_obj.vertex_groups["lower"].index
        self.assertTrue(weight_view.update(self.splat))
        self.assert_colors(self.dc_colors()[x > 1.4], red)
        self.splat.splat_rig.show_weights = False
        np.testing.assert_allclose(self.dc_colors(), rest, atol=1e-6)
        self.splat.splat_rig.show_weights = True
        live.stop(self.splat)
        self.assertNotIn(weight_view.VIEW_MODIFIER, self.splat.modifiers)
        self.assertEqual(proxy_obj.display_type, "TEXTURED")
        np.testing.assert_allclose(self.dc_colors(), rest, atol=1e-6)

    def test_undo_back_into_painting_restarts_live_updates(self):
        # Like undoing Done Painting: weight paint mode is back, the add-on's own state is not.
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.edit_weights(), {"FINISHED"})
        live._painting.clear()
        live._on_undo()
        self.assertTrue(live.is_painting(self.splat))
        self.assertIn(weight_view.VIEW_MODIFIER, self.splat.modifiers)
        bpy.ops.splat_rig.finish_weights()

    def test_undo_out_of_painting_cleans_up(self):
        # Like undoing Paint Weights: object mode is back, but the add-on still thinks it paints.
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.edit_weights(), {"FINISHED"})
        bpy.ops.object.mode_set(mode="OBJECT")
        live._on_undo()
        self.assertFalse(live.is_painting(self.splat))
        self.assertNotIn(weight_view.VIEW_MODIFIER, self.splat.modifiers)

    def test_leaving_paint_mode_without_done_painting(self):
        bpy.context.view_layer.objects.active = self.splat
        self.assertEqual(bpy.ops.splat_rig.edit_weights(), {"FINISHED"})
        bpy.ops.object.mode_set(mode="OBJECT")  # e.g. Ctrl+Tab
        live._follow_active_group()
        self.assertFalse(live.is_painting(self.splat))
        self.assertNotIn(weight_view.VIEW_MODIFIER, self.splat.modifiers)

    def test_finish_painting_returns_to_splat(self):
        proxy_obj = self.splat.splat_rig.proxy
        self.assertEqual(rig.splat_of_proxy(proxy_obj), self.splat)
        bpy.context.view_layer.objects.active = proxy_obj
        self.assertEqual(bpy.ops.splat_rig.finish_weights(), {"FINISHED"})
        self.assertEqual(bpy.context.view_layer.objects.active, self.splat)

    def test_update_bones_keeps_rig_working(self):
        rig.update_bones(bpy.context, self.splat)
        self.test_pose_bends_splats()

    def joint_volumes(self):
        """Volume (product of the radii) of the splats shared by both bones, relative to rest."""
        upper, lower = helpers.weight_of(self.splat.data, 0), helpers.weight_of(self.splat.data, 1)
        shared = (upper > 0.3) & (lower > 0.3)
        self.assertGreater(shared.sum(), 0)
        _, rest = helpers.rotation_scale(self.splat.data, self.layout)
        _, posed = helpers.rotation_scale(self.evaluated(), self.layout)
        return np.prod(posed[shared], axis=1) / np.prod(rest[shared], axis=1)

    def test_preserve_volume_keeps_twisted_joint(self):
        # A soft blend around the joint, independent of the automatic weights.
        t = np.clip((self.rest_x() - 0.8) / 0.4, 0.0, 1.0)
        helpers.write_influences(self.splat, [1.0 - t, t])
        helpers.pose_twist(self.arm, "lower", 180)
        self.assertLess(self.joint_volumes().min(), 0.5)  # linear blending collapses ("candy wrapper")
        self.splat.splat_rig.preserve_volume = True
        self.assertIn("Volume", self.splat.modifiers[rig.SKIN_MODIFIER].node_group.name)
        np.testing.assert_allclose(self.joint_volumes(), 1.0, atol=0.05)
        self.splat.splat_rig.preserve_volume = False
        self.assertLess(self.joint_volumes().min(), 0.5)

    def test_preserve_volume_on_a_rig_from_an_older_version(self):
        # Bone frames from before rows and rest matrices were stored.
        bone_frames = self.splat.splat_rig.bone_frames
        bone_frames.data.attributes.remove(bone_frames.data.attributes[frames.REST_ATTRIBUTE])
        del bone_frames[frames.VERSION]
        self.splat.splat_rig.preserve_volume = True
        self.assertTrue(frames.is_current(self.splat.splat_rig.bone_frames))
        self.assertIn(frames.REST_ATTRIBUTE, self.splat.splat_rig.bone_frames.data.attributes)
        self.test_pose_bends_splats()

    def test_stores_only_the_strongest_influences(self):
        names = {a.name for a in self.splat.data.attributes}
        self.assertTrue(set(weights.all_attributes()) <= names)
        self.assertFalse(any(name.startswith("w:") for name in names))

    def test_unrig_cleans_up(self):
        proxy_name = self.splat.splat_rig.proxy.name
        frames_name = self.splat.splat_rig.bone_frames.name
        rig.unrig(self.splat)
        self.assertNotIn(frames_name, bpy.data.objects)
        self.assertFalse(rig.is_rigged(self.splat))
        self.assertNotIn(proxy_name, bpy.data.objects)
        self.assertIsNone(self.splat.parent)
        self.assertFalse(any(m.name.startswith("SplatRig") for m in self.splat.modifiers))
        self.assertFalse(any(a.name.startswith("splat_rig_") for a in self.splat.data.attributes))


@helpers.skip_without_native
class NativeRigWorkflowTest(RigWorkflowTests, unittest.TestCase):
    layout = layouts.NATIVE


class KiriRigWorkflowTest(RigWorkflowTests, unittest.TestCase):
    layout = layouts.KIRI

    def prepare(self):
        helpers.add_fake_kiri_render(self.splat)

    def evaluated(self):
        # Read the deformed points, not the render geometry KIRI's modifier builds.
        render = self.splat.modifiers["KIRI_3DGS_Render_GN"]
        render.show_viewport = False
        try:
            return super().evaluated()
        finally:
            render.show_viewport = True

    def test_rig_modifiers_run_before_render(self):
        names = [m.name for m in self.splat.modifiers]
        expected = [rig.SKIN_MODIFIER, "KIRI_3DGS_Render_GN"]
        self.assertEqual(names, expected)

    def test_render_geometry_follows_pose(self):
        helpers.pose_bend(self.arm)
        data = self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        positions = np.array([v.co[:] for v in data.vertices])
        self.assertEqual(len(positions), 8 * len(self.splat.data.vertices))
        np.testing.assert_allclose(positions.max(axis=0)[1], 1.0, atol=0.03)


class ProxyRadiusTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.splat = helpers.make_row(layouts.NATIVE)  # 2 long, smallest radius 0.004
        self.splat.splat_rig.armature = helpers.make_two_bone_armature()
        bpy.context.view_layer.objects.active = self.splat
        self.splat.select_set(True)

    def test_note_when_radius_is_raised(self):
        self.splat.splat_rig.proxy_radius = 0.001
        note = splat_rig.operators._radius_note(bpy.context, self.splat)
        self.assertIn("raised to 4", note)
        self.splat.splat_rig.proxy_radius = 0.04
        self.assertEqual(splat_rig.operators._radius_note(bpy.context, self.splat), "")

    def test_empty_proxy_is_reported(self):
        # The row's splats are 5 cm apart: spheres of 4 mm leave no volume.
        self.splat.splat_rig.proxy_radius = 0.001
        with self.assertRaisesRegex(RuntimeError, "proxy came out empty"):
            bpy.ops.splat_rig.rig()
        self.assertFalse(rig.is_rigged(self.splat))


if __name__ == "__main__":
    unittest.main()
