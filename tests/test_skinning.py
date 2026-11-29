# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare the Geometry Nodes skinning against Blender's Armature modifier."""

import math
import unittest

import bpy
import numpy as np
from mathutils import Euler

import helpers
from splat_rig import frames, layouts, sh, skinning
from splat_rig.nodeutil import set_modifier_input


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def covariances(rot, scale):
    out = []
    for q, s in zip(rot, scale):
        rs = quat_to_matrix(q) @ np.diag(s)
        out.append(rs @ rs.T)
    return np.array(out)


class SkinningTests:
    """Mixin; subclasses set ``layout``."""

    layout = None
    preserve_volume = False

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.splat = helpers.make_row(self.layout)
        self.arm = helpers.make_two_bone_armature()

        pos = helpers.read(self.splat.data, "position", 3)
        self.rest_pos = pos.copy()
        self.rest_rot, self.rest_scale = helpers.rotation_scale(self.splat.data, self.layout)
        t = np.clip((pos[:, 0] - 0.8) / 0.4, 0.0, 1.0)  # blend zone around the joint
        self.weights = {"upper": 1.0 - t, "lower": t}
        helpers.write_influences(self.splat, [self.weights["upper"], self.weights["lower"]])

        group = skinning.build_skinning_group("SplatSkin", self.layout, preserve_volume=self.preserve_volume)
        self.mod = self.splat.modifiers.new("Skin", "NODES")
        self.mod.node_group = group
        self.bone_frames = frames.build_frames(self.splat, self.arm, ["upper", "lower"])
        set_modifier_input(self.mod, "Bone Frames", self.bone_frames)

    def reference(self, return_axes=False):
        """Ground truth from Blender's Armature modifier.

        Skinning is affine per point, so deforming the splat center plus the
        tips of its three scaled axes (all with the same weights) yields the
        exact deformed axes, and with them the deformed covariance.
        """
        bpy.context.view_layer.update()
        n = len(self.rest_pos)
        axes = np.array([quat_to_matrix(q) @ np.diag(s) for q, s in zip(self.rest_rot, self.rest_scale)])
        verts = np.concatenate([self.rest_pos[:, None], self.rest_pos[:, None] + axes.transpose(0, 2, 1)], axis=1)
        mesh = bpy.data.meshes.new("Reference")
        mesh.from_pydata(verts.reshape(-1, 3).tolist(), [], [])
        ref = bpy.data.objects.new("Reference", mesh)
        bpy.context.scene.collection.objects.link(ref)
        ref.matrix_world = self.splat.matrix_world
        for bone, w in self.weights.items():
            group = ref.vertex_groups.new(name=bone)
            for i in range(n):
                group.add([4 * i + k for k in range(4)], float(w[i]), "REPLACE")
        armature_mod = ref.modifiers.new("Armature", "ARMATURE")
        armature_mod.object = self.arm
        armature_mod.use_deform_preserve_volume = self.preserve_volume

        dg = bpy.context.evaluated_depsgraph_get()
        out = np.array([v.co[:] for v in ref.evaluated_get(dg).data.vertices]).reshape(n, 4, 3)
        bpy.data.objects.remove(ref)
        pos = out[:, 0]
        deformed_axes = out[:, 1:] - out[:, :1]  # rows are the deformed axes
        cov = np.einsum("nki,nkj->nij", deformed_axes, deformed_axes)
        if return_axes:
            return pos, cov, deformed_axes
        return pos, cov

    def evaluate(self):
        dg = bpy.context.evaluated_depsgraph_get()
        data = self.splat.evaluated_get(dg).data
        if self.layout == layouts.NATIVE:
            self.assertEqual(data.type, "GAUSSIAN_SPLAT")
        return helpers.read(data, "position", 3), covariances(*helpers.rotation_scale(data, self.layout))

    def check(self, atol_pos=1e-5, atol_cov=1e-7):
        ref_pos, ref_cov = self.reference()
        pos, cov = self.evaluate()
        np.testing.assert_allclose(pos, ref_pos, atol=atol_pos)
        np.testing.assert_allclose(cov, ref_cov, atol=atol_cov)
        return np.abs(pos - ref_pos).max()

    def test_rest_pose_is_identity(self):
        pos, cov = self.evaluate()
        np.testing.assert_allclose(pos, self.rest_pos, atol=1e-5)
        np.testing.assert_allclose(cov, covariances(self.rest_rot, self.rest_scale), atol=1e-7)

    def test_bend(self):
        self.arm.pose.bones["lower"].rotation_mode = "XYZ"
        self.arm.pose.bones["lower"].rotation_euler = (0, 0, math.radians(90))
        self.check()

    def test_twist_and_scale(self):
        upper = self.arm.pose.bones["upper"]
        upper.rotation_mode = "XYZ"
        upper.rotation_euler = Euler((math.radians(30), 0, math.radians(-20)))
        upper.scale = (1.5, 1.0, 0.7)
        self.arm.pose.bones["lower"].rotation_mode = "XYZ"
        self.arm.pose.bones["lower"].rotation_euler = (math.radians(45), 0, math.radians(60))
        self.check()

    def test_twist(self):
        # A strong twist of the lower bone around its own axis (the "candy wrapper" case).
        helpers.pose_twist(self.arm, "lower", 150)
        self.check()

    def test_scaled_armature_object(self):
        # FBX imports from Mixamo come with an object scale of 0.01.
        self.arm.scale = (0.5, 0.5, 0.5)
        bpy.context.view_layer.update()
        self.bone_frames = frames.build_frames(self.splat, self.arm, ["upper", "lower"], existing=self.bone_frames)
        set_modifier_input(self.mod, "Bone Frames", self.bone_frames)
        helpers.pose_twist(self.arm, "lower", 120)
        helpers.pose_bend(self.arm, 50)
        self.check()

    def test_bbones(self):
        # B-bones (e.g. Rigify's DEF bones) bend along their length: one bone frame row per segment.
        for bone in self.arm.data.bones:
            bone.bbone_segments = 8
        self.bone_frames = frames.build_frames(self.splat, self.arm, ["upper", "lower"], existing=self.bone_frames)
        set_modifier_input(self.mod, "Bone Frames", self.bone_frames)
        helpers.write_influences(self.splat, [self.weights["upper"], self.weights["lower"]], self.bone_frames)
        self.arm.pose.bones["lower"].rotation_mode = "XYZ"
        self.arm.pose.bones["lower"].rotation_euler = (0, math.radians(60), math.radians(70))
        # Each row measures the deformation around its center; 1 m bones with 8 segments are
        # coarse, real B-bones (Rigify: 1 to 2 cm per segment) come much closer.
        self.check(atol_pos=3e-3, atol_cov=2e-4)

    def test_armature_object_moved(self):
        self.arm.location = (0.3, -0.2, 0.5)
        self.arm.rotation_euler = (0, 0, math.radians(25))
        self.arm.pose.bones["lower"].rotation_mode = "XYZ"
        self.arm.pose.bones["lower"].rotation_euler = (0, 0, math.radians(90))
        self.check()

    def test_many_bones(self):
        # 30 bones, each splat blends its two nearest: only the stored influences matter.
        chain = helpers.make_chain_armature(30)
        x = self.rest_pos[:, 0]
        centers = (np.arange(30) + 0.5) * (2.0 / 30)
        per_bone = [np.clip(1.0 - np.abs(x - c) / (2.0 / 30), 0.0, 1.0) for c in centers]
        helpers.write_influences(self.splat, per_bone)
        self.weights = {f"b{i:02d}": w for i, w in enumerate(per_bone)}
        self.arm = chain
        bone_frames = frames.build_frames(self.splat, chain, list(self.weights), existing=self.bone_frames)
        set_modifier_input(self.mod, "Bone Frames", bone_frames)
        for i, pb in enumerate(chain.pose.bones):
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (math.radians(2 * i), 0, math.radians(5))
        self.check()

    def test_sh_turns_with_local_rotation(self):
        coeffs = helpers.set_random_sh(self.splat, self.layout)
        skinning.build_skinning_group("SplatSkin", self.layout, sh_degree=3, preserve_volume=self.preserve_volume)
        # Like rig.update_bones: setting the input again makes Blender rebuild the dependencies.
        set_modifier_input(self.mod, "Bone Frames", self.bone_frames)
        upper = self.arm.pose.bones["upper"]
        upper.rotation_mode = "XYZ"
        upper.rotation_euler = Euler((math.radians(30), 0, math.radians(-20)))
        upper.scale = (1.3, 1.0, 0.8)
        helpers.pose_bend(self.arm, 70)

        # Local deformation A from the reference axes: deformed axes = A (R S).
        _, _, ref_axes = self.reference(return_axes=True)
        rest_axes = np.array([quat_to_matrix(q) @ np.diag(s) for q, s in zip(self.rest_rot, self.rest_scale)])
        expected = []
        for axes_after, axes_before, c in zip(ref_axes, rest_axes, coeffs):
            a = axes_after.T @ np.linalg.inv(axes_before)
            u, _, vt = np.linalg.svd(a)
            expected.append(sh.rotate_numpy(c.astype(np.float64), u @ vt))
        data = self.splat.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        np.testing.assert_allclose(helpers.read_sh(data, self.layout), np.array(expected), atol=2e-4)


@helpers.skip_without_native
class NativeSkinningTest(SkinningTests, unittest.TestCase):
    layout = layouts.NATIVE


class KiriSkinningTest(SkinningTests, unittest.TestCase):
    layout = layouts.KIRI


@helpers.skip_without_native
class NativeVolumeSkinningTest(SkinningTests, unittest.TestCase):
    layout = layouts.NATIVE
    preserve_volume = True


class KiriVolumeSkinningTest(SkinningTests, unittest.TestCase):
    layout = layouts.KIRI
    preserve_volume = True


if __name__ == "__main__":
    unittest.main()
