# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare the Geometry Nodes skinning against Blender's Armature modifier."""

import math
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Euler

from make_synthetic_splat import write_row
from splat_rig import skinning
from splat_rig.nodeutil import set_modifier_input


def read_attr(data, name, width):
    attr = data.attributes[name]
    prop = {1: "value", 3: "vector", 4: "value"}[width]
    out = np.empty(len(attr.data) * width, dtype=np.float32)
    attr.data.foreach_get(prop, out)
    return out.reshape(-1, width) if width > 1 else out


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


class SkinningTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with tempfile.TemporaryDirectory() as tmp:
            write_row(f"{tmp}/row.ply", count=41, length=2.0)
            bpy.ops.wm.ply_import(filepath=f"{tmp}/row.ply")
        self.splat = bpy.context.selected_objects[0]
        # Native PLY import converts axes; reset so the row lies on +X in object space.
        self.splat.rotation_euler = (0, 0, 0)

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
        bpy.ops.object.mode_set(mode="OBJECT")

        pos = read_attr(self.splat.data, "position", 3)
        self.rest_pos = pos.copy()
        self.rest_rot = read_attr(self.splat.data, "rotation", 4)
        self.rest_scale = read_attr(self.splat.data, "scale", 3)
        t = np.clip((pos[:, 0] - 0.8) / 0.4, 0.0, 1.0)  # blend zone around the joint
        self.weights = {"upper": 1.0 - t, "lower": t}
        for bone, w in self.weights.items():
            attr = self.splat.data.attributes.new(skinning.weight_attribute_name(bone), "FLOAT", "POINT")
            attr.data.foreach_set("value", w.astype(np.float32))

        group = skinning.build_skinning_group("SplatSkin", ["upper", "lower"])
        mod = self.splat.modifiers.new("Skin", "NODES")
        mod.node_group = group
        set_modifier_input(mod, "Armature", self.arm)

    def reference(self):
        bpy.context.view_layer.update()
        """Ground truth from Blender's Armature modifier.

        Skinning is affine per point, so deforming the splat center plus the
        tips of its three scaled axes (all with the same weights) yields the
        exact deformed axes, and with them the deformed covariance.
        """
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
        ref.modifiers.new("Armature", "ARMATURE").object = self.arm

        dg = bpy.context.evaluated_depsgraph_get()
        out = np.array([v.co[:] for v in ref.evaluated_get(dg).data.vertices]).reshape(n, 4, 3)
        bpy.data.objects.remove(ref)
        pos = out[:, 0]
        deformed_axes = out[:, 1:] - out[:, :1]  # rows are the deformed axes
        cov = np.einsum("nki,nkj->nij", deformed_axes, deformed_axes)
        return pos, cov

    def evaluate(self):
        dg = bpy.context.evaluated_depsgraph_get()
        data = self.splat.evaluated_get(dg).data
        self.assertEqual(data.type, "GAUSSIAN_SPLAT")
        return (
            read_attr(data, "position", 3),
            covariances(read_attr(data, "rotation", 4), read_attr(data, "scale", 3)),
        )

    def check(self):
        ref_pos, ref_cov = self.reference()
        pos, cov = self.evaluate()
        np.testing.assert_allclose(pos, ref_pos, atol=1e-5)
        np.testing.assert_allclose(cov, ref_cov, atol=1e-7)

    def test_rest_pose_is_identity(self):
        pos, cov = self.evaluate()
        np.testing.assert_allclose(pos, self.rest_pos, atol=1e-5)
        np.testing.assert_allclose(cov, covariances(self.rest_rot, self.rest_scale), atol=1e-8)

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

    def test_armature_object_moved(self):
        self.arm.location = (0.3, -0.2, 0.5)
        self.arm.rotation_euler = (0, 0, math.radians(25))
        self.arm.pose.bones["lower"].rotation_mode = "XYZ"
        self.arm.pose.bones["lower"].rotation_euler = (0, 0, math.radians(90))
        self.check()


if __name__ == "__main__":
    unittest.main()
