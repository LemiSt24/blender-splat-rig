# SPDX-License-Identifier: GPL-3.0-or-later

import math
import os
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Matrix

import helpers
import splat_rig
from splat_rig import export, importer, layouts, rig
from test_sh import evaluate as evaluate_sh


def setUpModule():
    splat_rig.register()


def tearDownModule():
    splat_rig.unregister()


def random_splats(n=30, count=15, seed=5):
    rng = np.random.default_rng(seed)
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    quats *= np.where(quats[:, :1] < 0, -1.0, 1.0)
    return export.SplatData(
        position=rng.uniform(-1, 1, size=(n, 3)),
        rotation=quats,
        scale=rng.uniform(0.01, 0.1, size=(n, 3)),
        alpha=rng.uniform(0.1, 0.9, size=n),
        f_dc=rng.normal(size=(n, 3)),
        f_rest=rng.normal(scale=0.3, size=(n, count, 3)),
    )


def read_ply(path):
    _, elements, offset = importer.read_header(path)
    _, count, props = elements[0]
    data = np.fromfile(path, dtype=np.dtype([(p, "<" + t) for p, t in props]), count=count, offset=offset)
    return {p: data[p].astype(np.float64) for p, _ in props}


def as_splats(columns):
    count = sum(1 for name in columns if name.startswith("f_rest_")) // 3
    rest = [columns[f"f_rest_{i}"] for i in range(3 * count)]
    return export.SplatData(
        position=np.column_stack([columns[c] for c in "xyz"]),
        rotation=np.column_stack([columns[f"rot_{i}"] for i in range(4)]),
        scale=np.exp(np.column_stack([columns[f"scale_{i}"] for i in range(3)])),
        alpha=1.0 / (1.0 + np.exp(-columns["opacity"])),
        f_dc=np.column_stack([columns[f"f_dc_{c}"] for c in range(3)]),
        f_rest=np.stack([np.column_stack([rest[c * count + k] for c in range(3)]) for k in range(count)], 1)
        if count else np.zeros((len(columns["x"]), 0, 3)),
    )


def covariances(data):
    m = export.quat_to_matrix(data.rotation) * data.scale[:, None, :]
    return m @ m.transpose(0, 2, 1)


class ExportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def assert_same_splats(self, got, want):
        np.testing.assert_allclose(got.position, want.position, atol=1e-5)
        np.testing.assert_allclose(covariances(got), covariances(want), atol=1e-6)
        np.testing.assert_allclose(got.alpha, want.alpha, atol=1e-5)
        np.testing.assert_allclose(got.f_dc, want.f_dc, atol=1e-5)
        np.testing.assert_allclose(got.f_rest, want.f_rest, atol=1e-5)

    def test_quaternion_matrix_round_trip(self):
        q = random_splats(200).rotation
        np.testing.assert_allclose(export.matrix_to_quat(export.quat_to_matrix(q)), q, atol=1e-9)

    @helpers.skip_without_native
    def test_native_round_trip(self):
        source = random_splats()
        export.write_ply(self.path("in.ply"), source)
        obj = importer.import_splat(bpy.context, self.path("in.ply"), upright=False)
        export.export_splat(bpy.context, obj, self.path("out.ply"), space="LOCAL")
        self.assert_same_splats(as_splats(read_ply(self.path("out.ply"))), source)

    @helpers.skip_without_native
    def test_upright_import_and_world_export_restore_the_file(self):
        source = random_splats()
        export.write_ply(self.path("in.ply"), source)
        obj = importer.import_splat(bpy.context, self.path("in.ply"), upright=True)
        bpy.context.view_layer.update()
        export.export_splat(bpy.context, obj, self.path("out.ply"), space="WORLD", splat_convention=True)
        self.assert_same_splats(as_splats(read_ply(self.path("out.ply"))), source)

    def test_world_transform_turns_covariance_and_color(self):
        obj = helpers.make_kiri_row(count=10)
        helpers.set_random_sh(obj, layouts.KIRI)
        obj.matrix_world = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(0.7, 4, "Z") @ Matrix.Diagonal((2.0, 2.0, 2.0, 1.0))
        bpy.context.view_layer.update()
        local = export.read_evaluated(bpy.context, obj)
        export.export_splat(bpy.context, obj, self.path("out.ply"), space="WORLD", splat_convention=False)
        got = as_splats(read_ply(self.path("out.ply")))

        m = np.array(obj.matrix_world)
        linear = m[:3, :3]
        np.testing.assert_allclose(got.position, local.position @ linear.T + m[:3, 3], atol=1e-5)
        np.testing.assert_allclose(covariances(got), linear @ covariances(local) @ linear.T, atol=1e-6)
        # The turned splat seen from R d looks like the original seen from d.
        turn = linear / 2.0
        dirs = np.random.default_rng(0).normal(size=(50, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for i in range(3):
            np.testing.assert_allclose(evaluate_sh(got.f_rest[i], dirs @ turn.T), evaluate_sh(local.f_rest[i], dirs), atol=1e-5)

    def test_non_uniform_object_scale(self):
        obj = helpers.make_kiri_row(count=10)
        obj.matrix_world = Matrix.Rotation(0.4, 4, "X") @ Matrix.Diagonal((1.0, 3.0, 0.5, 1.0))
        bpy.context.view_layer.update()
        local = export.read_evaluated(bpy.context, obj)
        export.export_splat(bpy.context, obj, self.path("out.ply"), space="WORLD", splat_convention=False)
        linear = np.array(obj.matrix_world)[:3, :3]
        got = as_splats(read_ply(self.path("out.ply")))
        np.testing.assert_allclose(covariances(got), linear @ covariances(local) @ linear.T, atol=1e-6)

    def test_kiri_export_ignores_render_modifiers(self):
        obj = helpers.make_kiri_row(count=10)
        coeffs = helpers.set_random_sh(obj, layouts.KIRI)
        helpers.add_fake_kiri_render(obj)
        export.export_splat(bpy.context, obj, self.path("out.ply"), space="LOCAL")
        columns = read_ply(self.path("out.ply"))
        got = as_splats(columns)
        self.assertEqual(len(got.position), 10)
        np.testing.assert_allclose(got.f_rest, coeffs, atol=1e-6)
        for name in layouts.KIRI_SCALE + ("opacity", "f_dc_0"):
            np.testing.assert_allclose(columns[name], helpers.read(obj.data, name), atol=1e-5, err_msg=name)

    def test_posed_rig_and_frame_sequence(self):
        obj = helpers.make_kiri_row()
        helpers.add_fake_kiri_render(obj)
        arm = helpers.make_two_bone_armature()
        rig.rig_splat(bpy.context, obj, arm, radius=0.04)
        pb = arm.pose.bones["lower"]
        pb.rotation_mode = "XYZ"
        for frame, angle in ((1, 0.0), (3, 90.0)):
            pb.rotation_euler = (0, 0, math.radians(angle))
            pb.keyframe_insert("rotation_euler", frame=frame)
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 1, 3
        bpy.context.view_layer.objects.active = obj

        result = bpy.ops.splat_rig.export_ply(filepath=self.path("walk.ply"), use_frame_range=True, space="LOCAL")
        self.assertEqual(result, {"FINISHED"})
        tips = [read_ply(self.path(f"walk_{f:04d}.ply")) for f in (1, 2, 3)]
        np.testing.assert_allclose([tips[0][c][-1] for c in "xyz"], (2.0, 0.0, 0.0), atol=0.02)
        np.testing.assert_allclose([tips[2][c][-1] for c in "xyz"], (1.0, 1.0, 0.0), atol=0.02)
        self.assertGreater(tips[1]["y"][-1], 0.05)  # interpolated pose in between


if __name__ == "__main__":
    unittest.main()
