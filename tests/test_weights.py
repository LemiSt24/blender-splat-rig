# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat weights from proxy vertex groups."""

import unittest

import bpy
import numpy as np

import helpers
import splat_rig
from splat_rig import proxy, weights


def setUpModule():
    splat_rig.register()


def tearDownModule():
    splat_rig.unregister()


class TopInfluencesTest(unittest.TestCase):
    def test_keeps_largest_and_normalizes(self):
        dense = np.random.default_rng(2).uniform(size=(100, 9)).astype(np.float32)
        index, weight = weights.top_influences(dense)
        expected = np.sort(np.argsort(-dense, axis=1)[:, :4], axis=1)
        np.testing.assert_array_equal(np.sort(index, axis=1), expected)
        np.testing.assert_allclose(weight.sum(axis=1), 1.0, atol=1e-6)
        picked = np.take_along_axis(dense, index, axis=1)
        np.testing.assert_allclose(weight, picked / picked.sum(axis=1, keepdims=True), atol=1e-6)

    def test_fewer_bones_than_slots(self):
        index, weight = weights.top_influences(np.array([[0.2, 0.6]], dtype=np.float32))
        # Strongest first, empty slots last.
        np.testing.assert_allclose(weight[0], (0.75, 0.25, 0.0, 0.0), atol=1e-6)
        self.assertEqual(list(index[0, :2]), [1, 0])

    def test_strongest_first(self):
        dense = np.random.default_rng(3).uniform(size=(50, 9)).astype(np.float32)
        _, weight = weights.top_influences(dense)
        self.assertTrue(np.all(np.diff(weight, axis=1) <= 0))

    def test_unweighted_rows_stay_zero(self):
        _, weight = weights.top_influences(np.zeros((3, 6), dtype=np.float32))
        np.testing.assert_array_equal(weight, 0.0)

    def test_blend_matches_dense_blend(self):
        rng = np.random.default_rng(4)
        n, bones = 200, 12
        # Sparse corners: every proxy vertex has at most 4 bones, as in compute_weights.
        corner_bones = np.stack([np.stack([rng.choice(bones, 4, replace=False) for _ in range(3)]) for _ in range(n)])
        corner_weights = rng.uniform(size=(n, 3, 4)).astype(np.float32)
        factors = rng.dirichlet(np.ones(3), size=n).astype(np.float32)
        dense = np.zeros((n, bones), dtype=np.float32)
        for i in range(n):
            for c in range(3):
                np.add.at(dense[i], corner_bones[i, c], factors[i, c] * corner_weights[i, c])
        expected_index, expected_weight = weights.top_influences(dense)
        index, weight = weights.blend_influences(corner_bones, corner_weights, factors)
        for i in range(n):
            got = dict(zip(index[i], weight[i]))
            want = dict(zip(expected_index[i], expected_weight[i]))
            self.assertEqual(set(got), set(want), msg=i)
            for bone, w in want.items():
                self.assertAlmostEqual(got[bone], w, places=5)


class ProxyWeightsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.arm = helpers.make_chain_armature(3)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=2.0)
        self.proxy = bpy.context.active_object
        self.proxy.location = (0.5, 0.0, 0.0)  # mapping must handle differing object transforms
        first = self.proxy.vertex_groups.new(name="b00")
        second = self.proxy.vertex_groups.new(name="b01")
        self.proxy.vertex_groups.new(name="b02")  # present but empty
        for v in self.proxy.data.vertices:
            # Linear in x, so barycentric interpolation reproduces it exactly.
            share = (v.co.x + 1.0) / 2.0
            first.add([v.index], share, "REPLACE")
            second.add([v.index], 1.0 - share, "REPLACE")
        proxy.add_rest_modifier(self.proxy)

        rng = np.random.default_rng(1)
        self.points = np.column_stack([rng.uniform(-0.4, 1.4, 50), rng.uniform(-0.9, 0.9, 50), np.zeros(50)])
        # Loose mesh vertices stand in for splats; point clouds cannot be resized from Python.
        mesh = bpy.data.meshes.new("Points")
        mesh.from_pydata(self.points.tolist(), [], [])
        self.splat = bpy.data.objects.new("Points", mesh)
        bpy.context.scene.collection.objects.link(self.splat)
        self.splat.splat_rig.armature = self.arm
        self.splat.splat_rig.proxy = self.proxy

    def test_weights_match_interpolated_vertex_groups(self):
        weights.compute_mapping(bpy.context, self.splat, self.proxy)
        self.assertEqual(weights.compute_weights(self.splat).shape[1], 3)
        share = (self.points[:, 0] - 0.5 + 1.0) / 2.0
        np.testing.assert_allclose(helpers.weight_of(self.splat.data, 0), share, atol=1e-5)
        np.testing.assert_allclose(helpers.weight_of(self.splat.data, 1), 1.0 - share, atol=1e-5)
        np.testing.assert_allclose(helpers.weight_of(self.splat.data, 2), 0.0, atol=1e-6)

    def test_incremental_update_matches_full_recompute(self):
        weights.compute_mapping(bpy.context, self.splat, self.proxy)
        previous = weights.compute_weights(self.splat)
        # Paint a few vertices: give them fully to the empty third bone.
        painted = [v.index for v in self.proxy.data.vertices if v.co.x > 0.5][:12]
        self.proxy.vertex_groups["b02"].add(painted, 1.0, "REPLACE")
        weights.compute_weights(self.splat, previous=previous)
        incremental = [helpers.weight_of(self.splat.data, i) for i in range(3)]
        weights.compute_weights(self.splat)
        for i in range(3):
            np.testing.assert_allclose(incremental[i], helpers.weight_of(self.splat.data, i), atol=1e-6)
        self.assertGreater(helpers.weight_of(self.splat.data, 2).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
