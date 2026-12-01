# SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive proxy volume: narrow gaps between dense bodies stay open, the surface is clean."""

import unittest

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import helpers
from splat_rig import proxy


def block(y0, y1, spacing=0.0075):
    """Surface of a box 1 wide and 2 tall from y0 to y1, densely covered like a scanned limb or torso."""
    def grid(a, b):
        u, v = np.meshgrid(np.arange(a[0], a[1] + 1e-9, spacing), np.arange(b[0], b[1] + 1e-9, spacing))
        return u.ravel(), v.ravel()
    faces = []
    for y in (y0, y1):
        x, z = grid((0.0, 1.0), (0.0, 2.0))
        faces.append(np.column_stack([x, np.full(x.size, y), z]))
    for x in (0.0, 1.0):
        y, z = grid((y0, y1), (0.0, 2.0))
        faces.append(np.column_stack([np.full(y.size, x), y, z]))
    for z in (0.0, 2.0):
        x, y = grid((0.0, 1.0), (y0, y1))
        faces.append(np.column_stack([x, y, np.full(x.size, z)]))
    return np.vstack(faces)


class AdaptiveProxyTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def islands(self, positions, opacity=3.0):
        obj = helpers.make_kiri_points(positions, scale=(0.005, 0.005, 0.001), opacity=opacity)
        bpy.context.view_layer.update()
        proxy_obj, islands = proxy.build_proxy(bpy.context, obj)
        return islands

    def test_narrow_gap_between_dense_bodies_stays_open(self):
        # Bodies 3% of the size apart, like an arm next to the torso.
        self.assertEqual(self.islands(np.vstack([block(-0.2, 0.0), block(0.06, 0.26)])), 2)

    def test_faint_splats_in_the_gap_are_ignored(self):
        haze = np.column_stack([np.random.default_rng(0).uniform(0, 1, 3000), np.full(3000, 0.03),
                                np.random.default_rng(1).uniform(0, 2, 3000)])
        positions = np.vstack([block(-0.2, 0.0), block(0.06, 0.26), haze])
        opacity = np.concatenate([np.full(len(positions) - len(haze), 3.0), np.full(len(haze), -3.0)])
        self.assertEqual(self.islands(positions, opacity), 2)

    def test_hollow_shell_becomes_one_clean_surface(self):
        # Splats only cover the surface of a ball, like a scanned body. The proxy must be a single
        # outer surface: no cavity surface inside, no tunnels (Euler characteristic 2), no folds.
        rng = np.random.default_rng(3)
        directions = rng.normal(size=(60000, 3))
        positions = 0.5 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
        obj = helpers.make_kiri_points(positions, scale=(0.01, 0.01, 0.002))
        bpy.context.view_layer.update()
        proxy_obj, islands = proxy.build_proxy(bpy.context, obj)
        mesh = proxy_obj.data
        self.assertEqual(islands, 1)
        self.assertEqual(len(np.unique(proxy.island_labels(mesh))), 1)
        self.assertEqual(len(mesh.vertices) - len(mesh.edges) + len(mesh.polygons), 2)

    def test_radius_follows_size_and_spacing(self):
        # Size 2: density cells of 0.02, radius at least 0.004.
        cluster = np.random.default_rng(0).uniform(0.0, 0.0199, size=(100, 3))  # one cell, dense
        positions = np.vstack([cluster, [[1.0, 1.0, 1.0]]])
        scales = np.full((101, 3), 0.0005)
        scales[0] = (0.03, 0.01, 0.01)
        radii = proxy.sphere_radii(positions, scales, size=2.0, max_radius=0.1)
        self.assertAlmostEqual(radii[0], 0.03)  # a large splat keeps its own size
        self.assertAlmostEqual(radii[1], 0.004)  # small and dense: the minimum radius
        self.assertAlmostEqual(radii[100], 0.06)  # alone, no neighbours either: the 3x3x3 block

    def test_too_small_radius_is_raised(self):
        # A thin sheet like a butterfly wing. A radius finer than the voxels used to make it vanish.
        u, v = np.meshgrid(np.arange(0.0, 1.0, 0.0075), np.arange(0.0, 1.0, 0.0075))
        positions = np.column_stack([u.ravel(), v.ravel(), np.zeros(u.size)])
        obj = helpers.make_kiri_points(positions, scale=(0.005, 0.005, 0.0005))
        bpy.context.view_layer.update()
        proxy_obj, islands = proxy.build_proxy(bpy.context, obj, radius=1e-5)
        self.assertAlmostEqual(proxy_obj["splat_rig_radius"], proxy.min_radius(obj))
        self.assertEqual(islands, 1)
        tree = BVHTree.FromObject(proxy_obj, bpy.context.evaluated_depsgraph_get())
        distances = np.array([tree.find_nearest(p)[3] for p in positions[::7]])
        self.assertLess(distances.max(), 0.02)

if __name__ == "__main__":
    unittest.main()
