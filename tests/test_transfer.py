# SPDX-License-Identifier: GPL-3.0-or-later
"""Weight transfer from proxy vertex groups, including more bones than fit in one packed sample."""

import unittest

import bpy
import numpy as np

from splat_rig import proxy, skinning
from splat_rig.nodeutil import set_modifier_input
from splat_rig.transfer import BONES_PER_SAMPLE, build_transfer_group

BONES = [f"bone_{i:02d}" for i in range(BONES_PER_SAMPLE + 3)]


class TransferTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=2.0)
        self.proxy = bpy.context.active_object
        self.proxy.location = (0.5, 0.0, 0.0)  # transfer must handle differing object transforms
        for i, name in enumerate(BONES):
            group = self.proxy.vertex_groups.new(name=name)
            for v in self.proxy.data.vertices:
                # Linear in x, so barycentric interpolation reproduces it exactly.
                group.add([v.index], (v.co.x + 1.0) / 2.0 * (i + 1) / len(BONES), "REPLACE")
        proxy.add_rest_modifier(self.proxy)

        rng = np.random.default_rng(1)
        self.points = np.column_stack([rng.uniform(-0.4, 1.4, 50), rng.uniform(-0.9, 0.9, 50), np.zeros(50)])
        # Loose mesh vertices stand in for splats; point clouds cannot be resized from Python.
        mesh = bpy.data.meshes.new("Points")
        mesh.from_pydata(self.points.tolist(), [], [])
        self.target = bpy.data.objects.new("Points", mesh)
        bpy.context.scene.collection.objects.link(self.target)

        mod = self.target.modifiers.new("Weights", "NODES")
        mod.node_group = build_transfer_group("Transfer", BONES)
        set_modifier_input(mod, "Proxy", self.proxy)

    def test_weights_match_interpolated_vertex_groups(self):
        data = self.target.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        local_x = self.points[:, 0] - 0.5
        for i, name in enumerate(BONES):
            attr = data.attributes[skinning.weight_attribute_name(name)]
            values = np.array([d.value for d in attr.data])
            expected = (local_x + 1.0) / 2.0 * (i + 1) / len(BONES)
            np.testing.assert_allclose(values, expected, atol=1e-5, err_msg=name)


if __name__ == "__main__":
    unittest.main()
