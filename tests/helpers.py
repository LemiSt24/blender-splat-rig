# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test fixtures: splat rows in the supported layouts."""

import math
import tempfile
import unittest

import bpy
import numpy as np

from make_synthetic_splat import write_row
from splat_rig import layouts

HAS_NATIVE_SPLATS = "type" in bpy.types.PointCloud.bl_rna.properties
skip_without_native = unittest.skipUnless(HAS_NATIVE_SPLATS, "native splats need Blender 5.3+")


def read(data, name, width=1):
    attr = data.attributes[name]
    prop = {1: "value", 3: "vector", 4: "value"}[width]
    if attr.data_type == "FLOAT4":
        prop = "vector"
    out = np.empty(len(attr.data) * width, dtype=np.float32)
    attr.data.foreach_get(prop, out)
    return out.reshape(-1, width) if width > 1 else out


def make_native_row(count=41, length=2.0):
    with tempfile.TemporaryDirectory() as tmp:
        write_row(f"{tmp}/row.ply", count=count, length=length)
        bpy.ops.wm.ply_import(filepath=f"{tmp}/row.ply")
    obj = bpy.context.selected_objects[0]
    obj.rotation_euler = (0, 0, 0)
    return obj


def make_kiri_points(positions, seed=0, name="KiriRow", scale=(0.04, 0.01, 0.015), opacity=3.0):
    """Mesh like KIRI 3DGS Render creates: vertices with raw PLY attributes."""
    rng = np.random.default_rng(seed)
    count = len(positions)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(positions, dtype=float).tolist(), [], [])
    # KIRI keeps the raw values: rotations are not normalized, scales are logarithmic.
    quats = rng.normal(size=(count, 4))
    quats *= rng.uniform(0.5, 2.0, size=(count, 1)) / np.linalg.norm(quats, axis=1, keepdims=True)
    log_scale = np.log(np.tile(scale, (count, 1)))
    values = {"opacity": np.broadcast_to(np.asarray(opacity, dtype=float), (count,)).copy(), "f_dc_0": np.zeros(count), "f_dc_1": np.zeros(count), "f_dc_2": np.zeros(count)}
    values.update({name: quats[:, i] for i, name in enumerate(layouts.KIRI_ROTATION)})
    values.update({name: log_scale[:, i] for i, name in enumerate(layouts.KIRI_SCALE)})
    for attr_name, column in values.items():
        mesh.attributes.new(attr_name, "FLOAT", "POINT").data.foreach_set("value", column.astype(np.float32))
    obj = bpy.data.objects.new(name, mesh)
    obj["3DGS_Mesh_Type"] = "vert"
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_kiri_row(count=41, length=2.0, seed=0):
    step = length / (count - 1)
    positions = np.column_stack([np.arange(count) * step, np.zeros(count), np.zeros(count)])
    return make_kiri_points(positions, seed)


def make_asymmetric_row():
    """Row along +X with a side spur near its start, so no turn maps it onto itself."""
    row = np.column_stack([np.linspace(0.0, 2.0, 41), np.zeros(41), np.zeros(41)])
    spur = np.column_stack([np.full(9, 0.3), np.linspace(0.05, 0.45, 9), np.zeros(9)])
    return make_kiri_points(np.vstack([row, spur]))


def make_row(layout, **kwargs):
    return make_native_row(**kwargs) if layout == layouts.NATIVE else make_kiri_row(**kwargs)


def rotation_scale(data, layout):
    """Normalized (w, x, y, z) quaternions and linear scales of all splats."""
    if layout == layouts.NATIVE:
        return read(data, "rotation", 4), read(data, "scale", 3)
    quats = np.column_stack([read(data, name) for name in layouts.KIRI_ROTATION])
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    scale = np.exp(np.column_stack([read(data, name) for name in layouts.KIRI_SCALE]))
    return quats, scale


def add_fake_kiri_render(obj):
    """Stand-in for KIRI's render modifier: replaces every point with a small cube."""
    tree = bpy.data.node_groups.new("Fake KIRI Render", "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    group_in, group_out = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
    cube = tree.nodes.new("GeometryNodeMeshCube")
    cube.inputs["Size"].default_value = (0.01, 0.01, 0.01)
    instance = tree.nodes.new("GeometryNodeInstanceOnPoints")
    realize = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(group_in.outputs[0], instance.inputs["Points"])
    tree.links.new(cube.outputs[0], instance.inputs["Instance"])
    tree.links.new(instance.outputs[0], realize.inputs[0])
    tree.links.new(realize.outputs[0], group_out.inputs[0])
    obj.modifiers.new("KIRI_3DGS_Render_GN", "NODES").node_group = tree


def make_two_bone_armature():
    arm_data = bpy.data.armatures.new("Arm")
    arm = bpy.data.objects.new("Arm", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    upper = arm_data.edit_bones.new("upper")
    upper.head, upper.tail = (0, 0, 0), (1, 0, 0)
    lower = arm_data.edit_bones.new("lower")
    lower.head, lower.tail = (1, 0, 0), (2, 0, 0)
    lower.parent = upper
    lower.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def pose_bend(arm, degrees=90):
    pb = arm.pose.bones["lower"]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0, 0, math.radians(degrees))


def pose_twist(arm, bone, degrees):
    """Turn a bone around its own axis (local Y)."""
    pb = arm.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0, math.radians(degrees), 0)


def set_random_sh(obj, layout, seed=0):
    """Fill degree 3 SH coefficients with random values; returns them as (points, 15, 3)."""
    n = len(obj.data.attributes["position"].data)
    coeffs = np.random.default_rng(seed).normal(scale=0.3, size=(n, 15, 3)).astype(np.float32)
    for k in range(15):
        if layout == layouts.NATIVE:
            obj.data.attributes[f"radiance:sh_{k}"].data.foreach_set("vector", coeffs[:, k].ravel())
            continue
        for channel in range(3):
            name = f"f_rest_{channel * 15 + k}"
            attr = obj.data.attributes.get(name) or obj.data.attributes.new(name, "FLOAT", "POINT")
            attr.data.foreach_set("value", coeffs[:, k, channel])
    return coeffs


def read_sh(data, layout):
    if layout == layouts.NATIVE:
        return np.stack([read(data, f"radiance:sh_{k}", 3) for k in range(15)], axis=1)
    return np.stack(
        [np.column_stack([read(data, f"f_rest_{c * 15 + k}") for c in range(3)]) for k in range(15)], axis=1
    )


def write_influences(obj, per_bone, bone_frames=None):
    """Store weights given per bone (list of arrays, by bone index) as the strongest influences.

    With ``bone_frames``, bones are stored as bone frame rows (B-bone segments), as the rig does.
    """
    from splat_rig import frames, skinning, weights

    index, weight = weights.top_influences(np.column_stack(per_bone).astype(np.float32))
    if bone_frames is not None:
        index = frames.segment_rows(bone_frames, index, read(obj.data, "position", 3))
    for k in range(skinning.INFLUENCES):
        for name, kind, values in ((skinning.bone_attribute(k), "INT", index[:, k]),
                                   (skinning.weight_attribute(k), "FLOAT", weight[:, k])):
            attr = obj.data.attributes.get(name) or obj.data.attributes.new(name, kind, "POINT")
            attr.data.foreach_set("value", np.ascontiguousarray(values))


def weight_of(data, bone_index):
    """Dense weight of one bone, read back from the stored influences."""
    from splat_rig import skinning

    total = 0.0
    for k in range(skinning.INFLUENCES):
        bones = np.empty(len(data.attributes["position"].data), dtype=np.int32)
        data.attributes[skinning.bone_attribute(k)].data.foreach_get("value", bones)
        total = total + np.where(bones == bone_index, read(data, skinning.weight_attribute(k)), 0.0)
    return total


def make_chain_armature(count, length=2.0):
    """Straight chain of ``count`` connected bones along +X."""
    arm_data = bpy.data.armatures.new("Chain")
    arm = bpy.data.objects.new("Chain", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    step = length / count
    previous = None
    for i in range(count):
        bone = arm_data.edit_bones.new(f"b{i:02d}")
        bone.head, bone.tail = (i * step, 0, 0), ((i + 1) * step, 0, 0)
        if previous is not None:
            bone.parent, bone.use_connect = previous, True
        previous = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm
