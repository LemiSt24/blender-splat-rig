# SPDX-License-Identifier: GPL-3.0-or-later
"""Live transfer of proxy vertex group weights to splat weight attributes."""

from .nodeutil import Builder, new_geometry_tree
from .proxy import REST_ATTRIBUTE
from .skinning import weight_attribute_name

# One surface lookup interpolates an RGBA value, so it serves 4 bones.
# (Matrices would carry 16, but they are interpolated as transforms, not per component.)
BONES_PER_SAMPLE = 4
CHANNELS = ("Red", "Green", "Blue", "Alpha")


def build_transfer_group(name, bone_names):
    """Node group that samples each bone's vertex group from the proxy's rest shape."""
    tree = new_geometry_tree(name, [("Proxy", "NodeSocketObject")])
    b = Builder(tree)

    info = b.node("GeometryNodeObjectInfo", {"Object": b.group_in.outputs["Proxy"]}, transform_space="RELATIVE")
    # The proxy is usually deformed by the armature; sample its rest shape instead.
    rest = b.node("GeometryNodeInputNamedAttribute", {"Name": REST_ATTRIBUTE}, data_type="FLOAT_VECTOR")
    rest_in_splat_space = b.node(
        "FunctionNodeTransformPoint", {"Vector": rest.outputs["Attribute"], "Transform": info.outputs["Transform"]}
    ).outputs[0]
    proxy_rest = b.node(
        "GeometryNodeSetPosition",
        {"Geometry": info.outputs["Geometry"], "Selection": rest.outputs["Exists"], "Position": rest_in_splat_space},
    ).outputs[0]

    position = b.node("GeometryNodeInputPosition").outputs[0]
    geo = b.group_in.outputs["Geometry"]
    for start in range(0, len(bone_names), BONES_PER_SAMPLE):
        chunk = bone_names[start:start + BONES_PER_SAMPLE]
        packed = b.node("FunctionNodeCombineColor")
        for channel in CHANNELS:
            b.set_input(packed, channel, 0.0)
        for channel, bone_name in zip(CHANNELS, chunk):
            b.set_input(packed, channel, b.named_attribute(bone_name, "FLOAT"))
        sampled = b.node(
            "GeometryNodeSampleNearestSurface",
            {"Mesh": proxy_rest, "Value": packed.outputs[0], "Sample Position": position},
            data_type="FLOAT_COLOR",
        ).outputs["Value"]
        unpacked = b.node("FunctionNodeSeparateColor", {"Color": sampled})
        for channel, bone_name in zip(CHANNELS, chunk):
            geo = b.store(geo, weight_attribute_name(bone_name), unpacked.outputs[channel], "FLOAT")
    b.link(geo, b.group_out.inputs["Geometry"])
    return tree
