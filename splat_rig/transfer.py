# SPDX-License-Identifier: GPL-3.0-or-later
"""Live transfer of proxy vertex group weights to splat weight attributes.

Each splat looks up its nearest proxy triangle once. The weights of every bone
are then interpolated from the triangle's corners with barycentric
coordinates, which only needs cheap index lookups per bone. This is much
faster than one surface lookup per bone for large splats.
"""

from .nodeutil import Builder, new_geometry_tree
from .proxy import REST_ATTRIBUTE
from .skinning import EPSILON, weight_attribute_name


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
    proxy_tris = b.node("GeometryNodeTriangulate", {"Mesh": proxy_rest}).outputs[0]

    position = b.node("GeometryNodeInputPosition").outputs[0]
    face = b.node(
        "GeometryNodeSampleNearest", {"Geometry": proxy_tris, "Sample Position": position}, domain="FACE"
    ).outputs["Index"]

    # Vertex index and position of the triangle's three corners.
    face_index = b.node("GeometryNodeInputIndex").outputs[0]
    proxy_position = b.node("GeometryNodeInputPosition").outputs[0]
    corners, corner_pos = [], []
    for k in range(3):
        corner = b.node("GeometryNodeCornersOfFace", {"Face Index": face_index, "Sort Index": k}).outputs["Corner Index"]
        vertex_of_corner = b.node("GeometryNodeVertexOfCorner", {"Corner Index": corner}).outputs[0]
        vertex = b.node(
            "GeometryNodeSampleIndex",
            {"Geometry": proxy_tris, "Value": vertex_of_corner, "Index": face},
            data_type="INT", domain="FACE",
        ).outputs[0]
        corners.append(vertex)
        corner_pos.append(b.node(
            "GeometryNodeSampleIndex",
            {"Geometry": proxy_tris, "Value": proxy_position, "Index": vertex},
            data_type="FLOAT_VECTOR", domain="POINT",
        ).outputs[0])

    # Barycentric coordinates of the splat projected onto the triangle plane.
    # Negative ones (projection outside the triangle) are clamped, then renormalized.
    v0 = b.vmath("SUBTRACT", corner_pos[1], corner_pos[0])
    v1 = b.vmath("SUBTRACT", corner_pos[2], corner_pos[0])
    v2 = b.vmath("SUBTRACT", position, corner_pos[0])
    d00, d01, d11 = b.vmath("DOT_PRODUCT", v0, v0), b.vmath("DOT_PRODUCT", v0, v1), b.vmath("DOT_PRODUCT", v1, v1)
    d20, d21 = b.vmath("DOT_PRODUCT", v2, v0), b.vmath("DOT_PRODUCT", v2, v1)
    # Math DIVIDE yields 0 for degenerate triangles, which falls back to the first corner.
    denom = b.math("SUBTRACT", b.math("MULTIPLY", d00, d11), b.math("MULTIPLY", d01, d01))
    bary_v = b.math("DIVIDE", b.math("SUBTRACT", b.math("MULTIPLY", d11, d20), b.math("MULTIPLY", d01, d21)), denom)
    bary_w = b.math("DIVIDE", b.math("SUBTRACT", b.math("MULTIPLY", d00, d21), b.math("MULTIPLY", d01, d20)), denom)
    bary_u = b.math("SUBTRACT", b.math("SUBTRACT", 1.0, bary_v), bary_w)
    clamped = [b.math("MAXIMUM", value, 0.0) for value in (bary_u, bary_v, bary_w)]
    total = b.math("MAXIMUM", b.math("ADD", b.math("ADD", clamped[0], clamped[1]), clamped[2]), EPSILON)
    bary = [b.math("DIVIDE", value, total) for value in clamped]

    # Every Store node evaluates its fields separately; capturing the lookup
    # result once keeps the nearest triangle search from running per bone.
    capture = b.node("GeometryNodeCaptureAttribute")
    for k in range(3):
        capture.capture_items.new("INT", f"Corner {k}")
    for k in range(3):
        capture.capture_items.new("FLOAT", f"Factor {k}")
    b.set_input(capture, "Geometry", b.group_in.outputs["Geometry"])
    for k in range(3):
        b.link(corners[k], capture.inputs[f"Corner {k}"])
        b.link(bary[k], capture.inputs[f"Factor {k}"])
    corners = [capture.outputs[f"Corner {k}"] for k in range(3)]
    bary = [capture.outputs[f"Factor {k}"] for k in range(3)]

    geo = capture.outputs["Geometry"]
    for bone_name in bone_names:
        weight = None
        for vertex, factor in zip(corners, bary):
            corner_weight = b.node(
                "GeometryNodeSampleIndex",
                {"Geometry": proxy_tris, "Value": b.named_attribute(bone_name, "FLOAT"), "Index": vertex},
                data_type="FLOAT", domain="POINT",
            ).outputs[0]
            term = b.math("MULTIPLY", corner_weight, factor)
            weight = term if weight is None else b.math("ADD", weight, term)
        geo = b.store(geo, weight_attribute_name(bone_name), weight, "FLOAT")
    b.link(geo, b.group_out.inputs["Geometry"])
    return tree
