# SPDX-License-Identifier: GPL-3.0-or-later
"""Bone weights of splats, taken from the vertex groups of the proxy mesh.

Each splat is mapped once to its nearest proxy triangle (three vertex indices
and barycentric factors, stored on the splat). Its weights are the
barycentric blend of the corner weights; only the INFLUENCES strongest bones
are kept and normalized. Corners contribute their INFLUENCES strongest bones
too, so every splat has at most 12 candidates and the cost does not grow
with the number of bones. This runs in NumPy, in chunks.

The splat remembers fingerprints of the proxy shape its mapping was made
for and of the proxy weights its weights come from, so live.py can tell
when the proxy was changed by any means and what has to be redone.
"""

import hashlib

import bpy
import numpy as np

from . import frames
from .nodeutil import Builder, new_geometry_tree, set_modifier_input
from .proxy import REST_ATTRIBUTE, deform_bones
from .skinning import EPSILON, INFLUENCES, bone_attribute, weight_attribute

CHUNK = 1 << 16
SHAPE_KEY = "splat_rig_proxy_shape"  # fingerprint of the proxy shape the mapping was made for
WEIGHTS_KEY = "splat_rig_proxy_weights"  # fingerprint of the proxy weights the splat weights come from
CANDIDATES = 3 * INFLUENCES
_EARLIER = np.tril(np.ones((CANDIDATES, CANDIDATES), dtype=bool), -1)  # [j, m]: m comes before j


def corner_attribute(k):
    return f"splat_rig_corner_{k}"


def factor_attribute(k):
    return f"splat_rig_factor_{k}"


def all_attributes():
    return ([bone_attribute(k) for k in range(INFLUENCES)] + [weight_attribute(k) for k in range(INFLUENCES)]
            + [corner_attribute(k) for k in range(3)] + [factor_attribute(k) for k in range(3)])


def _digest(*arrays):
    h = hashlib.sha1()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def shape_key(splat, proxy):
    """Fingerprint of what the mapping depends on: the proxy's rest shape, its faces and its placement."""
    mesh = proxy.data
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    placement = np.round(np.array(splat.matrix_world.inverted() @ proxy.matrix_world), 6)
    return _digest(co, corners, starts, placement)


def weights_key(dense, bones):
    """Fingerprint of the proxy weights (from ``proxy_weights``) for these bones."""
    return _digest(dense, np.frombuffer("\n".join(bones).encode(), dtype=np.uint8))


def build_mapping_group(name):
    """Node group storing each point's nearest proxy triangle corners and barycentric factors."""
    tree = new_geometry_tree(name, [("Proxy", "NodeSocketObject")])
    b = Builder(tree)

    info = b.node("GeometryNodeObjectInfo", {"Object": b.group_in.outputs["Proxy"]}, transform_space="RELATIVE")
    # The proxy is usually deformed by the armature; map to its rest shape instead.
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

    # Barycentric coordinates of the point projected onto the triangle plane.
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

    # Every Store node evaluates its fields separately; capture the lookup once.
    capture = b.node("GeometryNodeCaptureAttribute")
    for k in range(3):
        capture.capture_items.new("INT", f"Corner {k}")
        capture.capture_items.new("FLOAT", f"Factor {k}")
    b.set_input(capture, "Geometry", b.group_in.outputs["Geometry"])
    for k in range(3):
        b.link(corners[k], capture.inputs[f"Corner {k}"])
        b.link(bary[k], capture.inputs[f"Factor {k}"])
    geo = capture.outputs["Geometry"]
    for k in range(3):
        geo = b.store(geo, corner_attribute(k), capture.outputs[f"Corner {k}"], "INT")
        geo = b.store(geo, factor_attribute(k), capture.outputs[f"Factor {k}"], "FLOAT")
    b.link(geo, b.group_out.inputs["Geometry"])
    return tree


def _read(attributes, name, dtype, size=1):
    attr = attributes[name]
    out = np.empty(len(attr.data) * size, dtype=dtype)
    attr.data.foreach_get("value" if size == 1 else "vector", out)
    return out if size == 1 else out.reshape(-1, size)


def _write(data, name, kind, values):
    attr = data.attributes.get(name) or data.attributes.new(name, kind, "POINT")
    attr.data.foreach_set("value", values)


def compute_mapping(context, splat, proxy):
    """Map every splat to its nearest proxy triangle and store the result on the splat."""
    tree = build_mapping_group("SplatRig Mapping")
    # Evaluate on a helper sharing the splat's data, so the splat's own modifiers do not interfere.
    helper = bpy.data.objects.new("SplatRig Mapping Helper", splat.data)
    context.scene.collection.objects.link(helper)
    helper.matrix_world = splat.matrix_world
    mod = helper.modifiers.new("Mapping", "NODES")
    mod.node_group = tree
    set_modifier_input(mod, "Proxy", proxy)
    try:
        attributes = helper.evaluated_get(context.evaluated_depsgraph_get()).data.attributes
        mapping = {}
        for k in range(3):
            mapping[corner_attribute(k)] = _read(attributes, corner_attribute(k), np.int32)
            mapping[factor_attribute(k)] = _read(attributes, factor_attribute(k), np.float32)
    finally:
        bpy.data.objects.remove(helper)
        bpy.data.node_groups.remove(tree)
    for name, values in mapping.items():
        _write(splat.data, name, "INT" if values.dtype == np.int32 else "FLOAT", values)
    splat[SHAPE_KEY] = shape_key(splat, proxy)


def proxy_weights(proxy, bones):
    """Dense (vertices, bones) array of the proxy's vertex group weights."""
    column = {g.index: bones.index(g.name) for g in proxy.vertex_groups if g.name in bones}
    dense = np.zeros((len(proxy.data.vertices), max(len(bones), 1)), dtype=np.float32)
    for v in proxy.data.vertices:
        for g in v.groups:
            j = column.get(g.group)
            if j is not None:
                dense[v.index, j] = g.weight
    return dense


def _largest(weights, count):
    """Column indices of the ``count`` largest entries per row (any order)."""
    rows, columns = weights.shape
    if columns > count:
        return np.argpartition(-weights, count - 1, axis=1)[:, :count]
    index = np.tile(np.arange(columns), (rows, 1))
    return np.pad(index, ((0, 0), (0, count - columns)), constant_values=-1)


def _normalized(index, picked):
    picked = np.where(index >= 0, picked, 0.0)
    # Strongest first: dual quaternion skinning aligns the other bones to it.
    order = np.argsort(-picked, axis=1, kind="stable")
    index, picked = np.take_along_axis(index, order, axis=1), np.take_along_axis(picked, order, axis=1)
    total = picked.sum(axis=1, keepdims=True)
    picked = np.where(total > EPSILON, picked / np.maximum(total, EPSILON), 0.0)
    return np.maximum(index, 0).astype(np.int32), picked.astype(np.float32)


def top_influences(weights, count=INFLUENCES):
    """Indices and normalized weights of the ``count`` largest entries per row."""
    index = _largest(weights, count)
    picked = np.take_along_axis(weights, np.maximum(index, 0), axis=1)
    return _normalized(index, picked)


def blend_influences(corner_bones, corner_weights, factors):
    """Strongest influences of a barycentric blend of sparse corner weights.

    corner_bones / corner_weights: (n, 3, INFLUENCES), factors: (n, 3).
    """
    n = len(factors)
    bones = corner_bones.reshape(n, CANDIDATES)
    candidates = (corner_weights * factors[:, :, None]).reshape(n, CANDIDATES)
    same = bones[:, :, None] == bones[:, None, :]
    totals = np.einsum("njm,nm->nj", same, candidates)
    # Keep each bone once: drop candidates whose bone already appeared earlier.
    totals = np.where(np.any(same & _EARLIER, axis=2), -1.0, totals)
    choice = _largest(totals, INFLUENCES)
    picked = np.take_along_axis(totals, choice, axis=1)
    index = np.take_along_axis(bones, choice, axis=1)
    return _normalized(np.where(picked > 0, index, -1), np.maximum(picked, 0.0))


def compute_weights(splat, previous=None):
    """Blend proxy weights onto the splat and store its strongest influences.

    ``previous`` is the dense proxy weight array returned by an earlier call.
    With it, only splats on proxy triangles whose weights changed are
    recomputed, which keeps updates fast while painting. Returns the dense
    proxy weights for the next call.
    """
    settings = splat.splat_rig
    bones = deform_bones(settings.armature)
    dense = proxy_weights(settings.proxy, bones)

    attributes = splat.data.attributes
    corners = np.column_stack([_read(attributes, corner_attribute(k), np.int32) for k in range(3)])
    corners = np.clip(corners, 0, len(dense) - 1)
    stored = bone_attribute(0) in attributes
    if previous is not None and stored and previous.shape == dense.shape:
        changed_vertices = np.any(dense != previous, axis=1)
        selected = np.nonzero(changed_vertices[corners].any(axis=1))[0]
        if len(selected) == 0:
            splat[WEIGHTS_KEY] = weights_key(dense, bones)
            return dense
        index = np.column_stack([_read(attributes, bone_attribute(k), np.int32) for k in range(INFLUENCES)])
        weight = np.column_stack([_read(attributes, weight_attribute(k), np.float32) for k in range(INFLUENCES)])
    else:
        selected = np.arange(len(corners))
        index = np.empty((len(corners), INFLUENCES), dtype=np.int32)
        weight = np.empty((len(corners), INFLUENCES), dtype=np.float32)

    vertex_bones = _largest(dense, INFLUENCES)
    vertex_weights = np.take_along_axis(dense, np.maximum(vertex_bones, 0), axis=1)
    vertex_weights[vertex_bones < 0] = 0.0
    vertex_bones = np.maximum(vertex_bones, 0)
    factors = np.column_stack([_read(attributes, factor_attribute(k), np.float32) for k in range(3)])
    # The skinning reads one row of the bone frames per influence: a B-bone has a row per segment.
    rows = settings.bone_frames if frames.is_current(settings.bone_frames) else None
    if rows is not None:
        positions = _read(attributes, "position", np.float32, 3)
    for start in range(0, len(selected), CHUNK):
        part = selected[start:start + CHUNK]
        c = corners[part]
        index[part], weight[part] = blend_influences(vertex_bones[c], vertex_weights[c], factors[part])
        if rows is not None:
            index[part] = frames.segment_rows(rows, index[part], positions[part])
    for k in range(INFLUENCES):
        _write(splat.data, bone_attribute(k), "INT", np.ascontiguousarray(index[:, k]))
        _write(splat.data, weight_attribute(k), "FLOAT", np.ascontiguousarray(weight[:, k]))
    splat[WEIGHTS_KEY] = weights_key(dense, bones)
    return dense


def remove_attributes(splat):
    attributes = splat.data.attributes
    for name in all_attributes():
        if name in attributes:
            attributes.remove(attributes[name])
    for key in (SHAPE_KEY, WEIGHTS_KEY):
        if key in splat:
            del splat[key]
