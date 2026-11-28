# SPDX-License-Identifier: GPL-3.0-or-later
"""Small helpers for generating Geometry Nodes trees from Python."""

import bpy


def new_geometry_tree(name, inputs=()):
    """Create or clear a geometry node group with Geometry in/out plus extra inputs.

    ``inputs`` is a sequence of (name, socket_type) tuples.
    """
    wanted = [("Geometry", "INPUT", "NodeSocketGeometry")]
    wanted += [(socket_name, "INPUT", socket_type) for socket_name, socket_type in inputs]
    wanted.append(("Geometry", "OUTPUT", "NodeSocketGeometry"))

    tree = bpy.data.node_groups.get(name)
    if tree is None:
        tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.nodes.clear()
    current = [
        (item.name, item.in_out, item.socket_type)
        for item in tree.interface.items_tree
        if item.item_type == "SOCKET"
    ]
    # Recreating sockets gives them new identifiers, which would drop the
    # values modifiers store for them, so keep a matching interface.
    if current != wanted:
        tree.interface.clear()
        for socket_name, in_out, socket_type in wanted:
            tree.interface.new_socket(socket_name, in_out=in_out, socket_type=socket_type)
    return tree


def set_modifier_input(modifier, name, value):
    """Set a Geometry Nodes modifier input by interface socket name."""
    identifier = next(
        item.identifier
        for item in modifier.node_group.interface.items_tree
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name == name
    )
    props = getattr(modifier, "properties", None)
    if props is not None:  # Blender 5.3+
        getattr(props.inputs, identifier).value = value
    else:
        modifier[identifier] = value


class Builder:
    def __init__(self, tree):
        self.tree = tree
        self.x = 0
        self.group_in = self.node("NodeGroupInput")
        self.group_out = self.node("NodeGroupOutput")

    def node(self, idname, inputs=None, **props):
        node = self.tree.nodes.new(idname)
        for key, value in props.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set_input(node, key, value)
        node.location = (self.x, 0)
        self.x += 30
        return node

    def set_input(self, node, key, value):
        socket = node.inputs[key]
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def link(self, from_socket, to_socket):
        self.tree.links.new(from_socket, to_socket)

    def math(self, op, a, b=None):
        node = self.node("ShaderNodeMath", operation=op)
        self.set_input(node, 0, a)
        if b is not None:
            self.set_input(node, 1, b)
        return node.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        node = self.node("ShaderNodeVectorMath", operation=op)
        self.set_input(node, 0, a)
        if b is not None:
            self.set_input(node, 1, b)
        if scale is not None:
            self.set_input(node, "Scale", scale)
        scalar_ops = {"DOT_PRODUCT", "LENGTH", "DISTANCE"}
        return node.outputs["Value"] if op in scalar_ops else node.outputs["Vector"]

    def named_attribute(self, name, data_type):
        return self.node(
            "GeometryNodeInputNamedAttribute", {"Name": name}, data_type=data_type
        ).outputs["Attribute"]

    def store(self, geometry, name, value, data_type, selection=None):
        inputs = {"Geometry": geometry, "Name": name, "Value": value}
        if selection is not None:
            inputs["Selection"] = selection
        return self.node(
            "GeometryNodeStoreNamedAttribute", inputs, data_type=data_type, domain="POINT"
        ).outputs[0]
