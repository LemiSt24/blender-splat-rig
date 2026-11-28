# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Gaussian splat PLY files, including layouts Blender does not detect.

Blender's native PLY importer recognizes the standard 3DGS layout. Some tools
(e.g. SuperSplat) write variants, such as `opacity_linear` instead of the
logit `opacity`. Those are rewritten to the standard layout in a temporary
file before handing them to the native importer.
"""

import os
import tempfile

import bpy
import numpy as np

PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}

STANDARD_REQUIRED = {"x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
                     "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}


class SplatFormatError(Exception):
    pass


def read_header(path):
    """Return (format, elements, header_size); elements is [(name, count, [(prop, dtype)])]."""
    elements = []
    fmt = None
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise SplatFormatError("Not a PLY file")
        while True:
            line = f.readline()
            if not line:
                raise SplatFormatError("PLY header has no end_header")
            words = line.decode("ascii", "replace").split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                elements.append((words[1], int(words[2]), []))
            elif words[0] == "property":
                if words[1] == "list":
                    raise SplatFormatError("PLY list properties are not supported for splats")
                elements[-1][2].append((words[2], PLY_TYPES[words[1]]))
            elif words[0] == "end_header":
                return fmt, elements, f.tell()


def classify(path):
    """Return 'standard', 'convertible' or raise SplatFormatError with a user-facing reason."""
    fmt, elements, _ = read_header(path)
    if any(name == "chunk" for name, _, _ in elements):
        raise SplatFormatError("Compressed PLY is not supported, please export an uncompressed PLY")
    if fmt != "binary_little_endian":
        raise SplatFormatError(f"Unsupported PLY format '{fmt}'")
    props = {p for p, _ in elements[0][2]}
    if STANDARD_REQUIRED <= props:
        return "standard"
    if (STANDARD_REQUIRED - {"opacity"}) <= props and "opacity_linear" in props:
        return "convertible"
    raise SplatFormatError("PLY file does not contain Gaussian splat attributes")


def convert_to_standard(src, dst):
    """Rewrite a variant splat PLY as a standard 3DGS PLY (float32 vertex element only)."""
    _, elements, offset = read_header(src)
    name, count, props = elements[0]
    dtype = np.dtype([(p, "<" + t) for p, t in props])
    data = np.fromfile(src, dtype=dtype, count=count, offset=offset)

    columns = {p: data[p].astype(np.float32) for p, _ in props}
    if "opacity" not in columns:
        alpha = np.clip(columns.pop("opacity_linear"), 1e-6, 1.0 - 1e-6)
        columns["opacity"] = np.log(alpha / (1.0 - alpha)).astype(np.float32)

    out = np.empty(count, dtype=[(p, "<f4") for p in columns])
    for p, values in columns.items():
        out[p] = values
    with open(dst, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element {name} {count}\n".encode("ascii"))
        for p in columns:
            f.write(f"property float {p}\n".encode("ascii"))
        f.write(b"end_header\n")
        out.tofile(f)


def has_native_splats():
    return "type" in bpy.types.PointCloud.bl_rna.properties


def import_splat(context, path, upright=True):
    """Import a splat PLY and return the new object."""
    if not has_native_splats():
        raise SplatFormatError(
            "Native Gaussian splats need Blender 5.3 or newer. Import with KIRI 3DGS Render instead"
        )
    kind = classify(path)
    axes = {"forward_axis": "Z", "up_axis": "NEGATIVE_Y"} if upright else {}
    if kind == "standard":
        bpy.ops.wm.ply_import(filepath=path, **axes)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            converted = os.path.join(tmp, os.path.basename(path))
            convert_to_standard(path, converted)
            bpy.ops.wm.ply_import(filepath=converted, **axes)

    obj = context.selected_objects[0]
    if obj.type != "POINTCLOUD" or obj.data.type != "GAUSSIAN_SPLAT":
        raise SplatFormatError("Blender did not import the file as a Gaussian splat")
    obj.name = obj.data.name = os.path.splitext(os.path.basename(path))[0]
    return obj
