# Splat Rig

A Blender add-on for rigging 3D Gaussian Splats. You give splats bone weights and deform them
with an armature, just like a regular mesh. Splat orientation and scale (the covariance) are
transformed correctly, not only the splat centers, and the view dependent color (spherical
harmonics) turns with the splats.

> **Status:** early development. Rigging and PLY export work for Blender's native splats (5.3+)
> and for KIRI 3DGS Render meshes (5.1+).

## Goals

- Works with Blender's **native Gaussian splats** (5.3+, point clouds of type *3D Gaussian Splats*)
  and with **[KIRI 3DGS Render](https://github.com/Kiri-Innovation/3dgs-render-blender-addon)** objects.
- Live deformation in Geometry Nodes. Nothing is cached per frame.
- Weight painting through a proxy mesh. You can use automatic weights, the weight brush and all the
  usual tools.
- Export deformed splats as PLY files or a PLY sequence (4DGS) for SuperSplat and web viewers.

## Usage

1. **Import** with *File > Import > Gaussian Splat (.ply)*. This also reads PLY variants Blender
   does not detect on its own (e.g. some SuperSplat exports with `opacity_linear`). *Upright*
   converts the common splat convention (-Y up) to Blender's Z up.
2. **Build an armature** that fits the splat, as you would for a mesh.
3. Select the splat, open the *Splat Rig* tab in the sidebar (N), pick the armature and click
   **Rig Splat**. This creates a proxy mesh from the splat volume, gives it automatic weights and
   adds two modifiers to the splat: one transfers the proxy weights, one deforms the splats.
4. **Pose** the armature. Position, rotation, scale and view dependent color of every splat
   follow the bones.
5. **Paint Weights** switches to weight paint mode on the proxy (Ctrl+click a bone to pick its
   group). The splat updates live while you paint. **Bake Weights** stores the result on the
   splat, which makes posing and playback much faster.

6. **Export** with *File > Export > Gaussian Splat (.ply)* (or the button in the panel). It writes
   the splat as it is posed now, in the standard 3DGS PLY layout that SuperSplat and web viewers
   read. *Frame Range* writes one file per frame (`name_0001.ply`, ...) for 4D playback.
   *World* space includes object motion; *Splat Convention* converts back to -Y up, so a splat
   imported with *Upright* is exported in the space of its original file.

### KIRI 3DGS Render

Import with KIRI as usual, using the *Verts* mode, then continue with step 2. The rig works on
KIRI's mesh and places its modifiers before KIRI's, so KIRI renders the deformed splats.
KIRI's face based objects and its realtime viewport objects cannot be rigged; the panel says
so when one of them is selected.

If automatic weights fail for parts of the proxy (thin or sparse scans), those vertices get
weights by distance to the nearest bones and the add-on reports how many. *Proxy Radius*
controls how thick the proxy is; larger values close holes but can glue limbs together.

## Requirements

Blender 5.1 or newer. Native splats need Blender 5.3 or newer. The test suite runs on 5.1 and 5.3.

## Development

```sh
# run tests
blender -b --factory-startup --python tests/run_tests.py

# synthetic test splat
python tools/make_synthetic_splat.py test_data/row.ply

# build the extension package
mkdir -p build && blender --command extension build --source-dir splat_rig --output-dir build
```

Put your own test splats (uncompressed `.ply`) in `test_data/`. This folder is ignored by git.

## AI disclosure

This add-on was developed using AI coding tools. Code, tests and documentation
are partly or largely AI-generated and reviewed by a human maintainer.

## License

[GPL-3.0-or-later](LICENSE), the license required for add-ons on extensions.blender.org.
