# Splat Rig

A Blender add-on for rigging 3D Gaussian Splats. You give splats bone weights and deform them
with an armature, just like a regular mesh. Splat orientation and scale (the covariance) are
transformed correctly, not only the splat centers.

> **Status:** early development, nothing usable yet.

## Goals

- Works with Blender's **native Gaussian splats** (5.3+, point clouds of type *3D Gaussian Splats*)
  and with **[KIRI 3DGS Render](https://github.com/Kiri-Innovation/3dgs-render-blender-addon)** objects.
- Live deformation in Geometry Nodes. Nothing is cached per frame.
- Weight painting through a proxy mesh. You can use automatic weights, the weight brush and all the
  usual tools.
- Secondary: export deformed splats as a PLY sequence (4DGS) for SuperSplat and web viewers.

## Requirements

Blender 5.1 or newer. Native splat support needs Blender 5.3 or newer.

## Development

```sh
# run tests
blender -b --factory-startup --python tests/run_tests.py

# synthetic test splat
python tools/make_synthetic_splat.py test_data/row.ply

# build the extension package
blender --command extension build --source-dir splat_rig --output-dir build
```

Put your own test splats (uncompressed `.ply`) in `test_data/`. This folder is ignored by git.

## AI disclosure

This add-on was developed using AI coding tools. Code, tests and documentation
are partly or largely AI-generated and reviewed by a human maintainer.

## License

[GPL-3.0-or-later](LICENSE), the license required for add-ons on extensions.blender.org.
