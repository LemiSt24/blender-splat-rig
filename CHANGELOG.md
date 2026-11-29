# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-01

First public version.

### Added

- Rig Blender's native Gaussian splats (Blender 5.3+) and KIRI 3DGS Render meshes (Blender 5.1+)
  with any armature: position, orientation, scale and view dependent color (spherical harmonics)
  follow the bones, live in Geometry Nodes.
- Weights from a proxy mesh built from the splat volume, with automatic weights and all of
  Blender's weight paint tools; splats update while painting and show the weights of the painted
  bone in weight colors.
- Auto-rigging through Mixamo or similar services: export a closed mesh of the splat, bring the
  rigged result back and apply further animations, also between different rest poses.
- Preserve Volume (dual quaternion skinning, like the Armature modifier option).
- B-bones, e.g. Rigify's deform bones, are followed segment by segment.
- Import of Gaussian splat PLY files, including variants Blender does not read on its own.
- Export of the posed splat as a standard 3DGS PLY file or a PLY sequence (4DGS).
- Works with motion blur, linked collections and library overrides.

[0.1.0]: https://github.com/LemiSt24/blender-splat-rig/releases/tag/v0.1.0
