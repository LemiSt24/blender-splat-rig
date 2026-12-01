# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.1] - 2026-12-01

### Fixed

- Weights changed on the proxy outside of Paint Weights (weight paint mode entered on the proxy
  directly, the Weights menu, vertex groups in edit mode) now reach the splats too; before, the
  splats kept their old weights and tore apart when posed. Such files are repaired by the next
  change to the proxy; on large splats this first update takes a few seconds.
- Editing the proxy's shape no longer leaves splats mapped to the wrong vertices: after leaving
  edit mode they are mapped to the new shape. Thin parts the proxy missed, such as antennae, can
  now be modelled into it (see Paint weights in the README).
- A Proxy Radius below 0.2% of the object size is raised to it, with a note in the report; smaller
  values left thin parts such as wings out of the proxy or built no proxy at all.
- If the proxy comes out empty (splats too far apart for the Proxy Radius), Rig Splat and the
  auto-rig operators report it instead of failing with a Python error.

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

[0.1.1]: https://github.com/LemiSt24/blender-splat-rig/releases/tag/v0.1.1
[0.1.0]: https://github.com/LemiSt24/blender-splat-rig/releases/tag/v0.1.0
