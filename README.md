# Splat Rig

A Blender add-on for rigging 3D Gaussian Splats. You give splats bone weights and deform them
with an armature, just like a regular mesh. Splat orientation and scale (the covariance) are
transformed correctly, not only the splat centers, and the view dependent color (spherical
harmonics) turns with the splats.

![A Gaussian splat dancing with an animation from Mixamo](docs/images/breakdance.gif)

*A captured Gaussian splat, rigged through Mixamo with this add-on and playing a Mixamo dance,
rendered in Blender.*

[![Tests](https://github.com/LemiSt24/blender-splat-rig/actions/workflows/tests.yml/badge.svg)](https://github.com/LemiSt24/blender-splat-rig/actions/workflows/tests.yml)

> **Status:** first public version (0.1.0). Rigging and PLY export work for Blender's native
> splats (5.3+) and for KIRI 3DGS Render meshes (5.1+). See the [changelog](CHANGELOG.md).

## Goals

- Works with Blender's **native Gaussian splats** (5.3+, point clouds of type *3D Gaussian Splats*)
  and with **[KIRI 3DGS Render](https://github.com/Kiri-Innovation/3dgs-render-blender-addon)** objects.
- Live deformation in Geometry Nodes. Nothing is cached per frame.
- Weight painting through a proxy mesh. You can use automatic weights, the weight brush and all the
  usual tools.
- Export deformed splats as PLY files or a PLY sequence (4DGS) for SuperSplat and web viewers.

## Installation

1. Download `splat_rig-<version>.zip` from the
   [latest release](https://github.com/LemiSt24/blender-splat-rig/releases/latest).
2. In Blender, *Edit > Preferences > Get Extensions*, open the menu at the top right and choose
   *Install from Disk...*, then pick the zip file.
3. The *Splat Rig* tab appears in the 3D viewport sidebar (N).

## Usage

### 1. Import

*File > Import > Gaussian Splat (.ply)*. This also reads PLY variants Blender does not detect on
its own (e.g. some SuperSplat exports with `opacity_linear`). *Upright* converts the common splat
convention (-Y up) to Blender's Z up.

![File > Import > Gaussian Splat (.ply)](docs/images/01-import.png)

### 2. Rig

Build an armature that fits the splat, as you would for a mesh. Then select the splat, open the
*Splat Rig* tab in the sidebar (N), pick the armature and click **Rig Splat**.

This creates a hidden proxy mesh from the splat volume, gives it automatic weights, stores the
four strongest bone influences on every splat and adds a modifier that deforms the splats. The
cost per splat does not depend on the number of bones, so large rigs (Rigify, Mixamo) work too.
B-bones, which Rigify uses for smooth bends and twists along arms, legs and spine, are followed
segment by segment, so splats move like a mesh under the Armature modifier.

If a hand is close to the body, the proxy may join them and the hand drags part of the body
along. Lower *Proxy Radius* first (see [Paint weights](#4-paint-weights)). If the hand really
touches the body in the scan, click **Edit Auto-Rig Mesh**, cut the contact apart (delete a few
faces or use the knife) and then click **Rig Splat**: an edited mesh is used as the proxy.

![Splat Rig panel before rigging](docs/images/02-rig.png)

### No armature yet? Auto-rig with Mixamo

Placing bones by hand is the slow part. An auto-rigger such as [Mixamo](https://www.mixamo.com)
can do it, including skin weights, and the add-on brings the result back onto the splat:

1. Select the splat and click **Export for Auto-Rigging** in the *Splat Rig* panel. This writes a
   closed mesh of the splat (FBX or OBJ). Set *Character Faces* to the direction the character
   looks in Blender, so the file faces the front as auto-riggers expect.
2. On mixamo.com, *Upload Character*, place the markers (chin, wrists, elbows, knees, groin) and
   download the result as FBX *with skin* in its original pose (not T-pose), so its rest pose
   matches the splat.
3. In Blender, *File > Import > FBX* the download. Select the splat, pick the imported armature in
   the panel and click **Rig with Auto-Rig Result**. The add-on aligns armature and mesh to the
   splat (scale, position and turn are found automatically) and uses the auto-rigger's weighted
   mesh as the proxy.
4. For animations, download them from Mixamo as FBX *without skin*, import them and click
   **Apply Animation From** on the rigged splat. The imported armature is removed afterwards.

Auto-riggers work best with a T-pose or A-pose; splats captured in other poses may need manual
bones instead. If a hand touches the body in the scan, the exported mesh joins them there and the
auto-rigger may get the arm wrong: click **Edit Auto-Rig Mesh**, cut the contact apart (delete a
few faces or use the knife), then export again with *Rebuild Mesh* off.

### 3. Pose

Pose the armature. Position, rotation, scale and view dependent color of every splat follow the
bones. After adding, removing or renaming bones, click **Update Bones**.

![A posed splat and the panel of a rigged splat](docs/images/03-pose.png)

**Preserve Volume** blends the bone rotations as dual quaternions, like the Armature modifier
option of the same name. Plain linear blending makes a strongly twisted joint collapse (the
"candy wrapper" effect); with this option on, limbs keep their thickness. It gives the same
result as the Armature modifier, including scaled bones, and costs about 20% more time per pose.

![A forearm twisted by 150 degrees: linear blending collapses at the elbow, Preserve Volume does not](docs/images/preserve-volume.png)

### 4. Paint weights

**Paint Weights** switches to weight paint mode on the proxy. Ctrl+click a bone to pick its
group. The splats show the weights of that bone in Blender's weight colors (blue 0, red 1), with
the proxy as a wireframe in front to paint on, so you see which splats a stroke really affects.
Turn off *Show Weights on Splats* to see the weights on the proxy instead. The splat updates while
you paint; only splats near the changed part of the proxy are recomputed. **Done Painting** leaves
weight paint mode, restores the splat colors and selects the splat again.

The proxy is a regular mesh, so Blender's own weight tools work on it and the splat follows:
the *Blur* brush or *Weights > Smooth* for softer transitions, *Weights > Limit Total* for fewer
bones per area, *Weights > Normalize All* and the rest of the *Weights* menu. Each splat uses its
four strongest bones in any case.

You can also change the proxy's shape: unhide it, edit it in edit mode and give new parts weights
(e.g. select them, pick a vertex group and click *Assign*). This helps with thin parts the proxy
missed, such as antennae, which otherwise follow the nearest part of the proxy. When you leave edit
mode, every splat is mapped to the nearest face of the new shape; on large splats this takes a few
seconds.

![Weight painting with the weights shown on the splats](docs/images/04-paint.png)

If automatic weights fail for parts of the proxy (thin or sparse scans), those vertices get
weights by distance to the nearest bones and the add-on reports how many. The proxy adapts to
the splat: every splat adds a few small spheres along its flat disc, larger where splats are
sparse; faint haze and isolated floaters are left out, the hollow inside is filled, thin bridges
are cut, small holes are closed and the surface is smoothed, so the result is one clean surface
and limbs close to the body stay separate. *Proxy Radius* caps the sphere size: two spheres
together close a gap of twice the radius, so lower it for dense scans whose limbs still stick to
the body (e.g. to 0.4% of the height, which keeps a 1.5 cm gap open on a 1.7 m figure), and
raise it for sparse scans with holes. Values below 0.2% of the object size are raised to it,
because finer spheres than that leave thin parts out.

### 5. Export

*File > Export > Gaussian Splat (.ply)* or **Export Gaussian Splat** in the panel. It writes the
splat as it is posed now, in the standard 3DGS PLY layout that SuperSplat and web viewers read.

![Export options](docs/images/05-export.png)

1. *Frame Range* writes one file per frame (`name_0001.ply`, ...) for 4D playback.
2. *World* space includes object motion, *Local* writes the splat's own coordinates.
3. *Splat Convention* converts back to -Y up, so a splat imported with *Upright* is exported in
   the space of its original file.

### Rendering

Rigged splats render like any other splat in Cycles and EEVEE. Blender's own motion blur
(*Render Properties > Motion Blur*) also blurs the deformed splats, so there is nothing to set up
in the add-on.

### Using the character in other files

Rig the splat in its own file and keep splat, armature and their helper objects in one collection.
In a shot file, link that collection (*File > Link*) and use *Object > Library Override > Make* to
pose and animate it. Animation, **Apply Animation From**, *Preserve Volume* and export work in the
shot file. Weights and the rig itself (**Paint Weights**, **Update Bones**, **Remove Rig**) belong
to the character file; the panel says so for a linked splat.

### KIRI 3DGS Render

Import with KIRI as usual, using the *Verts* mode, then continue with step 2. The rig works on
KIRI's mesh and places its modifiers before KIRI's, so KIRI renders the deformed splats.
KIRI's face based objects and its realtime viewport objects cannot be rigged; the panel says
so when one of them is selected.

## Requirements

Blender 5.1 or newer. Native splats need Blender 5.3 or newer. The test suite runs on 5.1 and 5.3,
also on every push through GitHub Actions.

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

## Credits

The splat in the animation and the screenshots is "Muscular man in body armor and black pants."
by Erant ([superspl.at/scene/5f41af30](https://superspl.at/scene/5f41af30)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The dance in the animation is from [Mixamo](https://www.mixamo.com).

## License

[GPL-3.0-or-later](LICENSE), the license required for add-ons on extensions.blender.org.
