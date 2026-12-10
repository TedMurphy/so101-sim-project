#!/usr/bin/env python3
"""Generate the SIM target "cup" USD asset: ONE single combined mesh (side
wall + bottom cap + top disc, all one UsdGeom.Mesh prim) with ONE photo
texture covering the whole thing.

Why ONE mesh instead of separate Exterior/Top meshes (or a true hollow
cavity): both of those were tried and both failed, but not for the reasons
originally suspected. Direct testing (opening the generated .usd file
straight in Isaac Sim, outside Isaac Lab entirely) proved the file itself
was always correct — every mesh, material, and UV rendered exactly as
authored. The failure only showed up once Isaac Lab spawned the asset as a
RigidObject into the live training/rollout environment: in THAT specific
pipeline, only the FIRST Mesh prim under a RigidBodyAPI-applied parent ever
rendered — any additional sibling Mesh prim was silently dropped from the
render (while still fully present/selectable in the USD stage, which is
exactly why it looked "correct" under direct inspection but never showed up
in an actual policy-observation debug image). Switching to a single
combined mesh with a single material sidesteps that limitation entirely —
confirmed working via a solid-color test, then a UV-orientation "compass"
test, before this real version was built.

UV orientation: mesh (x, y) maps directly to texture (u, v) via
    u = (-x / R_OUTER + 1) / 2        <- note the MINUS sign
    v = ( y / R_OUTER + 1) / 2
The minus sign on x was determined empirically (a red/green/blue/white
quadrant test texture showed a pure left-right mirror with no vertical
flip) and matches the same X-negation convention this project's own
real-world -> Isaac-world calibration already uses elsewhere
(real_world_to_isaac() in cylinder_to_target_env_cfg.py / run_policy_in_sim.py).
If you ever change how the source photo is cropped/oriented, re-verify this
with the compass-texture trick rather than assuming it still holds:
generate a quadrant-colored PNG, render it on the cup, and see which
quadrant lands where in an actual debug_sim_ep*.png.

Because every point (wall rim, bottom rim, both centers) shares the same
(x, y)-based UV formula, the wall and bottom cap naturally sample the outer
rim of the texture (stretched around the circumference / mirrored on the
bottom) rather than anything texture-mapped specially — which is fine,
since from this project's near-overhead camera angle the wall and bottom
are barely visible anyway.

The texture (cup_texture.png, cropped from an actual debug_real_ep*_frame0
overhead frame of the real cup, see crop_texture.py) must sit in the SAME
folder as the output .usd file — USD resolves a relative asset path against
the referencing layer's own directory, not the current working directory —
so copy BOTH files together into assets/usd/.

Dimensions: 8.75cm outer diameter (measured off the real cup), 5cm tall
(matches TARGET_HEIGHT=0.050 in cylinder_to_target_env_cfg.py). Authored at
real-world size directly, in meters, Z-up, so no scale-factor hack is
needed in the env cfg's UsdFileCfg.

Run with any Python that has `pxr` (USD) importable — either a plain
python3 with `pip install usd-core`, or Isaac Lab's own bundled python (it
already ships pxr, so no extra install needed there either). This script
does NOT launch Isaac Sim/AppLauncher — it's pure USD authoring.

Usage:
    python3 make_cup.py                      # writes ./Cup.usd next to this script
    python3 make_cup.py --out /path/to/Cup.usd
"""
import argparse
import math
import shutil
from pathlib import Path

from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Sdf, Gf, Vt

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument(
    "--out", type=str, default=str(Path(__file__).resolve().parent / "Cup.usd"),
    help="Output .usd/.usda path (default: Cup.usd next to this script). "
         "Point this directly at your assets/usd/ folder, next to "
         "Cylinder.usd/TargetCircle.usd, to skip a manual copy step.",
)
_parser.add_argument(
    "--texture", type=str, default=str(Path(__file__).resolve().parent / "cup_texture.png"),
    help="Source texture PNG to copy next to --out (default: cup_texture.png "
         "next to this script) — build it with crop_texture.py first. It's "
         "copied, not referenced in place, because the .usd file points to "
         "it with a relative path that must resolve next to wherever --out "
         "actually lands.",
)
_parser.add_argument(
    "--diameter-cm", type=float, default=8.75,
    help="Outer diameter of the real object, in cm, measured with a ruler/calipers "
         "(default: 8.75, the cup this script was originally written for).",
)
_parser.add_argument(
    "--height-cm", type=float, default=5.0,
    help="Height of the real object, in cm (default: 5.0 — matches "
         "TARGET_HEIGHT=0.050 in cylinder_to_target_env_cfg.py for the cup; "
         "change this to match whatever TARGET_HEIGHT is for your object).",
)
_parser.add_argument(
    "--roughness", type=float, default=0.4,
    help="UsdPreviewSurface roughness for the photo material (default: 0.4).",
)
_args = _parser.parse_args()
OUT_PATH = _args.out
TEXTURE_SRC = _args.texture
TEXTURE_FILENAME = "cup_texture.png"  # referenced from the USD by this relative name

R_OUTER = _args.diameter_cm / 100 / 2  # cm -> m, diameter -> radius
HEIGHT = _args.height_cm / 100
N_SEG = 48            # radial resolution — plenty smooth for an overhead camera
ROUGHNESS = _args.roughness


def ring(radius, z, n):
    return [
        Gf.Vec3f(radius * math.cos(2 * math.pi * i / n),
                 radius * math.sin(2 * math.pi * i / n),
                 z)
        for i in range(n)
    ]


def uv_of(p):
    """World (x, y) -> texture (u, v). The minus sign on x is NOT a typo —
    see the module docstring for how/why this was determined empirically."""
    return Gf.Vec2f((-p[0] / R_OUTER + 1) / 2, (p[1] / R_OUTER + 1) / 2)


def build_body():
    """One combined mesh: side wall + bottom cap (facing down) + top cap
    (facing up), sharing a single UV field keyed purely on each point's
    (x, y) — see uv_of(). Must be ONE mesh, not several siblings — see the
    module docstring for why."""
    n = N_SEG
    outer_bottom = ring(R_OUTER, 0.0, n)
    outer_top = ring(R_OUTER, HEIGHT, n)
    points = list(outer_bottom) + list(outer_top)
    bottom_center_idx = len(points)
    points.append(Gf.Vec3f(0, 0, 0.0))
    top_center_idx = len(points)
    points.append(Gf.Vec3f(0, 0, HEIGHT))

    OB, OT = 0, n
    uvs = [uv_of(p) for p in points]

    face_counts, face_indices = [], []

    def add_quad(a, b, c, d):
        face_counts.append(4)
        face_indices.extend([a, b, c, d])

    def add_tri(a, b, c):
        face_counts.append(3)
        face_indices.extend([a, b, c])

    for i in range(n):
        j = (i + 1) % n
        add_quad(OB + i, OB + j, OT + j, OT + i)            # side wall, facing outward
        add_tri(bottom_center_idx, OB + j, OB + i)          # bottom cap, facing down
        add_tri(top_center_idx, OT + i, OT + j)             # top cap, facing up

    return points, face_counts, face_indices, uvs


def make_textured_material(stage, path, texture_filename, roughness):
    """UsdPreviewSurface whose diffuseColor comes from a UV texture file,
    the same UsdUVTexture + primvar-reader pattern this project's own
    run_policy_in_sim.py already uses successfully for the mat's
    graphpaper texture."""
    mat = UsdShade.Material.Define(stage, path)

    uv_reader = UsdShade.Shader.Define(stage, f"{path}/UVReader")
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv_output = uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    tex = UsdShade.Shader.Define(stage, f"{path}/TexReader")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture_filename)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_output)
    tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    tex_a = tex.CreateOutput("a", Sdf.ValueTypeNames.Float)

    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_rgb)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    # Texture's alpha channel (255 inside the circular cup photo, feathered
    # to 0 right at the disc's edge) drives opacity. opacityThreshold makes
    # this a hard cutout rather than true alpha blending — simpler and more
    # robust across render paths, and this project's own env cfg already
    # turns on rtx.raytracing.fractionalCutoutOpacity, which is specifically
    # for this.
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex_a)
    shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def add_mesh_prim(stage, path, points, face_counts, face_indices, uvs, apply_collision):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)  # render as-authored, no Catmull-Clark smoothing
    # Double-sided so it renders correctly regardless of face-winding
    # direction or which render path is looking at it — cheap insurance,
    # costs nothing for a static, non-overlapping prop like this.
    mesh.CreateDoubleSidedAttr(True)

    primvars_api = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    st = primvars_api.CreatePrimvar("st", Sdf.ValueTypeNames.Float2Array, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray(uvs))

    if apply_collision:
        collision_api = UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        collision_api.CreateCollisionEnabledAttr(True)  # collision_props in the env cfg overrides this to False anyway
        mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        mesh_collision_api.CreateApproximationAttr("convexHull")  # non-kinematic dynamic bodies need a convex approx in PhysX

    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
    if extent:
        mesh.CreateExtentAttr(extent)
    return mesh


def main():
    points, counts, indices, uvs = build_body()

    out_path = Path(OUT_PATH)
    texture_dst = out_path.parent / TEXTURE_FILENAME
    texture_src = Path(TEXTURE_SRC)
    if texture_src.resolve() != texture_dst.resolve():
        shutil.copyfile(texture_src, texture_dst)

    stage = Usd.Stage.CreateNew(OUT_PATH)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/Cup")
    stage.SetDefaultPrim(root.GetPrim())

    # ── Physics schemas ────────────────────────────────────────────────────
    # RigidObjectCfg's rigid_props/mass_props/collision_props only OVERRIDE
    # attribute values on schemas that already exist in the referenced USD —
    # they don't apply the schemas themselves. A plain pxr-authored mesh
    # needs them added explicitly, or Isaac Lab fails with "Expected exactly
    # one RigidBodyAPI prim ... found 0" at env creation.
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(0.001)  # placeholder — mass_props in the env cfg overrides this anyway

    # ONE mesh — see module docstring for why this matters.
    body_mesh = add_mesh_prim(stage, "/Cup/Body", points, counts, indices, uvs, apply_collision=True)
    photo_mat = make_textured_material(stage, "/Cup/Looks/CupPhoto", TEXTURE_FILENAME, ROUGHNESS)
    UsdShade.MaterialBindingAPI.Apply(body_mesh.GetPrim()).Bind(photo_mat)

    stage.GetRootLayer().Save()
    print(f"Wrote {OUT_PATH}")
    print(f"Copied texture to {texture_dst}")
    print(f"  verts={len(points)} faces={len(counts)}")
    print(f"  outer_dia={2*R_OUTER*100:.1f}cm height={HEIGHT*100:.1f}cm")


if __name__ == "__main__":
    main()