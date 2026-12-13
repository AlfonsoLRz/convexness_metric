"""
High-quality offline path-traced rendering using Mitsuba 3.
"""

import os
import matplotlib
import numpy as np
import mitsuba as mi


def _init_mitsuba():
    for variant in ("cuda_ad_rgb", "llvm_ad_rgb", "scalar_rgb"):
        try:
            mi.set_variant(variant)
            return variant
        except Exception:
            continue
    raise RuntimeError("No suitable Mitsuba 3 variant available.")


def scalar_to_colormap(values, cmap_name="viridis"):
    """Map scalar values in [0, 1] to linear RGB colors via a Matplotlib colormap."""
    vals = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    srgb = cmap(vals)[:, :3].astype(np.float32)
    # Convert sRGB -> linear RGB for physically based rendering in Mitsuba
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return linear.astype(np.float32)


def build_studio_base(cam_origin, cam_target, width=1200, height=900, fov=32.0):
    """Build a bright, noise-free SIGGRAPH-style studio scene dictionary."""
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6},
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "fov_axis": "y",
            "to_world": mi.ScalarTransform4f.look_at(
                origin=cam_origin,
                target=cam_target,
                up=[0, 1, 0],
            ),
            "film": {
                "type": "hdrfilm",
                "width": width,
                "height": height,
                "pixel_format": "rgb",
                "rfilter": {"type": "gaussian"},
            },
        },
        "env": {
            "type": "constant",
            "radiance": {"type": "rgb", "value": [0.92, 0.94, 0.97]},
        },
        "key_light": {
            "type": "rectangle",
            "to_world": (
                mi.ScalarTransform4f.look_at(
                    origin=[4.5, 7.5, 5.5],
                    target=cam_target,
                    up=[0, 1, 0],
                )
                @ mi.ScalarTransform4f.scale([3.5, 3.5, 1.0])
            ),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [5.5, 5.2, 4.8]}},
        },
        "fill_light": {
            "type": "rectangle",
            "to_world": (
                mi.ScalarTransform4f.look_at(
                    origin=[-5.0, 4.5, 4.0],
                    target=cam_target,
                    up=[0, 1, 0],
                )
                @ mi.ScalarTransform4f.scale([4.0, 4.0, 1.0])
            ),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [2.2, 2.4, 2.8]}},
        },
        "floor": {
            "type": "rectangle",
            "to_world": (
                mi.ScalarTransform4f.rotate([1, 0, 0], -90)
                @ mi.ScalarTransform4f.scale([40.0, 40.0, 1.0])
            ),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": [0.98, 0.98, 0.99]},
            },
        },
    }


def add_sphere_cloud(scene_dict, prefix, points, colors_linear, radius=0.02):
    """Add a point cloud of shaded ceramic spheres to a Mitsuba scene dictionary."""
    for idx, (pt, col) in enumerate(zip(points, colors_linear)):
        scene_dict[f"{prefix}_{idx}"] = {
            "type": "sphere",
            "center": [float(pt[0]), float(pt[1]), float(pt[2])],
            "radius": float(radius),
            "bsdf": {
                "type": "roughplastic",
                "diffuse_reflectance": {"type": "rgb", "value": [float(col[0]), float(col[1]), float(col[2])]},
                "alpha": 0.22,
            },
        }


def render_points(
    points,
    geometry=None,
    colors=None,
    r=0.02,
    output_path="render.png",
    spp=256,
    width=1200,
    height=900,
    cmap_name="viridis",
):
    """Render one or more point clouds with per-point scalar colors to a clean PNG."""
    _init_mitsuba()

    pts = np.asarray(points[0], dtype=np.float32)
    cols_scalar = np.asarray(colors[0], dtype=np.float32) if colors else np.ones(len(pts), dtype=np.float32)

    min_p = pts.min(axis=0)
    max_p = pts.max(axis=0)
    center = (min_p + max_p) * 0.5
    ext = max(float(np.max(max_p - min_p)), 1e-6)
    scale = 2.0 / ext

    norm_pts = (pts - center) * scale
    norm_pts[:, 1] -= float(norm_pts[:, 1].min()) - (r * scale)

    target_y = float(norm_pts[:, 1].max() + norm_pts[:, 1].min()) * 0.5
    scene_dict = build_studio_base(
        cam_origin=[0.0, target_y + 0.55, 4.2],
        cam_target=[0.0, target_y, 0.0],
        width=width,
        height=height,
    )

    rgb_lin = scalar_to_colormap(cols_scalar, cmap_name=cmap_name)
    add_sphere_cloud(scene_dict, "pt", norm_pts, rgb_lin, radius=r * scale)

    scene = mi.load_dict(scene_dict)
    img = mi.render(scene, spp=spp)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    mi.util.write_bitmap(output_path, img)
    return output_path
