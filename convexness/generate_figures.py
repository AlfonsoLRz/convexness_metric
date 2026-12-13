"""
Generate SIGGRAPH-style path-traced figures for README/media using Mitsuba 3 + OptiX Denoiser.
Computes exact line-of-sight convexness on GPU and renders noise-free, tightly framed studio figures.
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import mitsuba as mi

mi.set_variant("cuda_ad_rgb")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Linux Libertine", "STIXGeneral", "Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"


def compute_convexness_gpu(mesh_path, transform=None, num_samples=2000, seed=42):
    """Compute Asafi et al. (2013) line-of-sight convexness on GPU using Mitsuba 3."""
    t0 = time.time()
    mtype = "obj" if mesh_path.lower().endswith(".obj") else "ply"
    shape_dict = {"type": mtype, "filename": mesh_path}
    if transform is not None:
        shape_dict["to_world"] = transform

    scene = mi.load_dict({"type": "scene", "mesh": shape_dict})
    shape = scene.shapes()[0]
    bbox = shape.bbox()
    diag = float(np.linalg.norm(np.array(bbox.extents())))

    rng = np.random.default_rng(seed)
    u = rng.random((num_samples, 2), dtype=np.float32)
    ps = shape.sample_position(0.0, mi.Point2f(u[:, 0], u[:, 1]))
    p_np = np.stack([ps.p.x.numpy(), ps.p.y.numpy(), ps.p.z.numpy()], axis=1)
    n_np = np.stack([ps.n.x.numpy(), ps.n.y.numpy(), ps.n.z.numpy()], axis=1)

    n_norm = np.linalg.norm(n_np, axis=1, keepdims=True)
    n_norm[n_norm == 0] = 1.0
    n_np /= n_norm

    def check_inside(pts):
        votes = np.zeros(len(pts), dtype=np.int32)
        test_dirs = [
            np.array([0.57735027, 0.57735027, 0.57735027], dtype=np.float32),
            np.array([-0.40824829, 0.81649658, -0.40824829], dtype=np.float32),
            np.array([0.26726124, -0.53452248, 0.80178373], dtype=np.float32),
        ]
        for d in test_dirs:
            hits = np.zeros(len(pts), dtype=np.int32)
            origins = pts.copy()
            active = np.ones(len(pts), dtype=bool)
            for _ in range(32):
                idx = np.where(active)[0]
                if len(idx) == 0:
                    break
                o = origins[idx]
                ray = mi.Ray3f(
                    mi.Point3f(o[:, 0], o[:, 1], o[:, 2]),
                    mi.Vector3f(
                        np.full(len(idx), d[0]),
                        np.full(len(idx), d[1]),
                        np.full(len(idx), d[2]),
                    ),
                )
                si = scene.ray_intersect(ray)
                valid = si.is_valid().numpy()
                if not np.any(valid):
                    break
                hit_idx = idx[valid]
                hits[hit_idx] += 1
                t_hit = si.t.numpy()[valid]
                origins[hit_idx] = origins[hit_idx] + d * (t_hit[:, None] + diag * 1e-5)
                active[idx[~valid]] = False
            votes += (hits % 2 == 1).astype(np.int32)
        return votes >= 2

    eps_push = diag * 1e-4
    cand_neg = p_np - n_np * eps_push
    in_neg = check_inside(cand_neg)
    if np.sum(in_neg) < num_samples * 0.25:
        cand_pos = p_np + n_np * eps_push
        in_pos = check_inside(cand_pos)
        pushed, inside = (cand_pos, in_pos) if np.sum(in_pos) > np.sum(in_neg) else (cand_neg, in_neg)
    else:
        pushed, inside = cand_neg, in_neg

    pts = pushed[inside]

    n_pts = len(pts)
    ii, jj = np.triu_indices(n_pts, k=1)
    diff = pts[jj] - pts[ii]
    seg_len = np.linalg.norm(diff, axis=1).astype(np.float32)
    keep = seg_len > (diag * 1e-4)
    ii, jj, diff, seg_len = ii[keep], jj[keep], diff[keep], seg_len[keep]
    dirs = (diff / seg_len[:, None]).astype(np.float32)

    free_counts = np.zeros(n_pts, dtype=np.int64)
    total_counts = np.zeros(n_pts, dtype=np.int64)
    eps_t = diag * 1e-5
    batch_size = 500_000
    total_free = 0
    total_rays = len(ii)

    for s in range(0, total_rays, batch_size):
        e = min(s + batch_size, total_rays)
        d = dirs[s:e]
        sl = seg_len[s:e]
        o = pts[ii[s:e]] + d * eps_t
        ray = mi.Ray3f(mi.Point3f(o[:, 0], o[:, 1], o[:, 2]), mi.Vector3f(d[:, 0], d[:, 1], d[:, 2]))
        ray.maxt = mi.Float(sl - 2.0 * eps_t)
        occluded = scene.ray_test(ray).numpy()
        free = ~occluded
        np.add.at(free_counts, ii[s:e], free)
        np.add.at(free_counts, jj[s:e], free)
        np.add.at(total_counts, ii[s:e], 1)
        np.add.at(total_counts, jj[s:e], 1)
        total_free += int(np.sum(free))

    per_pt = free_counts / np.maximum(total_counts, 1)
    score = total_free / max(total_rays, 1)
    print(f"Computed {os.path.basename(mesh_path)}: pts={n_pts}, score={score:.5f}, time={time.time()-t0:.2f}s")
    return pts, per_pt, score, bbox


def scalar_to_linear_rgb(values, cmap_name="viridis"):
    vals = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    srgb = matplotlib.colormaps[cmap_name](vals)[:, :3].astype(np.float32)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def normalize_to_studio(pts, bbox, target_extent=1.5, x_offset=0.0, z_offset=0.0, y_base_override=None):
    bmin = np.array(bbox.min, dtype=np.float32)
    bmax = np.array(bbox.max, dtype=np.float32)
    y_base = float(y_base_override) if y_base_override is not None else float(bmin[1])
    ext = np.array([bmax[0] - bmin[0], bmax[1] - y_base, bmax[2] - bmin[2]], dtype=np.float32)
    scale = target_extent / max(float(np.max(ext)), 1e-6)
    cx = float(bmin[0] + bmax[0]) * 0.5
    cz = float(bmin[2] + bmax[2]) * 0.5

    pts_out = np.empty_like(pts)
    pts_out[:, 0] = (pts[:, 0] - cx) * scale + x_offset
    pts_out[:, 1] = (pts[:, 1] - y_base) * scale
    pts_out[:, 2] = (pts[:, 2] - cz) * scale + z_offset

    tx = (
        mi.ScalarTransform4f.translate([x_offset, 0.001, z_offset])
        @ mi.ScalarTransform4f.scale([scale, scale, scale])
        @ mi.ScalarTransform4f.translate([-cx, -y_base, -cz])
    )
    return pts_out, tx, scale


def render_clean_studio(scene_dict, width, height, spp=192):
    """
    Single-pass path trace + OptiX Denoiser + shadow-preserving pure-white studio backdrop.
    Returns (srgb_image, obj_mask).
    """
    bg_keys = {"type", "sensor", "env", "key_light", "fill_light", "floor"}
    bg_dict = {k: v for k, v in scene_dict.items() if k in bg_keys}
    bg_dict["integrator"] = {
        "type": "aov",
        "aovs": "albedo:albedo,normals:sh_normal",
        "integrator": {"type": "path", "max_depth": 6},
    }

    fg_dict = dict(scene_dict)
    fg_dict["integrator"] = {
        "type": "aov",
        "aovs": "albedo:albedo,normals:sh_normal,pos:position",
        "integrator": {"type": "path", "max_depth": 6},
    }

    bg_scene = mi.load_dict(bg_dict)
    bg_aov = mi.render(bg_scene, spp=max(48, spp // 3))
    fg_scene = mi.load_dict(fg_dict)
    fg_aov = mi.render(fg_scene, spp=spp)

    denoiser = mi.OptixDenoiser(input_size=[width, height], albedo=True, normals=True, temporal=False)
    to_sensor = fg_scene.sensors()[0].world_transform().inverse()

    bg_den = np.array(
        denoiser(bg_aov[:, :, :3], albedo=bg_aov[:, :, 3:6], normals=bg_aov[:, :, 6:9], to_sensor=to_sensor),
        dtype=np.float32,
    )
    fg_den = np.array(
        denoiser(fg_aov[:, :, :3], albedo=fg_aov[:, :, 3:6], normals=fg_aov[:, :, 6:9], to_sensor=to_sensor),
        dtype=np.float32,
    )

    pos_y = np.array(fg_aov[:, :, 10:11], dtype=np.float32)
    is_obj = (pos_y > 0.0005) & np.isfinite(pos_y)

    # Pure white shadow-preserving floor (zero noise after OptiX denoiser)
    shadow_floor = np.clip(fg_den / np.maximum(bg_den, 1e-4), 0.0, 1.0)
    # smooth residual grain, then remap so the faint far field goes exactly white
    from scipy.ndimage import gaussian_filter
    pos_y0 = np.array(fg_aov[:, :, 10:11], dtype=np.float32)
    floor_w = ((pos_y0 <= 0.0005) | ~np.isfinite(pos_y0)).astype(np.float32)
    # normalized convolution: blur the floor only, so objects do not bleed into it
    num = gaussian_filter(shadow_floor * floor_w, sigma=(2.0, 2.0, 0.0))
    den = gaussian_filter(floor_w, sigma=(2.0, 2.0, 0.0))
    shadow_floor = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 1.0)
    shadow_floor = np.clip(shadow_floor / 0.94, 0.0, 1.0)

    white_pt = float(np.percentile(bg_den, 96))
    obj_lin = np.clip(fg_den / max(white_pt, 1e-4), 0.0, 1.0)

    out_lin = np.where(is_obj, obj_lin, shadow_floor)
    srgb = np.where(out_lin <= 0.0031308, 12.92 * out_lin, 1.055 * (out_lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb, 0.0, 1.0), is_obj[:, :, 0]


def studio_base(cam_origin, cam_target, width, height, fov=26.0):
    """Centered overhead-front soft lighting so contact shadows stay compact under each model."""
    return {
        "type": "scene",
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "fov_axis": "y",
            "to_world": mi.ScalarTransform4f.look_at(origin=cam_origin, target=cam_target, up=[0, 1, 0]),
            "film": {"type": "hdrfilm", "width": width, "height": height, "pixel_format": "rgb", "rfilter": {"type": "gaussian"}},
        },
        "env": {"type": "constant", "radiance": {"type": "rgb", "value": [1.05, 1.06, 1.08]}},
        "key_light": {
            "type": "rectangle",
            "to_world": (
                mi.ScalarTransform4f.look_at(origin=[0.8, 9.5, 4.2], target=cam_target, up=[0, 1, 0])
                @ mi.ScalarTransform4f.scale([6.5, 4.5, 1.0])
            ),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [4.8, 4.7, 4.5]}},
        },
        "fill_light": {
            "type": "rectangle",
            "to_world": (
                mi.ScalarTransform4f.look_at(origin=[-2.5, 6.0, 5.5], target=cam_target, up=[0, 1, 0])
                @ mi.ScalarTransform4f.scale([5.5, 4.0, 1.0])
            ),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [2.2, 2.3, 2.5]}},
        },
        "floor": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.rotate([1, 0, 0], -90) @ mi.ScalarTransform4f.scale([80.0, 80.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.99, 0.99, 0.99]}},
        },
    }


def autocrop_with_shadows(srgb, obj_mask, pad_x=28, pad_top=18, pad_bottom=22):
    """Tightly crop to all objects and visible shadows while preserving full shadow falloff."""
    non_white = np.any(srgb < 0.97, axis=-1) | obj_mask
    ys, xs = np.where(non_white)
    H, W = srgb.shape[:2]
    y0 = max(0, int(ys.min()) - pad_top)
    y1 = min(H, int(ys.max()) + pad_bottom + 1)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(W, int(xs.max()) + pad_x + 1)
    return srgb[y0:y1, x0:x1], obj_mask[y0:y1, x0:x1]


def object_x_centers(obj_mask, expected_count):
    """Find horizontal pixel centers of the distinct objects in a cropped mask."""
    col_has = np.any(obj_mask, axis=0)
    spans = []
    in_span = False
    start = 0
    for x, val in enumerate(col_has):
        if val and not in_span:
            start = x
            in_span = True
        elif not val and in_span:
            if x - start > 15:
                spans.append((start, x - 1))
            in_span = False
    if in_span and len(col_has) - start > 15:
        spans.append((start, len(col_has) - 1))

    if len(spans) == expected_count:
        return [0.5 * (a + b) / obj_mask.shape[1] for a, b in spans]
    return [(i + 0.5) / expected_count for i in range(expected_count)]


def make_figures():
    media_dir = r"C:\Github\convexness_metric\media"
    os.makedirs(media_dir, exist_ok=True)
    cmap_name = "viridis"

    # Tight horizontal spacing: x = -2.48, -0.82, +0.82, +2.48
    specs = [
        ("Utah Teapot", r"C:\Github\convexness_metric\convexness\models\teapot.obj", 1.48, -2.48, 0.022, None),
        ("Stanford Bunny", r"D:\Datasets\Scenes\PBRT\bunny-fur\geometry\bunny.ply", 1.32, -0.82, 0.022, None),
        ("Ganesha", r"D:\Datasets\Scenes\PBRT\ganesha\geometry\ganesha.ply", 1.44, 0.82, 0.021, None),
        ("Stanford Dragon", r"D:\Datasets\Scenes\PBRT\simple\geometry\dragon.ply", 1.62, 2.52, 0.020, None),
    ]

    computed = []
    for title, path, target_ext, xo, rad, y_pct in specs:
        pts, per_pt, score, bbox = compute_convexness_gpu(path, num_samples=2000, seed=42)
        y_base_ov = float(np.min(pts[:, 1])) if y_pct is not None else None
        pts_norm, _, _ = normalize_to_studio(pts, bbox, target_extent=target_ext, x_offset=xo, y_base_override=y_base_ov)
        cols = scalar_to_linear_rgb(per_pt, cmap_name=cmap_name)
        computed.append((title, path, pts, bbox, pts_norm, per_pt, score, rad, cols, y_base_ov))

    # --- Figure 1: 4-model panoramic comparison (media/summary.png) ---
    w1, h1 = 2200, 760
    scene1 = studio_base(cam_origin=[0.0, 1.50, 6.4], cam_target=[0.0, 0.72, 0.0], width=w1, height=h1, fov=26.0)
    for m_idx, (title, path, pts_raw, bbox, pts_norm, per_pt, score, rad, cols, _) in enumerate(computed):
        for i, (p, c) in enumerate(zip(pts_norm, cols)):
            scene1[f"m{m_idx}_s{i}"] = {
                "type": "sphere",
                "center": [float(p[0]), float(p[1] + rad), float(p[2])],
                "radius": float(rad),
                "bsdf": {
                    "type": "roughplastic",
                    "diffuse_reflectance": {"type": "rgb", "value": [float(c[0]), float(c[1]), float(c[2])]},
                    "alpha": 0.20,
                },
            }

    img1_raw, mask1_raw = render_clean_studio(scene1, w1, h1, spp=512)
    img1, mask1 = autocrop_with_shadows(img1_raw, mask1_raw, pad_x=28, pad_top=14, pad_bottom=18)

    aspect1 = img1.shape[1] / img1.shape[0]
    fig_w1 = 13.5
    fig_h1 = fig_w1 / aspect1 + 1.25
    fig, ax = plt.subplots(figsize=(fig_w1, fig_h1), dpi=220)
    fig.patch.set_facecolor("white")
    ax.imshow(img1)
    ax.axis("off")

    x_centers = object_x_centers(mask1, len(computed))
    for xf, (title, _, _, _, _, _, score, _, _, _) in zip(x_centers, computed):
        ax.text(
            xf, 1.03, f"{title}\nConvexness = {score:.3f}",
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=13.5, color="#0f172a",
            linespacing=1.25,
        )

    cax = fig.add_axes([0.31, 0.095, 0.38, 0.036])
    sm = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=matplotlib.colormaps[cmap_name])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_label("Per-sample line-of-sight convexness", fontsize=11.5, color="#1e293b", labelpad=4)
    cbar.outline.set_edgecolor("#cbd5e1")
    cbar.ax.tick_params(labelsize=10.5, colors="#334155")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.17)
    out1 = os.path.join(media_dir, "summary.png")
    fig.savefig(out1, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print("Saved", out1)

    # --- Figure 2: PBRT Mesh vs Convexness Field Teaser (media/pbrt_teaser.png) ---
    ganesha = computed[2]
    dragon = computed[3]

    rendered_rows = []
    w2, h2 = 1700, 720
    for (title, path, pts_raw, bbox, _, per_pt, score, rad, cols, y_base_ov), t_ext in ((ganesha, 1.38), (dragon, 1.56)):
        mtype = "obj" if path.lower().endswith(".obj") else "ply"
        _, tx_left, _ = normalize_to_studio(pts_raw, bbox, target_extent=t_ext, x_offset=-0.95, y_base_override=y_base_ov)
        pts_right, _, _ = normalize_to_studio(pts_raw, bbox, target_extent=t_ext, x_offset=0.95, y_base_override=y_base_ov)

        scene2 = studio_base(cam_origin=[0.0, 1.35, 4.7], cam_target=[0.0, 0.68, 0.0], width=w2, height=h2, fov=26.0)
        scene2["mesh_left"] = {
            "type": mtype,
            "filename": path,
            "to_world": tx_left,
            "bsdf": {
                "type": "twosided",
                "bsdf": {
                    "type": "roughplastic",
                    "diffuse_reflectance": {"type": "rgb", "value": [0.76, 0.72, 0.67]},
                    "alpha": 0.24,
                },
            },
        }
        for i, (p, c) in enumerate(zip(pts_right, cols)):
            scene2[f"pt_{i}"] = {
                "type": "sphere",
                "center": [float(p[0]), float(p[1] + rad), float(p[2])],
                "radius": float(rad),
                "bsdf": {
                    "type": "roughplastic",
                    "diffuse_reflectance": {"type": "rgb", "value": [float(c[0]), float(c[1]), float(c[2])]},
                    "alpha": 0.20,
                },
            }

        img_raw, mask_raw = render_clean_studio(scene2, w2, h2, spp=512)
        img_c, mask_c = autocrop_with_shadows(img_raw, mask_raw, pad_x=28, pad_top=14, pad_bottom=18)
        rendered_rows.append((title, score, img_c, mask_c))

    r1_h = rendered_rows[0][2].shape[0] / rendered_rows[0][2].shape[1]
    r2_h = rendered_rows[1][2].shape[0] / rendered_rows[1][2].shape[1]
    fig_w2 = 10.8
    fig2 = plt.figure(figsize=(fig_w2, fig_w2 * (r1_h + r2_h) + 1.1), dpi=220)
    fig2.patch.set_facecolor("white")

    gs = fig2.add_gridspec(2, 1, height_ratios=[r1_h, r2_h], hspace=0.10, left=0.01, right=0.99, top=0.95, bottom=0.075)
    for row_idx, (title, score, img_c, mask_c) in enumerate(rendered_rows):
        ax = fig2.add_subplot(gs[row_idx, 0])
        ax.imshow(img_c)
        ax.axis("off")
        xc = object_x_centers(mask_c, 2)
        ax.text(
            xc[0], 1.03, f"{title} (Input Mesh)",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13.5, color="#0f172a",
        )
        ax.text(
            xc[1], 1.03, f"Line-of-Sight Convexness = {score:.3f}",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13.5, color="#0f172a",
        )

    cax2 = fig2.add_axes([0.30, 0.045, 0.40, 0.018])
    sm2 = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=matplotlib.colormaps[cmap_name])
    cbar2 = fig2.colorbar(sm2, cax=cax2, orientation="horizontal")
    cbar2.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar2.set_label("Per-sample line-of-sight convexness", fontsize=11.5, color="#1e293b", labelpad=4)
    cbar2.outline.set_edgecolor("#cbd5e1")
    cbar2.ax.tick_params(labelsize=10.5, colors="#334155")

    out2 = os.path.join(media_dir, "pbrt_teaser.png")
    fig2.savefig(out2, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig2)
    print("Saved", out2)


if __name__ == "__main__":
    make_figures()
