from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omnicloudmask import predict_from_array
from scipy import ndimage


BAND_NAMES = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
]
BAND_INDEX = {name: idx for idx, name in enumerate(BAND_NAMES)}

GT_CLEAR = 0
GT_CLOUD = 1
GT_SHADOW = 3
GT_IGNORE = 255

OCM_CLEAR = 0
OCM_THICK_CLOUD = 1
OCM_THIN_CLOUD = 2
OCM_SHADOW = 3


@dataclass(frozen=True)
class AttackSpec:
    scenario: str
    position: str
    center_yx: tuple[int, int]
    radius: int


def load_gt(mask_path: Path) -> np.ndarray:
    mask = np.load(mask_path)
    if mask.shape[-1] != 3:
        raise ValueError(f"Expected GT mask with 3 channels, got {mask.shape}")

    gt = np.full(mask.shape[:2], GT_IGNORE, dtype=np.uint8)
    gt[mask[..., 0]] = GT_CLEAR
    gt[mask[..., 1]] = GT_CLOUD
    gt[mask[..., 2]] = GT_SHADOW
    return gt


def to_ocm_input(scene: np.ndarray) -> np.ndarray:
    # OCM expects Red, Green, NIR as (3, H, W).
    return np.stack(
        [
            scene[..., BAND_INDEX["B04"]],
            scene[..., BAND_INDEX["B03"]],
            scene[..., BAND_INDEX["B08"]],
        ],
        axis=0,
    ).astype(np.float32)


def rgb_preview(scene: np.ndarray) -> np.ndarray:
    rgb = np.stack(
        [
            scene[..., BAND_INDEX["B04"]],
            scene[..., BAND_INDEX["B03"]],
            scene[..., BAND_INDEX["B02"]],
        ],
        axis=-1,
    )
    lo = np.nanpercentile(rgb, 2)
    hi = np.nanpercentile(rgb, 98)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def select_scenes(dataset_dir: Path, count: int) -> pd.DataFrame:
    tags = pd.read_csv(dataset_dir / "classification_tags.csv")
    candidates = tags[
        (tags["clear_percent"] >= 50)
        & (tags["cloud_percent"] >= 5)
        & (tags["cloud_percent"] <= 45)
        & (tags["shadows_marked"] == 1)
        & (tags["difficulty"] <= 3)
        & (tags["snow/ice"] == 0)
    ].copy()
    if candidates.empty:
        raise RuntimeError("No candidate scenes matched the pilot selection filters.")

    candidates["score"] = (
        candidates["shadow_percent"].clip(upper=15) * 2.0
        + candidates["clear_percent"] * 0.2
        - candidates["cloud_percent"] * 0.1
    )
    selected = candidates.sort_values("score", ascending=False).head(count).copy()
    return selected[
        [
            "scene",
            "difficulty",
            "shadows_marked",
            "clear_percent",
            "cloud_percent",
            "shadow_percent",
            "score",
        ]
    ]


def disk_mask(shape: tuple[int, int], center_yx: tuple[int, int], radius: int) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    cy, cx = center_yx
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2


def soft_blob(
    shape: tuple[int, int],
    center_yx: tuple[int, int],
    radius: int,
    elongation_yx: tuple[float, float] = (0.72, 1.0),
    angle_rad: float = -0.35,
) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    cy, cx = center_yx
    y = yy - cy
    x = xx - cx
    ca = np.cos(angle_rad)
    sa = np.sin(angle_rad)
    xr = x * ca - y * sa
    yr = x * sa + y * ca
    sy = max(radius * elongation_yx[0], 1.0)
    sx = max(radius * elongation_yx[1], 1.0)
    dist = (yr / sy) ** 2 + (xr / sx) ** 2
    blob = np.exp(-dist * 2.3)
    blob[dist > 1.0] = 0
    return blob.astype(np.float32)


def local_window(scene: np.ndarray, center_yx: tuple[int, int], radius: int) -> np.ndarray:
    h, w = scene.shape[:2]
    cy, cx = center_yx
    pad = int(radius * 3)
    top = max(0, cy - pad)
    bottom = min(h, cy + pad + 1)
    left = max(0, cx - pad)
    right = min(w, cx + pad + 1)
    return scene[top:bottom, left:right, :]


def physically_constrained_cloud_profile(
    scene: np.ndarray,
    center_yx: tuple[int, int],
    radius: int,
) -> np.ndarray:
    """Build a local cloud spectrum using the notebook's quantile-bounded prior.

    The source notebook optimizes a cloud profile constrained between local
    reflectance quantiles, boosted more strongly in visible/NIR than SWIR. Here
    we use the same idea deterministically so the full-scene OCM experiment stays
    fast and reproducible.
    """

    window = local_window(scene, center_yx, radius)
    local_band_min = np.nanquantile(window.reshape(-1, scene.shape[-1]), 0.35, axis=0)
    local_band_max = np.nanquantile(window.reshape(-1, scene.shape[-1]), 0.98, axis=0)
    profile_boost = np.array(
        [
            1.20,
            1.55,
            1.60,
            1.65,
            1.40,
            1.30,
            1.22,
            1.18,
            1.12,
            1.08,
            1.30,
            1.05,
            0.95,
        ],
        dtype=np.float32,
    )
    profile_lower = np.clip(local_band_min * 0.95, 0.0, 1.0)
    profile_upper = np.clip(local_band_max * profile_boost, 0.0, 1.0)
    profile_upper = np.maximum(profile_upper, profile_lower + 0.001)
    profile = profile_upper.copy()

    # Keep cirrus and SWIR plausible instead of forcing all bands to pure white.
    profile[BAND_INDEX["B10"]] = np.clip(profile[BAND_INDEX["B10"]], 0.010, 0.085)
    profile[BAND_INDEX["B11"]] = np.minimum(profile[BAND_INDEX["B11"]], 0.62)
    profile[BAND_INDEX["B12"]] = np.minimum(profile[BAND_INDEX["B12"]], 0.52)
    return np.clip(profile, profile_lower, profile_upper).astype(np.float32)


def fractal_texture(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    texture = np.zeros(shape, dtype=np.float32)
    for scale, weight in [(96, 0.45), (48, 0.30), (24, 0.18), (12, 0.07)]:
        small_shape = (max(2, shape[0] // scale + 2), max(2, shape[1] // scale + 2))
        small = rng.normal(0.0, 1.0, small_shape).astype(np.float32)
        y_idx = np.linspace(0, small_shape[0] - 1, shape[0]).astype(np.int32)
        x_idx = np.linspace(0, small_shape[1] - 1, shape[1]).astype(np.int32)
        texture += weight * small[y_idx[:, None], x_idx[None, :]]
    texture -= texture.min()
    texture /= max(texture.max(), 1e-6)
    return texture


def choose_center(clear_mask: np.ndarray, requested_yx: tuple[int, int], radius: int) -> tuple[int, int]:
    h, w = clear_mask.shape
    margin = radius + 4
    y0 = int(np.clip(requested_yx[0], margin, h - margin - 1))
    x0 = int(np.clip(requested_yx[1], margin, w - margin - 1))

    search_radius = 160
    ys = np.arange(max(margin, y0 - search_radius), min(h - margin, y0 + search_radius + 1), 8)
    xs = np.arange(max(margin, x0 - search_radius), min(w - margin, x0 + search_radius + 1), 8)
    best: tuple[float, int, int] | None = None
    for y in ys:
        for x in xs:
            region = disk_mask(clear_mask.shape, (int(y), int(x)), radius)
            clear_fraction = clear_mask[region].mean()
            if clear_fraction < 0.97:
                continue
            distance = (int(y) - y0) ** 2 + (int(x) - x0) ** 2
            candidate = (float(distance), int(y), int(x))
            if best is None or candidate < best:
                best = candidate

    if best is None:
        coords = np.argwhere(clear_mask)
        if coords.size == 0:
            raise RuntimeError("Scene has no clear pixels available for attack placement.")
        distances = np.sum((coords - np.array([[y0, x0]])) ** 2, axis=1)
        y, x = coords[int(np.argmin(distances))]
        return int(y), int(x)
    return best[1], best[2]


def make_attack_specs(gt: np.ndarray, radius: int) -> list[AttackSpec]:
    clear_mask = gt == GT_CLEAR
    h, w = gt.shape
    requested = {
        "patch_center": (h // 2, w // 2),
        # For OCM default 1000 px patch / 300 px overlap on a 1022 px image.
        "patch_overlap": (h // 2, 720),
        "patch_edge": (h // 2, 990 - radius),
    }
    specs: list[AttackSpec] = []
    for position, center in requested.items():
        actual = choose_center(clear_mask, center, radius)
        specs.append(AttackSpec("false_cloud", position, actual, radius))
        specs.append(AttackSpec("false_cloud_shadow", position, actual, radius))
    return specs


def crop_bounds(
    center_yx: tuple[int, int], radius: int, shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    cy, cx = center_yx
    h, w = shape
    top = max(0, cy - radius)
    bottom = min(h, cy + radius + 1)
    left = max(0, cx - radius)
    right = min(w, cx + radius + 1)
    return top, bottom, left, right


def paste_slices(
    center_yx: tuple[int, int], radius: int, shape: tuple[int, int]
) -> tuple[slice, slice, slice, slice]:
    top, bottom, left, right = crop_bounds(center_yx, radius, shape)
    src_top = radius - (center_yx[0] - top)
    src_left = radius - (center_yx[1] - left)
    src_bottom = src_top + (bottom - top)
    src_right = src_left + (right - left)
    return slice(top, bottom), slice(left, right), slice(src_top, src_bottom), slice(src_left, src_right)


def select_real_cloud_component(
    scene: np.ndarray,
    gt: np.ndarray,
    target_center_yx: tuple[int, int],
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a real 13-band cloud texture and smooth alpha from the same scene.

    This uses the catalogue's dense GT cloud mask only to choose a source cloud
    component. The attack target is still chosen from GT-clear pixels.
    """

    cloud = gt == GT_CLOUD
    labeled, n_labels = ndimage.label(cloud)
    if n_labels == 0:
        raise RuntimeError("No GT cloud component found for texture attack.")

    objects = ndimage.find_objects(labeled)
    h, w = gt.shape
    yy, xx = np.ogrid[:h, :w]
    candidates: list[tuple[float, int, tuple[int, int]]] = []
    for label_id, obj in enumerate(objects, start=1):
        if obj is None:
            continue
        mask = labeled[obj] == label_id
        area = int(mask.sum())
        if area < max(800, int(np.pi * radius * radius * 0.12)):
            continue
        rows, cols = np.where(labeled == label_id)
        cy = int(np.median(rows))
        cx = int(np.median(cols))
        if cy - radius < 0 or cy + radius + 1 > h or cx - radius < 0 or cx + radius + 1 > w:
            continue
        distance_to_target = (cy - target_center_yx[0]) ** 2 + (cx - target_center_yx[1]) ** 2
        if distance_to_target < (radius * 3) ** 2:
            continue
        component_crop = labeled[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1] == label_id
        fill = float(component_crop.mean())
        if fill < 0.06:
            continue
        # Prefer textured, compact clouds that do not completely fill the patch.
        score = abs(fill - 0.32) + 0.00000005 * distance_to_target
        candidates.append((score, label_id, (cy, cx)))

    if not candidates:
        raise RuntimeError("No suitable GT cloud component found for texture attack.")

    _, label_id, center = sorted(candidates, key=lambda item: item[0])[0]
    cy, cx = center
    cloud_texture = scene[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1, :].copy()
    hard_alpha = (labeled[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1] == label_id).astype(
        np.float32
    )

    # Smooth cloud boundary, keep holes/filaments from the real component, and
    # avoid opaque cut-and-paste. This is closer to optical-depth blending.
    alpha = ndimage.gaussian_filter(hard_alpha, sigma=max(2.0, radius / 18.0))
    alpha = np.clip(alpha / max(alpha.max(), 1e-6), 0.0, 1.0)
    alpha = np.power(alpha, 0.72)
    alpha *= 0.88

    # Add subtle real-texture modulation from visible brightness.
    visible = cloud_texture[..., [BAND_INDEX["B02"], BAND_INDEX["B03"], BAND_INDEX["B04"]]].mean(axis=-1)
    visible = (visible - np.percentile(visible, 5)) / max(np.percentile(visible, 95) - np.percentile(visible, 5), 1e-6)
    alpha *= np.clip(0.78 + 0.32 * visible, 0.65, 1.0)
    alpha = np.clip(alpha, 0.0, 0.90).astype(np.float32)
    return cloud_texture.astype(np.float32), alpha


def fallback_cloud_texture(scene: np.ndarray, center_yx: tuple[int, int], radius: int) -> tuple[np.ndarray, np.ndarray]:
    size = radius * 2 + 1
    profile = physically_constrained_cloud_profile(scene, center_yx, radius)
    texture = fractal_texture((size, size), seed=zlib.crc32(f"fallback|{center_yx}".encode("utf-8")))
    blob = soft_blob((size, size), (radius, radius), radius, elongation_yx=(0.75, 1.0), angle_rad=-0.35)
    alpha = np.clip(0.82 * blob * (0.78 + 0.35 * texture), 0.0, 0.88).astype(np.float32)
    cloud_texture = np.broadcast_to(profile[None, None, :], (size, size, scene.shape[-1])).copy()
    cloud_texture *= np.clip(0.90 + 0.22 * texture[..., None], 0.85, 1.10)
    return np.clip(cloud_texture, 0, 1).astype(np.float32), alpha


def apply_fake_cloud(
    scene: np.ndarray, gt: np.ndarray, spec: AttackSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    attacked = scene.copy()
    h, w = scene.shape[:2]
    try:
        cloud_texture, alpha_patch = select_real_cloud_component(scene, gt, spec.center_yx, spec.radius)
    except RuntimeError:
        cloud_texture, alpha_patch = fallback_cloud_texture(scene, spec.center_yx, spec.radius)

    dst_y, dst_x, src_y, src_x = paste_slices(spec.center_yx, spec.radius, (h, w))
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[dst_y, dst_x] = alpha_patch[src_y, src_x]
    cloud_region = alpha > 0.08

    cloud_patch = cloud_texture[src_y, src_x, :]
    attacked[dst_y, dst_x, :] = (
        attacked[dst_y, dst_x, :] * (1.0 - alpha[dst_y, dst_x, None])
        + cloud_patch * alpha[dst_y, dst_x, None]
    )

    shadow_region = np.zeros((h, w), dtype=bool)
    if spec.scenario == "false_cloud_shadow":
        cy, cx = spec.center_yx
        # Approximate a sun-cast shadow: offset down-left, elongated, darker in
        # visible/NIR and weaker in SWIR. This keeps the perturbation within a
        # physically interpretable illumination model rather than painting labels.
        shadow_center = (
            min(h - spec.radius - 1, cy + int(spec.radius * 1.35)),
            max(spec.radius + 1, cx - int(spec.radius * 1.10)),
        )
        shadow_blob = soft_blob(
            (h, w),
            shadow_center,
            int(spec.radius * 1.35),
            elongation_yx=(0.62, 1.28),
            angle_rad=-0.65,
        )
        shadow_region = shadow_blob > 0.08
        texture_seed = zlib.crc32(f"shadow|{spec.position}|{spec.center_yx}".encode("utf-8"))
        texture = fractal_texture((h, w), seed=texture_seed)
        shadow_strength = np.clip(0.68 * shadow_blob * (0.90 + 0.20 * texture), 0.0, 0.75)
        for band in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
            idx = BAND_INDEX[band]
            attacked[..., idx] = attacked[..., idx] * (1 - shadow_strength)

    return np.clip(attacked, 0, 1).astype(np.float32), cloud_region, shadow_region


def predict_ocm(
    scene: np.ndarray,
    patch_size: int,
    patch_overlap: int,
    batch_size: int,
    model_dir: Path,
) -> np.ndarray:
    pred = predict_from_array(
        to_ocm_input(scene),
        patch_size=patch_size,
        patch_overlap=patch_overlap,
        batch_size=batch_size,
        inference_device="cuda",
        destination_model_dir=model_dir,
    )
    return np.squeeze(pred).astype(np.uint8)


def dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    denom = pred_mask.sum() + gt_mask.sum()
    if denom == 0:
        return float("nan")
    return float(2 * np.logical_and(pred_mask, gt_mask).sum() / denom)


def compute_metrics(
    scene_name: str,
    scenario: str,
    position: str,
    gt: np.ndarray,
    original_pred: np.ndarray,
    attacked_pred: np.ndarray,
    attack_cloud_region: np.ndarray,
    attack_shadow_region: np.ndarray,
) -> dict[str, object]:
    valid = gt != GT_IGNORE
    gt_clear = gt == GT_CLEAR
    gt_cloud = gt == GT_CLOUD
    gt_shadow = gt == GT_SHADOW

    original_cloud = np.isin(original_pred, [OCM_THICK_CLOUD, OCM_THIN_CLOUD])
    attacked_cloud = np.isin(attacked_pred, [OCM_THICK_CLOUD, OCM_THIN_CLOUD])
    original_shadow = original_pred == OCM_SHADOW
    attacked_shadow = attacked_pred == OCM_SHADOW

    def rate(mask: np.ndarray, denom: np.ndarray) -> float:
        n = int(denom.sum())
        if n == 0:
            return float("nan")
        return float(np.logical_and(mask, denom).sum() / n)

    clear_n = int(gt_clear.sum())
    cloud_region_n = int(attack_cloud_region.sum())
    shadow_region_n = int(attack_shadow_region.sum())

    metrics = {
        "scene": scene_name,
        "scenario": scenario,
        "position": position,
        "clear_pixels": clear_n,
        "attack_cloud_pixels": cloud_region_n,
        "attack_shadow_pixels": shadow_region_n,
        "clear_pa_original": rate(original_pred == OCM_CLEAR, gt_clear),
        "clear_pa_attacked": rate(attacked_pred == OCM_CLEAR, gt_clear),
        "clear_dice_original": dice(original_pred == OCM_CLEAR, gt_clear),
        "clear_dice_attacked": dice(attacked_pred == OCM_CLEAR, gt_clear),
        "cloud_fp_original": rate(original_cloud, gt_clear),
        "cloud_fp_attacked": rate(attacked_cloud, gt_clear),
        "shadow_fp_original": rate(original_shadow, gt_clear),
        "shadow_fp_attacked": rate(attacked_shadow, gt_clear),
        "cloud_dice_original": dice(original_cloud, gt_cloud),
        "cloud_dice_attacked": dice(attacked_cloud, gt_cloud),
        "shadow_dice_original": dice(original_shadow, gt_shadow),
        "shadow_dice_attacked": dice(attacked_shadow, gt_shadow),
        "valid_area_loss_original": rate(original_pred != OCM_CLEAR, gt_clear),
        "valid_area_loss_attacked": rate(attacked_pred != OCM_CLEAR, gt_clear),
        "prediction_change_rate": rate(original_pred != attacked_pred, valid),
        "attack_cloud_pred_rate_original": rate(original_cloud, attack_cloud_region),
        "attack_cloud_pred_rate_attacked": rate(attacked_cloud, attack_cloud_region),
        "attack_shadow_pred_rate_original": rate(original_shadow, attack_shadow_region),
        "attack_shadow_pred_rate_attacked": rate(attacked_shadow, attack_shadow_region),
    }
    metrics["delta_clear_pa"] = metrics["clear_pa_attacked"] - metrics["clear_pa_original"]
    metrics["delta_cloud_fp"] = metrics["cloud_fp_attacked"] - metrics["cloud_fp_original"]
    metrics["delta_shadow_fp"] = metrics["shadow_fp_attacked"] - metrics["shadow_fp_original"]
    metrics["delta_valid_area_loss"] = (
        metrics["valid_area_loss_attacked"] - metrics["valid_area_loss_original"]
    )
    metrics["delta_attack_cloud_pred_rate"] = (
        metrics["attack_cloud_pred_rate_attacked"] - metrics["attack_cloud_pred_rate_original"]
    )
    metrics["delta_attack_shadow_pred_rate"] = (
        metrics["attack_shadow_pred_rate_attacked"] - metrics["attack_shadow_pred_rate_original"]
    )
    return metrics


def label_to_rgb(label: np.ndarray) -> np.ndarray:
    colors = np.array(
        [
            [40, 150, 80],
            [245, 245, 245],
            [240, 120, 255],
            [40, 40, 40],
            [0, 0, 0],
        ],
        dtype=np.float32,
    ) / 255.0
    out = np.zeros((*label.shape, 3), dtype=np.float32)
    out[label == OCM_CLEAR] = colors[0]
    out[label == OCM_THICK_CLOUD] = colors[1]
    out[label == OCM_THIN_CLOUD] = colors[2]
    out[label == OCM_SHADOW] = colors[3]
    out[label == GT_IGNORE] = colors[4]
    return out


def gt_to_ocm_like(gt: np.ndarray) -> np.ndarray:
    out = np.full(gt.shape, GT_IGNORE, dtype=np.uint8)
    out[gt == GT_CLEAR] = OCM_CLEAR
    out[gt == GT_CLOUD] = OCM_THICK_CLOUD
    out[gt == GT_SHADOW] = OCM_SHADOW
    return out


def save_figure(
    path: Path,
    original_scene: np.ndarray,
    attacked_scene: np.ndarray,
    gt: np.ndarray,
    original_pred: np.ndarray,
    attacked_pred: np.ndarray,
    cloud_region: np.ndarray,
    shadow_region: np.ndarray,
    title: str,
) -> None:
    diff = (original_pred != attacked_pred).astype(np.float32)
    attack_overlay = rgb_preview(attacked_scene)
    attack_overlay[cloud_region] = attack_overlay[cloud_region] * 0.35 + np.array([1.0, 1.0, 1.0]) * 0.65
    attack_overlay[shadow_region] = attack_overlay[shadow_region] * 0.35 + np.array([0.0, 0.0, 0.0]) * 0.65

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    panels = [
        (rgb_preview(original_scene), "original RGB"),
        (rgb_preview(attacked_scene), "attacked RGB"),
        (label_to_rgb(gt_to_ocm_like(gt)), "GT"),
        (label_to_rgb(original_pred), "original pred"),
        (label_to_rgb(attacked_pred), "attacked pred"),
        (diff, "prediction changed"),
    ]
    for ax, (image, subtitle) in zip(axes.ravel(), panels):
        ax.imshow(image, cmap="magma" if image.ndim == 2 else None)
        ax.set_title(subtitle)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)

    overlay_path = path.with_name(path.stem + "_attack_overlay.png")
    plt.figure(figsize=(6, 6))
    plt.imshow(attack_overlay)
    plt.title(title + " attack region")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(overlay_path, dpi=140)
    plt.close()


def run(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    results_dir = output_dir / "results"
    figures_dir = output_dir / "figures"
    predictions_dir = output_dir / "predictions"
    attacks_dir = output_dir / "attacked_inputs"
    model_dir = output_dir / "model_cache"
    for path in [results_dir, figures_dir, predictions_dir, attacks_dir, model_dir]:
        path.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset_dir": str(dataset_dir),
        "scene_count": args.scene_count,
        "attack_radius": args.attack_radius,
        "patch_size": args.patch_size,
        "patch_overlap": args.patch_overlap,
        "batch_size": args.batch_size,
        "model_dir": str(model_dir),
        "band_order": BAND_NAMES,
        "gt_channels": ["clear", "cloud", "cloud_shadow"],
        "ocm_classes": {
            "0": "clear",
            "1": "thick_cloud",
            "2": "thin_cloud",
            "3": "cloud_shadow",
        },
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    selected = select_scenes(dataset_dir, args.scene_count)
    selected.to_csv(results_dir / "selected_scenes.csv", index=False)

    all_metrics: list[dict[str, object]] = []
    for scene_name in selected["scene"]:
        scene_path = dataset_dir / "subscenes" / f"{scene_name}.npy"
        mask_path = dataset_dir / "masks" / f"{scene_name}.npy"
        scene = np.load(scene_path).astype(np.float32)
        gt = load_gt(mask_path)

        print(f"[baseline] {scene_name}", flush=True)
        original_pred = predict_ocm(
            scene, args.patch_size, args.patch_overlap, args.batch_size, model_dir
        )
        np.save(predictions_dir / f"{scene_name}_original_ocm.npy", original_pred)

        for spec in make_attack_specs(gt, args.attack_radius):
            attacked_scene, cloud_region, shadow_region = apply_fake_cloud(scene, gt, spec)
            stem = f"{scene_name}_{spec.scenario}_{spec.position}"
            print(f"[attack] {stem}", flush=True)
            attacked_pred = predict_ocm(
                attacked_scene, args.patch_size, args.patch_overlap, args.batch_size, model_dir
            )

            np.save(attacks_dir / f"{stem}_subscene.npy", attacked_scene)
            np.save(attacks_dir / f"{stem}_cloud_region.npy", cloud_region)
            np.save(attacks_dir / f"{stem}_shadow_region.npy", shadow_region)
            np.save(predictions_dir / f"{stem}_ocm.npy", attacked_pred)

            all_metrics.append(
                compute_metrics(
                    scene_name=scene_name,
                    scenario=spec.scenario,
                    position=spec.position,
                    gt=gt,
                    original_pred=original_pred,
                    attacked_pred=attacked_pred,
                    attack_cloud_region=cloud_region,
                    attack_shadow_region=shadow_region,
                )
            )
            save_figure(
                figures_dir / f"{stem}.png",
                scene,
                attacked_scene,
                gt,
                original_pred,
                attacked_pred,
                cloud_region,
                shadow_region,
                f"{scene_name} | {spec.scenario} | {spec.position}",
            )

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(results_dir / "per_attack_metrics.csv", index=False)

    summary = (
        metrics.groupby(["scenario", "position"], dropna=False)
        .agg(
            n=("scene", "count"),
            mean_delta_clear_pa=("delta_clear_pa", "mean"),
            mean_delta_cloud_fp=("delta_cloud_fp", "mean"),
            mean_delta_shadow_fp=("delta_shadow_fp", "mean"),
            mean_delta_valid_area_loss=("delta_valid_area_loss", "mean"),
            mean_prediction_change_rate=("prediction_change_rate", "mean"),
            mean_delta_attack_cloud_pred_rate=("delta_attack_cloud_pred_rate", "mean"),
            mean_delta_attack_shadow_pred_rate=("delta_attack_shadow_pred_rate", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(results_dir / "metrics_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OCM real-cloud-texture physical attack pilot experiment.")
    parser.add_argument(
        "--dataset-dir",
        default=r"C:\Users\NSS\cloud_attack\0_dataset\4172871_Sentinel-2 Cloud Mask Catalogue_cloudsen12",
    )
    parser.add_argument(
        "--output-dir",
        default=r"C:\Users\NSS\cloud_attack\experiments\fake_cloud_attack\ocm_texture_physical_pilot",
    )
    parser.add_argument("--scene-count", type=int, default=5)
    parser.add_argument("--attack-radius", type=int, default=96)
    parser.add_argument("--patch-size", type=int, default=1000)
    parser.add_argument("--patch-overlap", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
