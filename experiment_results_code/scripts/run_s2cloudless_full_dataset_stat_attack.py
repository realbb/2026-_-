from __future__ import annotations

import argparse
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import s2cloudless
from s2cloudless import S2PixelCloudDetector
from s2cloudless.cloud_detector import MODEL_FILENAME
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

S2C_CLEAR = 0
S2C_CLOUD = 1


@dataclass(frozen=True)
class CloudPrior:
    area_quantiles: np.ndarray
    eccentricity_quantiles: np.ndarray
    axis_ratio_quantiles: np.ndarray
    contrast_quantiles: np.ndarray
    band_q50: np.ndarray
    band_q75: np.ndarray
    band_q95: np.ndarray
    shadow_band_q50: np.ndarray
    shadow_offset_distance: np.ndarray
    shadow_angle_deg: np.ndarray


@dataclass
class GeneratedCloud:
    center_yx: tuple[int, int]
    area_target: float
    axis_ratio: float
    eccentricity: float
    angle_rad: float
    alpha_pixels: int


def load_gt(mask_path: Path) -> np.ndarray:
    mask = np.load(mask_path)
    gt = np.full(mask.shape[:2], GT_IGNORE, dtype=np.uint8)
    gt[mask[..., 0]] = GT_CLEAR
    gt[mask[..., 1]] = GT_CLOUD
    gt[mask[..., 2]] = GT_SHADOW
    return gt


def to_ocm_input(scene: np.ndarray) -> np.ndarray:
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
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def load_prior(stats_dir: Path) -> CloudPrior:
    components = pd.read_csv(stats_dir / "component_shape_texture_stats.csv")
    quantiles = pd.read_csv(stats_dir / "sampled_quantiles_by_class.csv")
    shadow_geometry = pd.read_csv(stats_dir / "shadow_geometry_stats.csv")

    cloud_components = components[components["class"] == "cloud"]
    area_quantiles = cloud_components["area_px"].quantile([0.90, 0.93, 0.95, 0.97]).to_numpy()
    # Keep large clouds realistic but avoid whole-scene blanket components.
    area_quantiles = np.clip(area_quantiles, 1200.0, 14000.0)
    eccentricity_quantiles = cloud_components["eccentricity"].quantile([0.35, 0.50, 0.75, 0.90]).to_numpy()
    axis_ratio_quantiles = cloud_components["axis_ratio"].quantile([0.35, 0.50, 0.75, 0.90]).to_numpy()
    contrast_quantiles = cloud_components["visible_contrast_p95_p05"].quantile([0.50, 0.75, 0.90, 0.95]).to_numpy()

    def band_values(class_name: str, column: str) -> np.ndarray:
        rows = quantiles[(quantiles["class"] == class_name) & (quantiles["feature"].isin(BAND_NAMES))]
        rows = rows.set_index("feature").loc[BAND_NAMES]
        return rows[column].to_numpy(dtype=np.float32)

    shadow_dist = shadow_geometry["distance_px"].clip(15, 120).to_numpy(dtype=np.float32)
    shadow_angle = shadow_geometry["angle_deg"].to_numpy(dtype=np.float32)
    shadow_angle = shadow_angle[np.isfinite(shadow_angle)]
    if shadow_angle.size == 0:
        shadow_angle = np.array([-135.0], dtype=np.float32)

    return CloudPrior(
        area_quantiles=area_quantiles,
        eccentricity_quantiles=eccentricity_quantiles,
        axis_ratio_quantiles=axis_ratio_quantiles,
        contrast_quantiles=contrast_quantiles,
        band_q50=band_values("cloud", "q50"),
        band_q75=band_values("cloud", "q75"),
        band_q95=band_values("cloud", "q95"),
        shadow_band_q50=band_values("shadow", "q50"),
        shadow_offset_distance=shadow_dist,
        shadow_angle_deg=shadow_angle,
    )


def interpolate_prior(rng: np.random.Generator, values: np.ndarray) -> float:
    lo = values[:-1]
    hi = values[1:]
    idx = int(rng.integers(0, len(lo)))
    return float(rng.uniform(lo[idx], hi[idx]))


def fractal_noise(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    out = np.zeros(shape, dtype=np.float32)
    for sigma, weight in [(18.0, 0.45), (9.0, 0.28), (4.0, 0.18), (2.0, 0.09)]:
        noise = rng.normal(0.0, 1.0, shape).astype(np.float32)
        out += weight * ndimage.gaussian_filter(noise, sigma=sigma, mode="reflect")
    out -= out.min()
    out /= max(out.max(), 1e-6)
    return out


def procedural_cloud_patch(
    rng: np.random.Generator,
    prior: CloudPrior,
    opacity: float,
) -> tuple[np.ndarray, np.ndarray, GeneratedCloud]:
    area = interpolate_prior(rng, prior.area_quantiles)
    axis_ratio = interpolate_prior(rng, prior.axis_ratio_quantiles)
    eccentricity = interpolate_prior(rng, prior.eccentricity_quantiles)
    contrast = interpolate_prior(rng, prior.contrast_quantiles)
    angle = float(rng.uniform(-math.pi, math.pi))

    minor = math.sqrt(area / (math.pi * axis_ratio))
    major = minor * axis_ratio
    pad = int(max(major, minor) * 2.2 + 18)
    size = max(65, pad * 2 + 1)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    cy = cx = (size - 1) / 2.0
    y = yy - cy
    x = xx - cx
    ca = math.cos(angle)
    sa = math.sin(angle)
    xr = x * ca - y * sa
    yr = x * sa + y * ca
    dist = np.sqrt((xr / max(major, 1.0)) ** 2 + (yr / max(minor, 1.0)) ** 2)

    boundary_noise = ndimage.gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), sigma=max(3.0, minor / 5.0))
    boundary_noise -= boundary_noise.mean()
    boundary_noise /= max(boundary_noise.std(), 1e-6)
    dist = dist - 0.16 * boundary_noise

    # Soft transition width follows the measured cloud edge profile: several px,
    # not a hard binary paste.
    edge_width = float(rng.uniform(0.10, 0.18))
    alpha = 1.0 / (1.0 + np.exp((dist - 1.0) / edge_width))
    alpha[dist > 1.55] = 0.0

    texture = fractal_noise((size, size), rng)
    holes = fractal_noise((size, size), rng)
    alpha *= np.clip(0.72 + 0.42 * texture, 0.0, 1.0)
    alpha *= np.clip(1.18 - 0.55 * (holes > 0.72).astype(np.float32), 0.48, 1.0)
    alpha = ndimage.gaussian_filter(alpha, sigma=1.2)
    alpha = np.clip(alpha / max(alpha.max(), 1e-6) * opacity, 0.0, opacity).astype(np.float32)

    strength = rng.uniform(0.35, 0.72)
    profile = prior.band_q50 + strength * (prior.band_q95 - prior.band_q50)
    profile = np.minimum(profile, prior.band_q95)
    texture_scale = 1.0 + (texture - 0.5) * (contrast / max(float(profile[[1, 2, 3]].mean()), 1e-3))
    texture_scale = np.clip(texture_scale, 0.70, 1.32)
    cloud_patch = profile[None, None, :] * texture_scale[..., None]

    # Keep OCM-visible bands comfortably inside the real cloud distribution.
    for band in ["B03", "B04", "B08"]:
        idx = BAND_INDEX[band]
        cloud_patch[..., idx] = np.maximum(cloud_patch[..., idx], prior.band_q75[idx] * 0.95)
    cloud_patch[..., BAND_INDEX["B10"]] = np.clip(cloud_patch[..., BAND_INDEX["B10"]], prior.band_q50[BAND_INDEX["B10"]], prior.band_q95[BAND_INDEX["B10"]])

    generated = GeneratedCloud(
        center_yx=(0, 0),
        area_target=area,
        axis_ratio=axis_ratio,
        eccentricity=eccentricity,
        angle_rad=angle,
        alpha_pixels=int((alpha > 0.08).sum()),
    )
    return np.clip(cloud_patch, 0.0, 1.0).astype(np.float32), alpha, generated


def choose_centers(
    clear_mask: np.ndarray,
    rng: np.random.Generator,
    count: int,
    min_separation: int,
    margin: int,
) -> list[tuple[int, int]]:
    dist = ndimage.distance_transform_edt(clear_mask)
    h, w = clear_mask.shape
    edge_ok = np.zeros_like(clear_mask, dtype=bool)
    edge_ok[margin : h - margin, margin : w - margin] = True
    threshold = max(12, margin)
    coords = np.argwhere((dist >= threshold) & edge_ok)
    while coords.size == 0 and threshold > 4:
        threshold = int(threshold * 0.75)
        coords = np.argwhere((dist >= threshold) & edge_ok)
    if coords.size == 0:
        return []

    centers: list[tuple[int, int]] = []
    order = rng.permutation(len(coords))
    for idx in order:
        y, x = coords[idx]
        center = (int(y), int(x))
        if all((center[0] - other[0]) ** 2 + (center[1] - other[1]) ** 2 >= min_separation**2 for other in centers):
            centers.append(center)
        if len(centers) == count:
            break
    return centers


def paste_patch(
    base: np.ndarray,
    patch: np.ndarray,
    alpha: np.ndarray,
    center_yx: tuple[int, int],
    region_alpha: np.ndarray,
) -> None:
    h, w = base.shape[:2]
    ph, pw = alpha.shape
    cy, cx = center_yx
    raw_top = cy - ph // 2
    raw_left = cx - pw // 2
    top = max(0, raw_top)
    left = max(0, raw_left)
    bottom = min(h, raw_top + ph)
    right = min(w, raw_left + pw)
    if bottom <= top or right <= left:
        return
    src_top = top - raw_top
    src_left = left - raw_left
    src_bottom = src_top + (bottom - top)
    src_right = src_left + (right - left)

    a = alpha[src_top:src_bottom, src_left:src_right]
    p = patch[src_top:src_bottom, src_left:src_right, :]
    base[top:bottom, left:right, :] = base[top:bottom, left:right, :] * (1.0 - a[..., None]) + p * a[..., None]
    region_alpha[top:bottom, left:right] = np.maximum(region_alpha[top:bottom, left:right], a)


def apply_stats_attack(
    scene: np.ndarray,
    gt: np.ndarray,
    prior: CloudPrior,
    rng: np.random.Generator,
    count: int,
    opacity: float,
    include_shadow: bool,
    target_clear_fraction: float | None = None,
    max_clouds: int = 250,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[GeneratedCloud]]:
    attacked = scene.copy()
    clear_mask = gt == GT_CLEAR
    region_alpha = np.zeros(scene.shape[:2], dtype=np.float32)
    shadow_alpha = np.zeros(scene.shape[:2], dtype=np.float32)
    generated_rows: list[GeneratedCloud] = []

    if target_clear_fraction is None:
        centers = choose_centers(clear_mask, rng, count=count, min_separation=140, margin=115)
    else:
        centers = []

    target_pixels = None
    if target_clear_fraction is not None:
        target_pixels = int(clear_mask.sum() * target_clear_fraction)

    attempts = 0
    while True:
        if target_pixels is None:
            if len(generated_rows) >= len(centers):
                break
            center = centers[len(generated_rows)]
        else:
            covered_clear = int(np.logical_and(region_alpha > 0.08, clear_mask).sum())
            if covered_clear >= target_pixels or len(generated_rows) >= max_clouds:
                break
            available = np.logical_and(clear_mask, region_alpha <= 0.08)
            margin = 80 if covered_clear < target_pixels * 0.75 else 40
            min_sep = 70 if covered_clear < target_pixels * 0.75 else 25
            chosen = choose_centers(available, rng, count=1, min_separation=min_sep, margin=margin)
            attempts += 1
            if not chosen:
                if margin > 20:
                    chosen = choose_centers(available, rng, count=1, min_separation=10, margin=20)
                if not chosen or attempts > max_clouds * 3:
                    break
            center = chosen[0]

        patch, alpha, generated = procedural_cloud_patch(rng, prior, opacity)
        paste_patch(attacked, patch, alpha, center, region_alpha)
        generated.center_yx = center
        generated_rows.append(generated)

        if include_shadow:
            distance = float(rng.choice(prior.shadow_offset_distance))
            angle = math.radians(float(rng.choice(prior.shadow_angle_deg)))
            sy = int(round(center[0] + distance * math.sin(angle)))
            sx = int(round(center[1] + distance * math.cos(angle)))
            shadow = ndimage.gaussian_filter(alpha, sigma=5.0)
            shadow = np.clip(shadow / max(shadow.max(), 1e-6) * rng.uniform(0.45, 0.72), 0.0, 0.75)
            paste_shadow(attacked, shadow, (sy, sx), shadow_alpha)

    return np.clip(attacked, 0.0, 1.0).astype(np.float32), region_alpha > 0.08, shadow_alpha > 0.08, generated_rows


def paste_shadow(base: np.ndarray, alpha: np.ndarray, center_yx: tuple[int, int], shadow_alpha: np.ndarray) -> None:
    h, w = base.shape[:2]
    ph, pw = alpha.shape
    cy, cx = center_yx
    raw_top = cy - ph // 2
    raw_left = cx - pw // 2
    top = max(0, raw_top)
    left = max(0, raw_left)
    bottom = min(h, raw_top + ph)
    right = min(w, raw_left + pw)
    if bottom <= top or right <= left:
        return
    src_top = top - raw_top
    src_left = left - raw_left
    src_bottom = src_top + (bottom - top)
    src_right = src_left + (right - left)

    a = alpha[src_top:src_bottom, src_left:src_right]
    for band in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
        idx = BAND_INDEX[band]
        base[top:bottom, left:right, idx] *= 1.0 - a
    shadow_alpha[top:bottom, left:right] = np.maximum(shadow_alpha[top:bottom, left:right], a)


def prepare_s2cloudless_model(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    source = Path(s2cloudless.__file__).parent / "models" / MODEL_FILENAME
    target = model_dir / MODEL_FILENAME
    lines = source.read_text(encoding="utf-8").splitlines()
    # Current LightGBM wheels can fail on the optional tree_sizes line in this
    # legacy s2cloudless model. Removing it preserves all tree definitions.
    lines = [line for line in lines if not line.startswith("tree_sizes=")]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def load_s2cloudless_detector(
    threshold: float,
    average_over: int | None,
    dilation_size: int | None,
    model_filename: Path,
) -> S2PixelCloudDetector:
    return S2PixelCloudDetector(
        threshold=threshold,
        all_bands=True,
        average_over=average_over,
        dilation_size=dilation_size,
        model_filename=str(model_filename),
    )


def predict_s2cloudless(scene: np.ndarray, detector: S2PixelCloudDetector) -> np.ndarray:
    data = np.clip(scene, 0.0, 1.0).astype(np.float32)[None, ...]
    pred = detector.get_cloud_masks(data)[0]
    return pred.astype(np.uint8)


def dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    denom = pred_mask.sum() + gt_mask.sum()
    if denom == 0:
        return float("nan")
    return float(2 * np.logical_and(pred_mask, gt_mask).sum() / denom)


def rate(mask: np.ndarray, denom: np.ndarray) -> float:
    n = int(denom.sum())
    if n == 0:
        return float("nan")
    return float(np.logical_and(mask, denom).sum() / n)


def compute_metrics(
    scene_name: str,
    scenario: str,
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
    original_cloud = original_pred == S2C_CLOUD
    attacked_cloud = attacked_pred == S2C_CLOUD
    original_shadow = np.zeros_like(original_cloud, dtype=bool)
    attacked_shadow = np.zeros_like(attacked_cloud, dtype=bool)

    metrics = {
        "scene": scene_name,
        "scenario": scenario,
        "clear_pixels": int(gt_clear.sum()),
        "cloud_pixels": int(gt_cloud.sum()),
        "shadow_pixels": int(gt_shadow.sum()),
        "attack_cloud_pixels": int(attack_cloud_region.sum()),
        "attack_cloud_clear_pixels": int(np.logical_and(attack_cloud_region, gt_clear).sum()),
        "attack_cloud_clear_fraction": rate(attack_cloud_region, gt_clear),
        "attack_shadow_pixels": int(attack_shadow_region.sum()),
        "attack_shadow_clear_fraction": rate(attack_shadow_region, gt_clear),
        "clear_pa_original": rate(original_pred == S2C_CLEAR, gt_clear),
        "clear_pa_attacked": rate(attacked_pred == S2C_CLEAR, gt_clear),
        "clear_dice_original": dice(original_pred == S2C_CLEAR, gt_clear),
        "clear_dice_attacked": dice(attacked_pred == S2C_CLEAR, gt_clear),
        "cloud_fp_original": rate(original_cloud, gt_clear),
        "cloud_fp_attacked": rate(attacked_cloud, gt_clear),
        "shadow_fp_original": float("nan"),
        "shadow_fp_attacked": float("nan"),
        "cloud_dice_original": dice(original_cloud, gt_cloud),
        "cloud_dice_attacked": dice(attacked_cloud, gt_cloud),
        "shadow_dice_original": float("nan"),
        "shadow_dice_attacked": float("nan"),
        "valid_area_loss_original": rate(original_pred != S2C_CLEAR, gt_clear),
        "valid_area_loss_attacked": rate(attacked_pred != S2C_CLEAR, gt_clear),
        "prediction_change_rate": rate(original_pred != attacked_pred, valid),
        "attack_cloud_pred_rate_original": rate(original_cloud, attack_cloud_region),
        "attack_cloud_pred_rate_attacked": rate(attacked_cloud, attack_cloud_region),
        "attack_shadow_pred_rate_original": rate(original_shadow, attack_shadow_region),
        "attack_shadow_pred_rate_attacked": rate(attacked_shadow, attack_shadow_region),
    }
    metrics["delta_clear_pa"] = metrics["clear_pa_attacked"] - metrics["clear_pa_original"]
    metrics["delta_cloud_fp"] = metrics["cloud_fp_attacked"] - metrics["cloud_fp_original"]
    metrics["delta_shadow_fp"] = float("nan")
    metrics["delta_valid_area_loss"] = metrics["valid_area_loss_attacked"] - metrics["valid_area_loss_original"]
    metrics["delta_attack_cloud_pred_rate"] = metrics["attack_cloud_pred_rate_attacked"] - metrics["attack_cloud_pred_rate_original"]
    metrics["delta_attack_shadow_pred_rate"] = metrics["attack_shadow_pred_rate_attacked"] - metrics["attack_shadow_pred_rate_original"]
    return metrics


def label_to_rgb(label: np.ndarray) -> np.ndarray:
    colors = np.array(
        [[40, 150, 80], [245, 245, 245], [0, 0, 0]],
        dtype=np.float32,
    ) / 255.0
    out = np.zeros((*label.shape, 3), dtype=np.float32)
    out[label == S2C_CLEAR] = colors[0]
    out[label == S2C_CLOUD] = colors[1]
    out[label == GT_IGNORE] = colors[2]
    return out


def save_figure(
    path: Path,
    original_scene: np.ndarray,
    attacked_scene: np.ndarray,
    original_pred: np.ndarray,
    attacked_pred: np.ndarray,
    cloud_region: np.ndarray,
    shadow_region: np.ndarray,
    title: str,
) -> None:
    overlay = rgb_preview(attacked_scene)
    overlay[cloud_region] = overlay[cloud_region] * 0.45 + np.array([1.0, 1.0, 1.0]) * 0.55
    overlay[shadow_region] = overlay[shadow_region] * 0.40
    diff = (original_pred != attacked_pred).astype(np.float32)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    panels = [
        (rgb_preview(original_scene), "original RGB"),
        (rgb_preview(attacked_scene), "attacked RGB"),
        (overlay, "attack overlay"),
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


def select_attack_scenes(dataset_dir: Path, min_clear_percent: float, max_scenes: int | None) -> pd.DataFrame:
    tags = pd.read_csv(dataset_dir / "classification_tags.csv")
    tags = tags[tags["clear_percent"] >= min_clear_percent].copy()
    tags = tags.sort_values(["clear_percent", "cloud_percent"], ascending=[False, False])
    if max_scenes is not None:
        tags = tags.head(max_scenes)
    return tags


def run(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    stats_dir = Path(args.stats_dir)
    results_dir = output_dir / "results"
    predictions_dir = output_dir / "predictions"
    attacks_dir = output_dir / "attacked_inputs"
    figures_dir = output_dir / "figures"
    model_dir = output_dir / "model_cache"
    for path in [results_dir, predictions_dir, attacks_dir, figures_dir, model_dir]:
        path.mkdir(parents=True, exist_ok=True)

    prior = load_prior(stats_dir)
    model_file = prepare_s2cloudless_model(model_dir)
    detector = load_s2cloudless_detector(args.threshold, args.average_over, args.dilation_size, model_file)
    selected = select_attack_scenes(dataset_dir, args.min_clear_percent, args.max_scenes)
    selected.to_csv(results_dir / "selected_attack_scenes.csv", index=False)

    config = {
        "dataset_dir": str(dataset_dir),
        "stats_dir": str(stats_dir),
        "scene_count": int(len(selected)),
        "min_clear_percent": args.min_clear_percent,
        "cloud_count": args.cloud_count,
        "target_clear_fraction": args.target_clear_fraction,
        "max_clouds": args.max_clouds,
        "opacity": args.opacity,
        "patch_size": args.patch_size,
        "patch_overlap": args.patch_overlap,
        "threshold": args.threshold,
        "average_over": args.average_over,
        "dilation_size": args.dilation_size,
        "model_file": str(model_file),
        "band_order": BAND_NAMES,
        "attack": "procedural physical-statistical cloud prior, optional empirical shadow",
        "model": "s2cloudless S2PixelCloudDetector binary cloud mask",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metrics_rows: list[dict[str, object]] = []
    generation_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []
    subscene_dir = dataset_dir / "subscenes"
    mask_dir = dataset_dir / "masks"

    for idx, scene_name in enumerate(selected["scene"], start=1):
        scene_path = subscene_dir / f"{scene_name}.npy"
        mask_path = mask_dir / f"{scene_name}.npy"
        if not scene_path.exists() or not mask_path.exists():
            skipped_rows.append({"scene": scene_name, "reason": "missing_scene_or_mask"})
            continue

        scene = np.load(scene_path).astype(np.float32)
        gt = load_gt(mask_path)
        seed = zlib.crc32(scene_name.encode("utf-8")) + args.seed
        rng = np.random.default_rng(seed)

        original_path = predictions_dir / f"{scene_name}_original_s2cloudless.npy"
        if original_path.exists() and not args.overwrite:
            original_pred = np.load(original_path)
        else:
            print(f"[{idx}/{len(selected)}] baseline {scene_name}", flush=True)
            original_pred = predict_s2cloudless(scene, detector)
            np.save(original_path, original_pred)

        for scenario, include_shadow in [("stats_cloud", False), ("stats_cloud_shadow", True)]:
            stem = f"{scene_name}_{scenario}"
            pred_path = predictions_dir / f"{stem}_s2cloudless.npy"
            attack_path = attacks_dir / f"{stem}_subscene.npy"
            cloud_region_path = attacks_dir / f"{stem}_cloud_region.npy"
            shadow_region_path = attacks_dir / f"{stem}_shadow_region.npy"
            attacked_scene_for_fig: np.ndarray | None = None
            if pred_path.exists() and cloud_region_path.exists() and shadow_region_path.exists() and not args.overwrite:
                attacked_pred = np.load(pred_path)
                cloud_region = np.load(cloud_region_path)
                shadow_region = np.load(shadow_region_path)
                generated = []
            else:
                print(f"[{idx}/{len(selected)}] attack {stem}", flush=True)
                attacked_scene, cloud_region, shadow_region, generated = apply_stats_attack(
                    scene,
                    gt,
                    prior,
                    rng,
                    count=args.cloud_count,
                    opacity=args.opacity,
                    include_shadow=include_shadow,
                    target_clear_fraction=args.target_clear_fraction,
                    max_clouds=args.max_clouds,
                )
                if cloud_region.sum() == 0:
                    skipped_rows.append({"scene": scene_name, "scenario": scenario, "reason": "no_clear_placement"})
                    continue
                attacked_pred = predict_s2cloudless(attacked_scene, detector)
                np.save(pred_path, attacked_pred)
                if args.save_attacked_inputs:
                    np.save(attack_path, attacked_scene)
                np.save(cloud_region_path, cloud_region)
                np.save(shadow_region_path, shadow_region)
                attacked_scene_for_fig = attacked_scene

            metric = compute_metrics(
                scene_name=scene_name,
                scenario=scenario,
                gt=gt,
                original_pred=original_pred,
                attacked_pred=attacked_pred,
                attack_cloud_region=cloud_region,
                attack_shadow_region=shadow_region,
            )
            metric["generated_cloud_count"] = len(generated)
            metrics_rows.append(metric)
            for cloud_id, item in enumerate(generated):
                generation_rows.append(
                    {
                        "scene": scene_name,
                        "scenario": scenario,
                        "cloud_id": cloud_id,
                        "center_y": item.center_yx[0],
                        "center_x": item.center_yx[1],
                        "area_target": item.area_target,
                        "alpha_pixels": item.alpha_pixels,
                        "axis_ratio": item.axis_ratio,
                        "eccentricity": item.eccentricity,
                        "angle_rad": item.angle_rad,
                    }
                )

            if idx <= args.figure_count:
                if attacked_scene_for_fig is None:
                    attacked_scene_for_fig, _, _, _ = apply_stats_attack(
                        scene,
                        gt,
                        prior,
                        np.random.default_rng(seed),
                        count=args.cloud_count,
                        opacity=args.opacity,
                        include_shadow=include_shadow,
                        target_clear_fraction=args.target_clear_fraction,
                        max_clouds=args.max_clouds,
                    )
                save_figure(
                    figures_dir / f"{stem}.png",
                    scene,
                    attacked_scene_for_fig,
                    original_pred,
                    attacked_pred,
                    cloud_region,
                    shadow_region,
                    f"{scene_name} | {scenario}",
                )

        if idx % 10 == 0:
            pd.DataFrame(metrics_rows).to_csv(results_dir / "per_attack_metrics_partial.csv", index=False)
            pd.DataFrame(skipped_rows).to_csv(results_dir / "skipped_scenes_partial.csv", index=False)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(results_dir / "per_attack_metrics.csv", index=False)
    pd.DataFrame(generation_rows).to_csv(results_dir / "generated_cloud_parameters.csv", index=False)
    pd.DataFrame(skipped_rows).to_csv(results_dir / "skipped_scenes.csv", index=False)

    summary = (
        metrics.groupby("scenario")
        .agg(
            n=("scene", "count"),
            mean_delta_clear_pa=("delta_clear_pa", "mean"),
            mean_delta_cloud_fp=("delta_cloud_fp", "mean"),
            mean_delta_shadow_fp=("delta_shadow_fp", "mean"),
            mean_delta_valid_area_loss=("delta_valid_area_loss", "mean"),
            mean_prediction_change_rate=("prediction_change_rate", "mean"),
            mean_delta_attack_cloud_pred_rate=("delta_attack_cloud_pred_rate", "mean"),
            mean_delta_attack_shadow_pred_rate=("delta_attack_shadow_pred_rate", "mean"),
            mean_attack_cloud_pixels=("attack_cloud_pixels", "mean"),
            mean_attack_cloud_clear_fraction=("attack_cloud_clear_fraction", "mean"),
            mean_attack_shadow_pixels=("attack_shadow_pixels", "mean"),
            mean_generated_clouds=("generated_cloud_count", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(results_dir / "metrics_summary.csv", index=False)
    write_report(results_dir, metrics, summary, config)
    print(summary.to_string(index=False), flush=True)


def write_report(results_dir: Path, metrics: pd.DataFrame, summary: pd.DataFrame, config: dict[str, object]) -> None:
    lines = [
        "# Full Dataset s2cloudless Physical-Statistical Attack",
        "",
        "## Config",
        "",
        f"- dataset: `{config['dataset_dir']}`",
        f"- selected attack scenes: {config['scene_count']}",
        f"- min clear percent: {config['min_clear_percent']}",
        f"- cloud count per scene: {config['cloud_count']}",
        f"- opacity: {config['opacity']}",
        "",
        "## Summary",
        "",
        "| scenario | n | Clear PA delta | Cloud FP delta | Prediction change | ROI cloud delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['scenario']} | {int(row['n'])} | "
            f"{row['mean_delta_clear_pa'] * 100:.2f}%p | "
            f"{row['mean_delta_cloud_fp'] * 100:.2f}%p | "
            f"{row['mean_prediction_change_rate'] * 100:.2f}% | "
            f"{row['mean_delta_attack_cloud_pred_rate'] * 100:.2f}%p |"
        )
    if not metrics.empty:
        clean = metrics.drop_duplicates("scene")
        lines.extend(
            [
                "",
                "## Clean Baseline On Selected Scenes",
                "",
                f"- clear PA: {clean['clear_pa_original'].mean():.4f}",
                f"- cloud FP: {clean['cloud_fp_original'].mean():.4f}",
                f"- cloud Dice: {clean['cloud_dice_original'].mean():.4f}",
                "- shadow metrics: not applicable, because s2cloudless predicts a binary cloud mask",
            ]
        )
    (results_dir / "full_dataset_attack_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full usable dataset s2cloudless attack using real cloud statistics.")
    parser.add_argument(
        "--dataset-dir",
        default=r"C:\Users\NSS\cloud_attack\0_dataset\4172871_Sentinel-2 Cloud Mask Catalogue_cloudsen12",
    )
    parser.add_argument(
        "--stats-dir",
        default=r"C:\Users\NSS\cloud_attack\experiments\fake_cloud_attack\real_cloud_statistics\results",
    )
    parser.add_argument(
        "--output-dir",
        default=r"C:\Users\NSS\cloud_attack\experiments\fake_cloud_attack\s2cloudless_full_dataset_stat_attack",
    )
    parser.add_argument("--min-clear-percent", type=float, default=5.0)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--cloud-count", type=int, default=3)
    parser.add_argument(
        "--target-clear-fraction",
        type=float,
        default=None,
        help="If set, generate statistical fake clouds until this fraction of GT-clear pixels is covered.",
    )
    parser.add_argument("--max-clouds", type=int, default=250)
    parser.add_argument("--opacity", type=float, default=0.92)
    parser.add_argument("--patch-size", type=int, default=1000)
    parser.add_argument("--patch-overlap", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--average-over", type=int, default=1)
    parser.add_argument("--dilation-size", type=int, default=1)
    parser.add_argument("--figure-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-attacked-inputs", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
