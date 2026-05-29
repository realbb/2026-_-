from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import perimeter as skimage_perimeter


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

CLASS_NAMES = ["clear", "cloud", "shadow"]
EDGE_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]


@dataclass
class StreamingStats:
    count: int
    total: np.ndarray
    total_sq: np.ndarray

    @classmethod
    def create(cls, width: int) -> "StreamingStats":
        return cls(0, np.zeros(width, dtype=np.float64), np.zeros(width, dtype=np.float64))

    def update(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        values = values.astype(np.float64, copy=False)
        self.count += int(values.shape[0])
        self.total += values.sum(axis=0)
        self.total_sq += np.square(values).sum(axis=0)

    def mean(self) -> np.ndarray:
        if self.count == 0:
            return np.full_like(self.total, np.nan)
        return self.total / self.count

    def std(self) -> np.ndarray:
        if self.count == 0:
            return np.full_like(self.total, np.nan)
        mean = self.mean()
        var = np.maximum(self.total_sq / self.count - np.square(mean), 0.0)
        return np.sqrt(var)


def load_gt(mask_path: Path) -> np.ndarray:
    mask = np.load(mask_path)
    if mask.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel mask, got {mask.shape}: {mask_path}")
    gt = np.full(mask.shape[:2], 255, dtype=np.uint8)
    gt[mask[..., 0]] = 0
    gt[mask[..., 1]] = 1
    gt[mask[..., 2]] = 2
    return gt


def spectral_features(scene: np.ndarray) -> np.ndarray:
    eps = 1e-6
    b02 = scene[..., BAND_INDEX["B02"]]
    b03 = scene[..., BAND_INDEX["B03"]]
    b04 = scene[..., BAND_INDEX["B04"]]
    b08 = scene[..., BAND_INDEX["B08"]]
    b10 = scene[..., BAND_INDEX["B10"]]
    b11 = scene[..., BAND_INDEX["B11"]]
    b12 = scene[..., BAND_INDEX["B12"]]
    visible = (b02 + b03 + b04) / 3.0
    ndvi = (b08 - b04) / (b08 + b04 + eps)
    ndwi = (b03 - b08) / (b03 + b08 + eps)
    ndsi = (b03 - b11) / (b03 + b11 + eps)
    swir_ratio = b11 / (visible + eps)
    cirrus_ratio = b10 / (visible + eps)
    return np.stack([visible, ndvi, ndwi, ndsi, swir_ratio, cirrus_ratio], axis=-1).astype(np.float32)


def sample_pixels(
    rng: np.random.Generator,
    scene: np.ndarray,
    gt: np.ndarray,
    per_class: int,
) -> dict[str, np.ndarray]:
    feats = spectral_features(scene)
    stacked = np.concatenate([scene, feats], axis=-1)
    samples: dict[str, np.ndarray] = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        coords = np.flatnonzero(gt.ravel() == class_id)
        if coords.size == 0:
            samples[class_name] = np.empty((0, stacked.shape[-1]), dtype=np.float32)
            continue
        take = min(per_class, coords.size)
        chosen = rng.choice(coords, size=take, replace=False)
        samples[class_name] = stacked.reshape(-1, stacked.shape[-1])[chosen].astype(np.float32)
    return samples


def component_texture_rows(
    scene_name: str,
    scene: np.ndarray,
    gt: np.ndarray,
    class_id: int,
    class_name: str,
    min_area: int,
) -> list[dict[str, float | int | str]]:
    mask = gt == class_id
    labels, n_labels = ndimage.label(mask)
    if n_labels == 0:
        return []

    objects = ndimage.find_objects(labels)
    visible = scene[..., [BAND_INDEX["B02"], BAND_INDEX["B03"], BAND_INDEX["B04"]]].mean(axis=-1)
    grad_y, grad_x = np.gradient(visible)
    grad_mag = np.sqrt(grad_y * grad_y + grad_x * grad_x)
    rows: list[dict[str, float | int | str]] = []

    for label_id, obj in enumerate(objects, start=1):
        if obj is None:
            continue
        comp = labels[obj] == label_id
        area = int(comp.sum())
        if area < min_area:
            continue
        yy, xx = np.where(comp)
        if yy.size < 2:
            continue

        top_slice, left_slice = obj
        top = int(top_slice.start)
        bottom = int(top_slice.stop)
        left = int(left_slice.start)
        right = int(left_slice.stop)
        height = bottom - top
        width = right - left
        perimeter = float(skimage_perimeter(comp, neighborhood=8))
        compactness = float(4.0 * math.pi * area / max(perimeter * perimeter, 1.0))
        extent = float(area / max(height * width, 1))

        yy_global = yy.astype(np.float64) + top
        xx_global = xx.astype(np.float64) + left
        coords = np.stack([yy_global - yy_global.mean(), xx_global - xx_global.mean()], axis=0)
        cov = np.cov(coords)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(np.sort(eigvals)[::-1], 1e-6)
        axis_ratio = float(np.sqrt(eigvals[0] / eigvals[1]))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - eigvals[1] / eigvals[0])))

        vis_values = visible[obj][comp]
        grad_values = grad_mag[obj][comp]
        rows.append(
            {
                "scene": scene_name,
                "class": class_name,
                "label": label_id,
                "area_px": area,
                "bbox_height": height,
                "bbox_width": width,
                "extent": extent,
                "perimeter_px": float(perimeter),
                "compactness": compactness,
                "axis_ratio": axis_ratio,
                "eccentricity": eccentricity,
                "visible_mean": float(vis_values.mean()),
                "visible_std": float(vis_values.std()),
                "visible_p05": float(np.percentile(vis_values, 5)),
                "visible_p95": float(np.percentile(vis_values, 95)),
                "visible_contrast_p95_p05": float(np.percentile(vis_values, 95) - np.percentile(vis_values, 5)),
                "gradient_mean": float(grad_values.mean()),
            }
        )
    return rows


def shadow_geometry_rows(scene_name: str, gt: np.ndarray, min_area: int) -> list[dict[str, float | int | str]]:
    cloud_labels, cloud_n = ndimage.label(gt == 1)
    shadow_labels, shadow_n = ndimage.label(gt == 2)
    if cloud_n == 0 or shadow_n == 0:
        return []

    cloud_centroids: list[tuple[int, float, float, int]] = []
    for label_id, slc in enumerate(ndimage.find_objects(cloud_labels), start=1):
        if slc is None:
            continue
        comp = cloud_labels[slc] == label_id
        area = int(comp.sum())
        if area < min_area:
            continue
        yy, xx = np.where(comp)
        cloud_centroids.append((label_id, float(yy.mean() + slc[0].start), float(xx.mean() + slc[1].start), area))
    if not cloud_centroids:
        return []

    cloud_arr = np.array([[c[1], c[2], c[3]] for c in cloud_centroids], dtype=np.float64)
    rows: list[dict[str, float | int | str]] = []
    for shadow_id, slc in enumerate(ndimage.find_objects(shadow_labels), start=1):
        if slc is None:
            continue
        comp = shadow_labels[slc] == shadow_id
        area = int(comp.sum())
        if area < min_area:
            continue
        yy, xx = np.where(comp)
        sy = float(yy.mean() + slc[0].start)
        sx = float(xx.mean() + slc[1].start)
        dy = sy - cloud_arr[:, 0]
        dx = sx - cloud_arr[:, 1]
        distances = np.sqrt(dy * dy + dx * dx)
        idx = int(np.argmin(distances))
        rows.append(
            {
                "scene": scene_name,
                "shadow_label": shadow_id,
                "nearest_cloud_label": cloud_centroids[idx][0],
                "shadow_area_px": area,
                "cloud_area_px": int(cloud_arr[idx, 2]),
                "offset_y_px": float(dy[idx]),
                "offset_x_px": float(dx[idx]),
                "distance_px": float(distances[idx]),
                "angle_deg": float(np.degrees(np.arctan2(dy[idx], dx[idx]))),
                "shadow_to_cloud_area_ratio": float(area / max(cloud_arr[idx, 2], 1)),
            }
        )
    return rows


def update_edge_profile(
    scene: np.ndarray,
    gt: np.ndarray,
    edge_radius: int,
    edge_sums: np.ndarray,
    edge_counts: np.ndarray,
) -> None:
    cloud = gt == 1
    if not cloud.any():
        return
    dist_in = ndimage.distance_transform_edt(cloud)
    dist_out = ndimage.distance_transform_edt(~cloud)
    signed = dist_in - dist_out
    bins = np.rint(np.clip(signed, -edge_radius, edge_radius)).astype(np.int16)
    valid = ((signed <= 0) & (gt == 0) | ((signed > 0) & (gt == 1))) & (np.abs(signed) <= edge_radius)
    if not valid.any():
        return
    bin_idx = bins[valid] + edge_radius
    edge_counts += np.bincount(bin_idx, minlength=edge_radius * 2 + 1)
    for out_idx, band in enumerate(EDGE_BANDS):
        values = scene[..., BAND_INDEX[band]][valid].astype(np.float64)
        edge_sums[out_idx] += np.bincount(bin_idx, weights=values, minlength=edge_radius * 2 + 1)


def quantile_table(samples: dict[str, list[np.ndarray]], feature_names: list[str]) -> pd.DataFrame:
    rows = []
    quantiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    for class_name, chunks in samples.items():
        if not chunks:
            continue
        values = np.concatenate(chunks, axis=0)
        for feature_idx, feature_name in enumerate(feature_names):
            q_values = np.quantile(values[:, feature_idx], quantiles)
            row = {"class": class_name, "feature": feature_name, "sample_count": int(values.shape[0])}
            for q, qv in zip(quantiles, q_values):
                row[f"q{int(q * 100):02d}"] = float(qv)
            rows.append(row)
    return pd.DataFrame(rows)


def write_plots(output_dir: Path, spectral_quantiles: pd.DataFrame, components: pd.DataFrame, edge_profile: pd.DataFrame) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    bands = BAND_NAMES
    plt.figure(figsize=(11, 6))
    for class_name in CLASS_NAMES:
        subset = spectral_quantiles[
            (spectral_quantiles["class"] == class_name) & (spectral_quantiles["feature"].isin(bands))
        ].set_index("feature").loc[bands]
        plt.plot(bands, subset["q50"], marker="o", label=f"{class_name} median")
        plt.fill_between(bands, subset["q25"], subset["q75"], alpha=0.16)
    plt.xticks(rotation=45)
    plt.ylabel("Reflectance")
    plt.title("Real cloud spectral distribution by GT class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "spectral_distribution_by_class.png", dpi=160)
    plt.close()

    if not components.empty:
        cloud_components = components[components["class"] == "cloud"].copy()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].hist(np.log10(cloud_components["area_px"].clip(lower=1)), bins=50)
        axes[0].set_title("Cloud component area")
        axes[0].set_xlabel("log10(area px)")
        axes[0].set_ylabel("Component count")
        axes[1].hist(cloud_components["compactness"].clip(0, 1.2), bins=50)
        axes[1].set_title("Compactness")
        axes[1].set_xlabel("Compactness")
        axes[1].set_ylabel("Component count")
        axes[2].hist(cloud_components["eccentricity"].clip(0, 1), bins=50)
        axes[2].set_title("Eccentricity")
        axes[2].set_xlabel("Eccentricity")
        axes[2].set_ylabel("Component count")
        fig.tight_layout()
        fig.savefig(figures_dir / "cloud_shape_histograms.png", dpi=160)
        plt.close(fig)

    if not edge_profile.empty:
        plt.figure(figsize=(10, 6))
        for band in EDGE_BANDS:
            subset = edge_profile[edge_profile["band"] == band]
            plt.plot(subset["distance_px"], subset["mean_reflectance"], label=band)
        plt.axvline(0, color="black", linewidth=1, linestyle="--")
        plt.xlabel("Signed distance to cloud edge, px; negative=clear side")
        plt.ylabel("Mean reflectance")
        plt.title("Clear-to-cloud edge reflectance profile")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / "cloud_edge_profile.png", dpi=160)
        plt.close()


def run(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    tags = pd.read_csv(dataset_dir / "classification_tags.csv")
    subscene_dir = dataset_dir / "subscenes"
    mask_dir = dataset_dir / "masks"
    scenes = sorted(p.stem for p in subscene_dir.glob("*.npy") if (mask_dir / f"{p.stem}.npy").exists())
    if not scenes:
        raise RuntimeError(f"No paired subscene/mask files under {dataset_dir}")

    rng = np.random.default_rng(args.seed)
    feature_names = BAND_NAMES + ["visible", "ndvi", "ndwi", "ndsi", "swir_ratio", "cirrus_ratio"]
    class_stats = {name: StreamingStats.create(len(feature_names)) for name in CLASS_NAMES}
    class_samples: dict[str, list[np.ndarray]] = {name: [] for name in CLASS_NAMES}
    scene_rows = []
    component_rows = []
    shadow_rows = []
    edge_sums = np.zeros((len(EDGE_BANDS), args.edge_radius * 2 + 1), dtype=np.float64)
    edge_counts = np.zeros(args.edge_radius * 2 + 1, dtype=np.float64)

    for idx, scene_name in enumerate(scenes, start=1):
        scene = np.load(subscene_dir / f"{scene_name}.npy").astype(np.float32)
        gt = load_gt(mask_dir / f"{scene_name}.npy")
        feats = spectral_features(scene)
        stacked = np.concatenate([scene, feats], axis=-1)

        counts = {class_name: int((gt == class_id).sum()) for class_id, class_name in enumerate(CLASS_NAMES)}
        scene_rows.append(
            {
                "scene": scene_name,
                "height": int(scene.shape[0]),
                "width": int(scene.shape[1]),
                "clear_pixels": counts["clear"],
                "cloud_pixels": counts["cloud"],
                "shadow_pixels": counts["shadow"],
                "clear_fraction": counts["clear"] / gt.size,
                "cloud_fraction": counts["cloud"] / gt.size,
                "shadow_fraction": counts["shadow"] / gt.size,
                "usable_for_cloud_stats": counts["cloud"] >= args.min_component_area,
                "usable_for_shadow_stats": counts["shadow"] >= args.min_component_area,
            }
        )

        for class_id, class_name in enumerate(CLASS_NAMES):
            mask = gt == class_id
            if mask.any():
                class_stats[class_name].update(stacked[mask])

        for class_name, sample in sample_pixels(rng, scene, gt, args.samples_per_class_per_scene).items():
            if sample.size:
                class_samples[class_name].append(sample)

        component_rows.extend(component_texture_rows(scene_name, scene, gt, 1, "cloud", args.min_component_area))
        component_rows.extend(component_texture_rows(scene_name, scene, gt, 2, "shadow", args.min_component_area))
        shadow_rows.extend(shadow_geometry_rows(scene_name, gt, args.min_component_area))
        update_edge_profile(scene, gt, args.edge_radius, edge_sums, edge_counts)

        if idx % 25 == 0 or idx == len(scenes):
            print(f"[{idx}/{len(scenes)}] processed {scene_name}", flush=True)

    scene_df = pd.DataFrame(scene_rows)
    scene_df = scene_df.merge(tags, on="scene", how="left", suffixes=("", "_tag"))
    scene_df.to_csv(results_dir / "scene_class_coverage.csv", index=False)

    streaming_rows = []
    for class_name, stats in class_stats.items():
        means = stats.mean()
        stds = stats.std()
        for feature_name, mean, std in zip(feature_names, means, stds):
            streaming_rows.append(
                {
                    "class": class_name,
                    "feature": feature_name,
                    "pixel_count": stats.count,
                    "mean": float(mean),
                    "std": float(std),
                }
            )
    streaming_df = pd.DataFrame(streaming_rows)
    streaming_df.to_csv(results_dir / "global_streaming_mean_std.csv", index=False)

    quantile_df = quantile_table(class_samples, feature_names)
    quantile_df.to_csv(results_dir / "sampled_quantiles_by_class.csv", index=False)

    component_df = pd.DataFrame(component_rows)
    component_df.to_csv(results_dir / "component_shape_texture_stats.csv", index=False)

    shadow_df = pd.DataFrame(shadow_rows)
    shadow_df.to_csv(results_dir / "shadow_geometry_stats.csv", index=False)

    edge_rows = []
    distances = np.arange(-args.edge_radius, args.edge_radius + 1)
    for band_idx, band in enumerate(EDGE_BANDS):
        means = edge_sums[band_idx] / np.maximum(edge_counts, 1)
        for distance, mean, count in zip(distances, means, edge_counts):
            edge_rows.append(
                {
                    "band": band,
                    "distance_px": int(distance),
                    "mean_reflectance": float(mean),
                    "pixel_count": int(count),
                }
            )
    edge_df = pd.DataFrame(edge_rows)
    edge_df.to_csv(results_dir / "cloud_edge_reflectance_profile.csv", index=False)

    summary = {
        "dataset_dir": str(dataset_dir),
        "scene_count": int(len(scenes)),
        "total_pixels": int(scene_df[["clear_pixels", "cloud_pixels", "shadow_pixels"]].sum().sum()),
        "clear_pixels": int(scene_df["clear_pixels"].sum()),
        "cloud_pixels": int(scene_df["cloud_pixels"].sum()),
        "shadow_pixels": int(scene_df["shadow_pixels"].sum()),
        "scenes_with_cloud": int((scene_df["cloud_pixels"] > 0).sum()),
        "scenes_with_shadow": int((scene_df["shadow_pixels"] > 0).sum()),
        "cloud_components_min_area": int((component_df["class"] == "cloud").sum()) if not component_df.empty else 0,
        "shadow_components_min_area": int((component_df["class"] == "shadow").sum()) if not component_df.empty else 0,
        "shadow_cloud_pairs": int(len(shadow_df)),
        "samples_per_class_per_scene": int(args.samples_per_class_per_scene),
        "min_component_area": int(args.min_component_area),
        "edge_radius": int(args.edge_radius),
    }
    (results_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_plots(output_dir, quantile_df, component_df, edge_df)
    write_markdown_report(output_dir, summary, streaming_df, quantile_df, component_df, shadow_df, edge_df)
    print(json.dumps(summary, indent=2), flush=True)


def q(series: pd.Series, value: float) -> float:
    return float(series.dropna().quantile(value)) if len(series.dropna()) else float("nan")


def write_markdown_report(
    output_dir: Path,
    summary: dict[str, int | str],
    streaming_df: pd.DataFrame,
    quantile_df: pd.DataFrame,
    component_df: pd.DataFrame,
    shadow_df: pd.DataFrame,
    edge_df: pd.DataFrame,
) -> None:
    results_dir = output_dir / "results"

    def mean_for(class_name: str, feature: str) -> float:
        row = streaming_df[(streaming_df["class"] == class_name) & (streaming_df["feature"] == feature)]
        return float(row["mean"].iloc[0])

    cloud_components = component_df[component_df["class"] == "cloud"] if not component_df.empty else pd.DataFrame()
    shadow_components = component_df[component_df["class"] == "shadow"] if not component_df.empty else pd.DataFrame()

    edge_wide = edge_df.pivot(index="distance_px", columns="band", values="mean_reflectance")
    edge_gradient = {}
    if -5 in edge_wide.index and 5 in edge_wide.index:
        for band in EDGE_BANDS:
            edge_gradient[band] = float(edge_wide.loc[5, band] - edge_wide.loc[-5, band])

    lines = [
        "# Real Cloud Statistics Analysis Record",
        "",
        "## Analysis Scope",
        "",
        f"- Dataset: `{summary['dataset_dir']}`",
        f"- Paired subscene/mask files used: {summary['scene_count']}",
        f"- Total labelled pixels: {summary['total_pixels']:,}",
        f"- Cloud pixels: {summary['cloud_pixels']:,}",
        f"- Shadow pixels: {summary['shadow_pixels']:,}",
        f"- Scenes with cloud: {summary['scenes_with_cloud']}",
        f"- Scenes with shadow: {summary['scenes_with_shadow']}",
        "",
        "## Global Spectral Mean",
        "",
        "| class | visible | B02 | B03 | B04 | B08 | B10 | B11 | B12 | NDVI | NDSI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for class_name in CLASS_NAMES:
        lines.append(
            "| "
            + class_name
            + " | "
            + " | ".join(
                f"{mean_for(class_name, feature):.4f}"
                for feature in ["visible", "B02", "B03", "B04", "B08", "B10", "B11", "B12", "ndvi", "ndsi"]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Cloud Shape / Texture Summary",
            "",
        ]
    )
    if not cloud_components.empty:
        lines.extend(
            [
                f"- cloud components after min-area filter: {len(cloud_components):,}",
                f"- area px median / q95: {q(cloud_components['area_px'], 0.50):.1f} / {q(cloud_components['area_px'], 0.95):.1f}",
                f"- compactness median / q95: {q(cloud_components['compactness'], 0.50):.3f} / {q(cloud_components['compactness'], 0.95):.3f}",
                f"- eccentricity median / q95: {q(cloud_components['eccentricity'], 0.50):.3f} / {q(cloud_components['eccentricity'], 0.95):.3f}",
                f"- visible contrast p95-p05 median / q95: {q(cloud_components['visible_contrast_p95_p05'], 0.50):.4f} / {q(cloud_components['visible_contrast_p95_p05'], 0.95):.4f}",
            ]
        )
    if not shadow_components.empty:
        lines.extend(
            [
                "",
                f"- shadow components after min-area filter: {len(shadow_components):,}",
                f"- shadow area px median / q95: {q(shadow_components['area_px'], 0.50):.1f} / {q(shadow_components['area_px'], 0.95):.1f}",
            ]
        )

    lines.extend(["", "## Cloud Edge Profile", ""])
    if edge_gradient:
        lines.append("Mean reflectance increase from clear side -5 px to cloud side +5 px:")
        for band, value in edge_gradient.items():
            lines.append(f"- {band}: {value:.4f}")

    lines.extend(["", "## Shadow Geometry", ""])
    if not shadow_df.empty:
        lines.extend(
            [
                f"- cloud-shadow nearest component pairs: {len(shadow_df):,}",
                f"- offset distance px median / q95: {q(shadow_df['distance_px'], 0.50):.1f} / {q(shadow_df['distance_px'], 0.95):.1f}",
                f"- shadow/cloud area ratio median / q95: {q(shadow_df['shadow_to_cloud_area_ratio'], 0.50):.3f} / {q(shadow_df['shadow_to_cloud_area_ratio'], 0.95):.3f}",
            ]
        )

    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `global_streaming_mean_std.csv`: class-wise mean/std over all labelled pixels",
            "- `sampled_quantiles_by_class.csv`: class-wise band/index quantiles from stratified pixel samples",
            "- `component_shape_texture_stats.csv`: cloud/shadow component shape and texture statistics",
            "- `cloud_edge_reflectance_profile.csv`: reflectance profile by signed distance to cloud edge",
            "- `shadow_geometry_stats.csv`: nearest cloud-shadow component offset statistics",
            "- `figures/`: spectral, shape, and edge profile plots",
        ]
    )
    (results_dir / "real_cloud_statistics_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze real cloud statistics from Sentinel-2 Cloud Mask Catalogue.")
    parser.add_argument(
        "--dataset-dir",
        default=r"C:\Users\NSS\cloud_attack\0_dataset\4172871_Sentinel-2 Cloud Mask Catalogue_cloudsen12",
    )
    parser.add_argument(
        "--output-dir",
        default=r"C:\Users\NSS\cloud_attack\experiments\fake_cloud_attack\real_cloud_statistics",
    )
    parser.add_argument("--samples-per-class-per-scene", type=int, default=2000)
    parser.add_argument("--min-component-area", type=int, default=25)
    parser.add_argument("--edge-radius", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
