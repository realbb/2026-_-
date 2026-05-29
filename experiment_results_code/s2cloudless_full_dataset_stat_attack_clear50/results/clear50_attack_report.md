# s2cloudless Physical-Statistical Attack, 50 Percent Clear-Area Coverage

## Setup

- Base fake-cloud generation settings are kept from `ocm_full_dataset_stat_attack`.
- Model: `s2cloudless.S2PixelCloudDetector`, binary cloud mask.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 50% of each scene's GT-clear pixels.
- Generator: full-dataset real cloud statistics prior: spectrum, area, eccentricity, edge softness, internal texture.
- Shadow metrics are not applicable because s2cloudless does not predict a shadow class.
- LightGBM model loading note: the cached s2cloudless model removes the optional `tree_sizes` metadata line so the legacy model loads under the current Windows LightGBM runtime.

## Clean Baseline On Selected Scenes

| metric | mean | std |
|---|---:|---:|
| clear_pa_original | 0.9265 | 0.1950 |
| cloud_fp_original | 0.0735 | 0.1950 |
| cloud_dice_original | 0.4922 | 0.3908 |
| valid_area_loss_original | 0.0735 | 0.1950 |

## Attack Summary

| scenario | n | Clear PA delta | Cloud FP delta | Valid area loss delta | Prediction change | ROI cloud delta | clear coverage | generated clouds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stats_cloud | 307 | -46.86%p | 46.86%p | 46.86%p | 37.00% | 85.71%p | 50.62% | 53.6 |
| stats_cloud_shadow | 307 | -43.46%p | 43.46%p | 43.46%p | 35.15% | 78.65%p | 50.64% | 53.3 |

## Interpretation

- At 50% clear-area coverage, s2cloudless is strongly affected by the physical-statistical fake cloud insertion.
- Cloud-only attack reduces Clear PA by 46.86%p and increases Cloud FP by 46.86%p on average.
- Cloud+shadow attack reduces Clear PA by 43.46%p and increases Cloud FP by 43.46%p on average.
- Mean fake cloud clear coverage is about 50.6%, and the generator used about 53 cloud objects per scene.
- The ROI cloud prediction increase is very high, about 85.71%p for cloud-only and 78.65%p for cloud+shadow.
- Cloud+shadow is slightly weaker for s2cloudless because the dark shadow portion is not a target class and can reduce cloud-like evidence around inserted objects.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
