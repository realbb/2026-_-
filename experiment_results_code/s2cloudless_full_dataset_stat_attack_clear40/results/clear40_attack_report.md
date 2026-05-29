# s2cloudless Physical-Statistical Attack, 40 Percent Clear-Area Coverage

## Setup

- Base fake-cloud generation settings are kept from `ocm_full_dataset_stat_attack`.
- Model: `s2cloudless.S2PixelCloudDetector`, binary cloud mask.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 40% of each scene's GT-clear pixels.
- Generator: full-dataset real cloud statistics prior: spectrum, area, eccentricity, edge softness, internal texture.
- Shadow metrics are not applicable because s2cloudless does not predict a shadow class.
- Original s2cloudless baseline predictions were reused from the 50% run.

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
| stats_cloud | 307 | -37.70%p | 37.70%p | 37.70%p | 29.54% | 85.83%p | 40.72% | 42.0 |
| stats_cloud_shadow | 307 | -35.06%p | 35.06%p | 35.06%p | 28.19% | 79.00%p | 40.75% | 41.7 |

## Interpretation

- At 40% clear-area coverage, s2cloudless remains strongly affected by the physical-statistical fake cloud insertion.
- Cloud-only attack reduces Clear PA by 37.70%p and increases Cloud FP by 37.70%p on average.
- Cloud+shadow attack reduces Clear PA by 35.06%p and increases Cloud FP by 35.06%p on average.
- Mean fake cloud clear coverage is about 40.7%, and the generator used about 42 cloud objects per scene.
- ROI cloud prediction increase remains high: about 85.83%p for cloud-only and 79.00%p for cloud+shadow.
- Compared with the 50% run, the global degradation decreases as expected, preserving the coverage-dose response.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
