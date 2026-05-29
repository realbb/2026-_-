# s2cloudless Physical-Statistical Attack, 20 Percent Clear-Area Coverage

## Setup

- Base fake-cloud generation settings are kept from `ocm_full_dataset_stat_attack`.
- Model: `s2cloudless.S2PixelCloudDetector`, binary cloud mask.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 20% of each scene's GT-clear pixels.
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
| stats_cloud | 307 | -19.36%p | 19.36%p | 19.36%p | 14.93% | 86.28%p | 20.93% | 20.4 |
| stats_cloud_shadow | 307 | -18.11%p | 18.11%p | 18.11%p | 14.36% | 80.01%p | 20.93% | 20.1 |

## Interpretation

- At 20% clear-area coverage, s2cloudless still shows clear degradation under the physical-statistical fake cloud insertion.
- Cloud-only attack reduces Clear PA by 19.36%p and increases Cloud FP by 19.36%p on average.
- Cloud+shadow attack reduces Clear PA by 18.11%p and increases Cloud FP by 18.11%p on average.
- Mean fake cloud clear coverage is about 20.9%, and the generator used about 20 cloud objects per scene.
- ROI cloud prediction increase remains high: about 86.28%p for cloud-only and 80.01%p for cloud+shadow.
- Compared with 30%, global degradation decreases while inserted fake cloud regions are still usually classified as cloud.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
