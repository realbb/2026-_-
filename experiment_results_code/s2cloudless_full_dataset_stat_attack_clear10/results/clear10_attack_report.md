# s2cloudless Physical-Statistical Attack, 10 Percent Clear-Area Coverage

## Setup

- Base fake-cloud generation settings are kept from `ocm_full_dataset_stat_attack`.
- Model: `s2cloudless.S2PixelCloudDetector`, binary cloud mask.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 10% of each scene's GT-clear pixels.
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
| stats_cloud | 307 | -10.26%p | 10.26%p | 10.26%p | 7.74% | 86.57%p | 11.07% | 10.3 |
| stats_cloud_shadow | 307 | -9.64%p | 9.64%p | 9.64%p | 7.45% | 80.86%p | 11.03% | 10.3 |

## Interpretation

- At 10% clear-area coverage, s2cloudless still shows measurable degradation under the physical-statistical fake cloud insertion.
- Cloud-only attack reduces Clear PA by 10.26%p and increases Cloud FP by 10.26%p on average.
- Cloud+shadow attack reduces Clear PA by 9.64%p and increases Cloud FP by 9.64%p on average.
- Mean fake cloud clear coverage is about 11.0%, and the generator used about 10 cloud objects per scene.
- ROI cloud prediction increase remains high: about 86.57%p for cloud-only and 80.86%p for cloud+shadow.
- This completes the s2cloudless coverage-dose sweep from 10% to 50%.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
