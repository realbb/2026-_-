# OCM Physical-Statistical Attack, 30 Percent Clear-Area Coverage

## Setup

- Base experiment settings are kept from `ocm_full_dataset_stat_attack`.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 30% of each scene's GT-clear pixels.
- Generator: full-dataset real cloud statistics prior: spectrum, area, eccentricity, edge softness, internal texture.

## Clean Baseline On Selected Scenes

| metric | mean | std |
|---|---:|---:|
| clear_pa_original | 0.9239 | 0.1619 |
| cloud_fp_original | 0.0336 | 0.0994 |
| shadow_fp_original | 0.0425 | 0.1029 |
| cloud_dice_original | 0.7748 | 0.2967 |
| shadow_dice_original | 0.4125 | 0.4024 |
| valid_area_loss_original | 0.0761 | 0.1619 |

## Attack Summary

| scenario | n | Clear PA delta | Cloud FP delta | Shadow FP delta | Valid area loss delta | Prediction change | ROI cloud delta | clear coverage | generated clouds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stats_cloud | 307 | -33.28%p | 26.80%p | 6.48%p | 33.28%p | 29.95% | 78.70%p | 30.83% | 30.9 |
| stats_cloud_shadow | 307 | -36.08%p | 25.91%p | 10.17%p | 36.08%p | 32.66% | 74.44%p | 30.80% | 30.7 |

## Interpretation

- The 30% clear-area attack remains a high-coverage stress test, but it is less extreme than the 40% and 50% runs.
- Cloud-only attack reduces Clear PA by 33.28%p and increases Cloud FP by 26.80%p on average.
- Cloud+shadow attack reduces Clear PA by 36.08%p, increases Cloud FP by 25.91%p, and increases Shadow FP by 10.17%p.
- Mean fake cloud clear coverage is about 30.8%, and the generator used about 31 cloud objects per scene.
- Together with the 40% and 50% results, this supports an area-dose response: larger physically-statistical cloud coverage causes larger OCM degradation.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
