# OCM Physical-Statistical Attack, 10 Percent Clear-Area Coverage

## Setup

- Base experiment settings are kept from `ocm_full_dataset_stat_attack`.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 10% of each scene's GT-clear pixels.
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
| stats_cloud | 307 | -10.65%p | 9.87%p | 0.78%p | 10.65%p | 10.27% | 80.54%p | 11.07% | 10.3 |
| stats_cloud_shadow | 307 | -12.64%p | 9.13%p | 3.51%p | 12.64%p | 12.47% | 75.85%p | 11.03% | 10.3 |

## Interpretation

- The 10% clear-area attack is the lowest-coverage run in the current sweep.
- Cloud-only attack reduces Clear PA by 10.65%p and increases Cloud FP by 9.87%p on average.
- Cloud+shadow attack reduces Clear PA by 12.64%p, increases Cloud FP by 9.13%p, and increases Shadow FP by 3.51%p.
- Mean fake cloud clear coverage is about 11.0%, and the generator used about 10 cloud objects per scene.
- Despite much smaller coverage, the attack ROI itself is still usually classified as cloud, with ROI cloud prediction increasing by about 76-81%p.
- This completes a clear coverage-dose curve from 10% to 50%.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
