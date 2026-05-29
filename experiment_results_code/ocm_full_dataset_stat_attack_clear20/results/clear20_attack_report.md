# OCM Physical-Statistical Attack, 20 Percent Clear-Area Coverage

## Setup

- Base experiment settings are kept from `ocm_full_dataset_stat_attack`.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 20% of each scene's GT-clear pixels.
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
| stats_cloud | 307 | -22.70%p | 18.37%p | 4.33%p | 22.70%p | 20.83% | 79.25%p | 20.93% | 20.4 |
| stats_cloud_shadow | 307 | -24.35%p | 17.53%p | 6.82%p | 24.35%p | 22.72% | 75.60%p | 20.93% | 20.1 |

## Interpretation

- The 20% clear-area attack is a lower-coverage stress test than the 30%, 40%, and 50% runs.
- Cloud-only attack reduces Clear PA by 22.70%p and increases Cloud FP by 18.38%p on average.
- Cloud+shadow attack reduces Clear PA by 24.35%p, increases Cloud FP by 17.53%p, and increases Shadow FP by 6.82%p.
- Mean fake cloud clear coverage is about 20.9%, and the generator used about 20 cloud objects per scene.
- The result keeps the same area-dose trend: reducing fake cloud coverage from 30% to 20% lowers the global degradation, while the ROI itself is still usually classified as cloud.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
