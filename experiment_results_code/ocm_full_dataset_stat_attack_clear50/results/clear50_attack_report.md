# OCM Physical-Statistical Attack, 50 Percent Clear-Area Coverage

## Setup

- Base experiment settings are kept from `ocm_full_dataset_stat_attack`.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 50% of each scene's GT-clear pixels.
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
| stats_cloud | 307 | -53.93%p | 42.69%p | 11.24%p | 53.93%p | 47.46% | 75.99%p | 50.62% | 53.6 |
| stats_cloud_shadow | 307 | -57.94%p | 42.38%p | 15.56%p | 57.94%p | 50.90% | 73.10%p | 50.64% | 53.3 |

## Interpretation

- The 50% clear-area attack is intentionally much stronger than the previous 3-cloud physical-statistical attack.
- Cloud-only attack reduces Clear PA by 53.93%p and increases Cloud FP by 42.69%p on average.
- Cloud+shadow attack reduces Clear PA by 57.94%p, increases Cloud FP by 42.38%p, and increases Shadow FP by 15.56%p.
- The attack ROI cloud prediction increase remains high: 75.99%p for cloud-only and 73.10%p for cloud+shadow.
- Because half of the usable clear area is deliberately converted into fake cloud, this should be interpreted as a high-coverage stress test rather than a subtle localized perturbation.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
