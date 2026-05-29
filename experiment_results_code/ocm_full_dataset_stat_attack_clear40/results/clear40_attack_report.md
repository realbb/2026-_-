# OCM Physical-Statistical Attack, 40 Percent Clear-Area Coverage

## Setup

- Base experiment settings are kept from `ocm_full_dataset_stat_attack`.
- Dataset considered: 513 Sentinel-2 Cloud Mask Catalogue scenes.
- Attack-usable scenes: 307 scenes with `clear_percent >= 5.0`.
- Target fake cloud area: 40% of each scene's GT-clear pixels.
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
| stats_cloud | 307 | -43.75%p | 34.96%p | 8.79%p | 43.75%p | 38.85% | 77.39%p | 40.72% | 42.0 |
| stats_cloud_shadow | 307 | -47.25%p | 34.38%p | 12.87%p | 47.25%p | 41.99% | 73.90%p | 40.75% | 41.7 |

## Interpretation

- The 40% clear-area attack is a high-coverage stress test, but less extreme than the 50% run.
- Cloud-only attack reduces Clear PA by 43.75%p and increases Cloud FP by 34.96%p on average.
- Cloud+shadow attack reduces Clear PA by 47.25%p, increases Cloud FP by 34.38%p, and increases Shadow FP by 12.87%p.
- Mean fake cloud clear coverage is about 40.7%, and the generator used about 42 cloud objects per scene.
- Compared with 50% coverage, degradation scales down but remains severe, which supports an area-dose response interpretation.

## Output Files

- `per_attack_metrics.csv`
- `metrics_summary.csv`
- `generated_cloud_parameters.csv`
- `selected_attack_scenes.csv`
- `skipped_scenes.csv`
