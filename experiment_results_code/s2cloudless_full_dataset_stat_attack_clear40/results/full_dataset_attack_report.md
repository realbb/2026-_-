# Full Dataset s2cloudless Physical-Statistical Attack

## Config

- dataset: `C:\Users\NSS\cloud_attack\0_dataset\4172871_Sentinel-2 Cloud Mask Catalogue_cloudsen12`
- selected attack scenes: 307
- min clear percent: 5.0
- cloud count per scene: 3
- opacity: 0.92

## Summary

| scenario | n | Clear PA delta | Cloud FP delta | Prediction change | ROI cloud delta |
|---|---:|---:|---:|---:|---:|
| stats_cloud | 307 | -37.70%p | 37.70%p | 29.54% | 85.83%p |
| stats_cloud_shadow | 307 | -35.06%p | 35.06%p | 28.19% | 79.00%p |

## Clean Baseline On Selected Scenes

- clear PA: 0.9265
- cloud FP: 0.0735
- cloud Dice: 0.4922
- shadow metrics: not applicable, because s2cloudless predicts a binary cloud mask
