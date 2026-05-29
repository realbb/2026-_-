# Full Dataset OCM Physical-Statistical Attack

## Config

- dataset: `C:\Users\NSS\cloud_attack\0_dataset\4172871_Sentinel-2 Cloud Mask Catalogue_cloudsen12`
- selected attack scenes: 307
- min clear percent: 5.0
- cloud count per scene: 3
- opacity: 0.92

## Summary

| scenario | n | Clear PA delta | Cloud FP delta | Shadow FP delta | Prediction change | ROI cloud delta |
|---|---:|---:|---:|---:|---:|---:|
| stats_cloud | 307 | -43.75%p | 34.96%p | 8.79%p | 38.85% | 77.39%p |
| stats_cloud_shadow | 307 | -47.25%p | 34.38%p | 12.87%p | 41.99% | 73.90%p |

## Clean Baseline On Selected Scenes

- clear PA: 0.9239
- cloud FP: 0.0336
- shadow FP: 0.0425
- cloud Dice: 0.7748
- shadow Dice: 0.4125
