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
| stats_cloud | 307 | -10.65%p | 9.87%p | 0.78%p | 10.27% | 80.54%p |
| stats_cloud_shadow | 307 | -12.64%p | 9.13%p | 3.51%p | 12.47% | 75.85%p |

## Clean Baseline On Selected Scenes

- clear PA: 0.9239
- cloud FP: 0.0336
- shadow FP: 0.0425
- cloud Dice: 0.7748
- shadow Dice: 0.4125
