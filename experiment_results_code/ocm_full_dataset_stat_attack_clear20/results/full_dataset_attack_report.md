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
| stats_cloud | 307 | -22.70%p | 18.37%p | 4.33%p | 20.83% | 79.25%p |
| stats_cloud_shadow | 307 | -24.35%p | 17.53%p | 6.82%p | 22.72% | 75.60%p |

## Clean Baseline On Selected Scenes

- clear PA: 0.9239
- cloud FP: 0.0336
- shadow FP: 0.0425
- cloud Dice: 0.7748
- shadow Dice: 0.4125
