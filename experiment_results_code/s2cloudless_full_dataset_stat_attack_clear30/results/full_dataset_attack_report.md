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
| stats_cloud | 307 | -28.55%p | 28.55%p | 22.22% | 86.23%p |
| stats_cloud_shadow | 307 | -26.56%p | 26.56%p | 21.27% | 79.47%p |

## Clean Baseline On Selected Scenes

- clear PA: 0.9265
- cloud FP: 0.0735
- cloud Dice: 0.4922
- shadow metrics: not applicable, because s2cloudless predicts a binary cloud mask
