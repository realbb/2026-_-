# Real Cloud Statistics Analysis Record

## Analysis Scope

- Dataset: `C:\Users\NSS\cloud_attack\0_dataset\4172871_Sentinel-2 Cloud Mask Catalogue_cloudsen12`
- Paired subscene/mask files used: 513
- Total labelled pixels: 535,820,292
- Cloud pixels: 281,726,534
- Shadow pixels: 7,856,593
- Scenes with cloud: 386
- Scenes with shadow: 98

## Global Spectral Mean

| class | visible | B02 | B03 | B04 | B08 | B10 | B11 | B12 | NDVI | NDSI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clear | 0.2386 | 0.2459 | 0.2254 | 0.2446 | 0.2921 | 0.0072 | 0.1903 | 0.1456 | 0.1055 | 0.1010 |
| cloud | 0.4712 | 0.4938 | 0.4494 | 0.4706 | 0.4855 | 0.0591 | 0.2737 | 0.2265 | 0.0237 | 0.2242 |
| shadow | 0.1085 | 0.1304 | 0.1037 | 0.0915 | 0.1244 | 0.0026 | 0.0810 | 0.0510 | 0.1294 | 0.2066 |

## Cloud Shape / Texture Summary

- cloud components after min-area filter: 17,681
- area px median / q95: 104.0 / 4354.0
- compactness median / q95: 0.523 / 0.942
- eccentricity median / q95: 0.779 / 0.941
- visible contrast p95-p05 median / q95: 0.0493 / 0.2975

- shadow components after min-area filter: 15,598
- shadow area px median / q95: 97.0 / 1788.6

## Cloud Edge Profile

Mean reflectance increase from clear side -5 px to cloud side +5 px:
- B02: 0.0627
- B03: 0.0641
- B04: 0.0719
- B08: 0.0651
- B11: 0.0773
- B12: 0.0723

## Shadow Geometry

- cloud-shadow nearest component pairs: 15,598
- offset distance px median / q95: 28.6 / 108.2
- shadow/cloud area ratio median / q95: 0.794 / 22.726

## Output Files

- `global_streaming_mean_std.csv`: class-wise mean/std over all labelled pixels
- `sampled_quantiles_by_class.csv`: class-wise band/index quantiles from stratified pixel samples
- `component_shape_texture_stats.csv`: cloud/shadow component shape and texture statistics
- `cloud_edge_reflectance_profile.csv`: reflectance profile by signed distance to cloud edge
- `shadow_geometry_stats.csv`: nearest cloud-shadow component offset statistics
- `figures/`: spectral, shape, and edge profile plots
