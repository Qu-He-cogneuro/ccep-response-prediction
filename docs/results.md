# Results

All errors are equal-source mean squared errors: the squared error of the predicted response probability, averaged over the observed receivers of each held-out stimulation source and then over sources. The 356 sources with at least one observed response are each tested once across the five CV2 folds. Intervals are percentile intervals from resampling sources; they describe variability across sources but do not account for shared patients or spatial dependence.

## Stage 1: response transfer against a Lasso baseline

The baseline combined distance, normative structural and functional connectivity and five network-communication measures (Lasso, tuned inside the training sources). Adding residual responses transferred from training sources reduced the error from 0.03062 to 0.02341, a 23.5% reduction (bootstrap interval of the reduction 0.0057 to 0.0087). Averaged over folds and edges instead of sources, R² rose from 0.512 to 0.633.

## Stage 2: a stronger baseline and exclusion tests

### Baseline search

Each training fold searched 345 specifications (`docs/methods.md`). Mean held-out error of the best specification in each family:

| Family | Predictors | Equal-source MSE |
|---|---|---|
| B0 | Distance | 0.03149 |
| B1 | + SC, FC | 0.02951 |
| B2 | + five communication measures | 0.02796 |
| B3 | + nonlinear terms and interactions | 0.02794 |
| B3_sampling | + source and receiver coordinates, sampling counts | 0.02248 |

All five folds selected gradient boosting on the B3_sampling predictors (31 leaves; L2 penalty 10 in fold 1 and 1 in the others). This baseline, B\*, is calibrated on held-out sources (slope 1.009, intercept −0.003, mean bias 0.0007). 221 candidate fits did not converge and were excluded (`results/crt/tables/baseline_search_failures.json`).

### Transfer under exclusions

Against B\*, transfer with the inner-selected kernel reduced the error from 0.02248 to 0.02089 (7.1%). The table shows the change as training sources are excluded around each test source. B\* is refitted and the transfer kernel retuned for every test source and condition.

| Exclusion | Training sources (mean, min) | B\* MSE | Reduction with transfer | 95% interval of ΔMSE |
|---|---|---|---|---|
| None | 284.8, 284 | 0.02248 | 7.07% | 0.00124 to 0.00187 |
| Within 10 mm | 284.2, 281 | 0.02273 | 6.71% | 0.00126 to 0.00178 |
| Within 20 mm | 278.7, 270 | 0.02342 | 3.72% | 0.00067 to 0.00106 |
| Within 30 mm | 267.6, 253 | 0.02443 | 1.52% | 0.00021 to 0.00054 |
| Within 40 mm | 250.7, 233 | 0.02490 | −0.05% | −0.00019 to 0.00016 |
| Within 50 mm | 228.8, 196 | 0.02528 | −0.58% | −0.00031 to 0.00002 |
| Within 60 mm | 201.9, 131 | 0.02611 | −1.27% | −0.00053 to −0.00010 |
| 5% most FC-similar | 269.8, 269 | 0.02432 | 5.69% | 0.00114 to 0.00161 |
| 10% most FC-similar | 255.8, 255 | 0.02520 | 4.56% | 0.00089 to 0.00143 |
| 20% most FC-similar | 227.8, 227 | 0.02610 | 2.45% | 0.00044 to 0.00084 |
| 30% most FC-similar | 198.8, 198 | 0.02717 | 0.61% | −0.00011 to 0.00042 |
| 50% most FC-similar | 142.0, 142 | 0.02813 | −0.72% | −0.00045 to 0.00003 |
| 5% most SC-similar | 269.8, 269 | 0.02377 | 1.49% | 0.00013 to 0.00056 |
| 10% most SC-similar | 255.8, 255 | 0.02439 | 0.61% | −0.00004 to 0.00034 |
| 20% most SC-similar | 227.8, 227 | 0.02512 | −1.60% | −0.00059 to −0.00021 |
| 30% most SC-similar | 198.8, 198 | 0.02697 | −3.31% | −0.00114 to −0.00068 |
| 50% most SC-similar | 142.0, 142 | 0.03033 | −5.29% | −0.00189 to −0.00130 |
| Joint (≥ 30 mm, FC and SC below median) | 81.6, 32 | 0.03263 | −3.80% | −0.00156 to −0.00091 |

The gain comes from nearby and structurally similar sources. It disappears beyond 30–40 mm, and excluding even 20% of the most SC-similar sources removes it.

### Transfer kernels

With no exclusion, each kernel family tuned on its own:

| Kernel | MSE with transfer | Reduction |
|---|---|---|
| Geographic distance | 0.02078 | 7.54% |
| Communication profiles | 0.02078 | 7.57% |
| SC profiles | 0.02087 | 7.18% |
| Equal mixture | 0.02085 | 7.23% |
| FC profiles | 0.02145 | 4.56% |
| Response-informed (predicted from external descriptors) | 0.02170 | 3.47% |
| Selected by inner validation | 0.02089 | 7.07% |

A plain distance kernel performs as well as any connectome-based kernel.

### Negative controls

Each control replaces the training residuals 19 times and reruns the kernel selection (`docs/methods.md`). Observed ΔMSE without exclusion: 0.00159.

| Control | Mean ΔMSE | Range |
|---|---|---|
| N1 spatial sampler (flexible) | 0.00026 | 0.00021 to 0.00032 |
| N2 relabelling within distance strata | 0.00039 | 0.00036 to 0.00042 |
| N3 SC-matched donor sources | 0.00059 | 0.00051 to 0.00066 |
| N4 FC-matched donor sources | 0.00047 | 0.00042 to 0.00053 |
| N5 coverage-matched donor sources | 0.00033 | 0.00029 to 0.00039 |
| N6 smooth fields of matched rank | 0.00027 | 0.00020 to 0.00032 |

The observed gain exceeds every control replicate. Because the spatial sampler is not calibrated (below), this comparison is descriptive and no p-value is reported.

### Calibration of the spatial samplers

Fraction of supported bins inside the central 95% envelope of 199 draws, on the training residuals of fold 0 (criterion: at least 0.90 in every row):

| Diagnostic | Separable | Mask-aware | Flexible | Conditional |
|---|---|---|---|---|
| Source variogram | 0.00 | 0.78 | 0.89 | 0.78 |
| Receiver variogram | 0.22 | 0.67 | 0.89 | 0.89 |
| Source variance | 0.80 | 0.99 | 0.99 | 0.99 |
| Receiver variance | 0.41 | 1.00 | 1.00 | 1.00 |
| Distance strata | 0.20 | 0.80 | 0.80 | 0.80 |
| Pair-count strata | 0.20 | 1.00 | 1.00 | 1.00 |
| Implantation-count strata | 0.80 | 1.00 | 1.00 | 1.00 |
| Source-coverage strata | 0.60 | 1.00 | 1.00 | 1.00 |
| Receiver-coverage strata | 1.00 | 1.00 | 1.00 | 1.00 |

No sampler reproduces the long-distance variogram and the distance-stratified variance of the residuals, so none was used for a significance test across folds.

## Low-rank structure

On the adult Lausanne-33 matrix of release 2112, nested cross-validation over held-out edges chose PCA ranks of 3, 3, 2, 3 and 3 across folds, whereas regularised matrix completion chose rank 0 in every fold. The apparent dimensionality depends on how missing entries are modelled. On the HCP-MMP1 matrix of release 2307, rank-2 PCA reduced held-out edge error by 16.0% relative to receiver means, but spatially smooth random fields and random matrices of matched rank, with the same observation mask, were reconstructed at least as well. In the LPFC matrices, weighted factorisation did not beat receiver means. The data therefore give no evidence for a low-dimensional response structure beyond spatial smoothness.

## Coverage

Response availability falls with distance between stimulation and recording sites (Spearman ρ = −0.48 with independent template distances) and rises with the structural connectivity strength of the stimulated parcel (ρ = 0.21). Four parcels have no evaluable responses (L_V6A, R_V6A, R_PIT, R_7Am). Missing responses are therefore not missing at random, and all results apply to sampled receivers only.

## Figures

`results/crt/figures/`: A, transfer gain against the baselines; B, spatial exclusions; C, spatial sampler control; D, exclusions compared; E, kernels; baseline calibration; sampler calibration and variograms. `results/figures/`: coverage, missingness and the stage-1 pilot.
