# Methods

## Prediction target

Rows of the response matrix are stimulation sources and columns are recording parcels (receivers), in the HCP-MMP1 atlas (360 cortical parcels). The main outcome is the response probability of F-TRACT release P_11_v2307. Only observed entries are predicted: unobserved pairs stay missing, and the diagonal is excluded. The error measure is the equal-source mean squared error: squared errors are averaged over the observed receivers of each held-out source, then over sources, so that densely sampled sources do not dominate.

## Validation schemes

`potent/validation/splits.py` builds five folds for each scheme:

| Scheme | Held out together |
|---|---|
| CV0 | Random response entries (used for reconstruction diagnostics only) |
| CV1 | Receivers |
| CV2 | Stimulation sources (the main scheme) |
| CV3 | Stimulation sources of one network |
| CV4 | Pairs of source and receiver networks |

Networks are seven spectral clusters of the normative functional connectivity from MICA-MICs; they are working groups, not canonical network labels. Two further schemes, a held-out release (CV5) and transfer across atlas resolutions (CV6), are implemented but were not used: no two F-TRACT releases are known to contain different patients, and the Lausanne resolutions could not be mapped onto each other (`docs/data.md`).

All scaling, imputation, tuning and residual fits are refitted inside the training sources of each fold, with inner source-grouped folds where a choice has to be made. Responses of held-out sources are never used. External predictors (distance, normative connectomes, template coordinates) contain no stimulation responses and are therefore available for every parcel.

The five CV2 folds written by `run_current.py` are reused unchanged in stage 2. `check_crt_folds.py` compares them with their checksums in `results/crt/fold_checksums.json`:

| Fold | Test sources | Test entries |
|---|---:|---:|
| 0 | 72 | 10,603 |
| 1 | 71 | 10,420 |
| 2 | 71 | 10,565 |
| 3 | 71 | 10,232 |
| 4 | 71 | 10,111 |

## Stage 1: conventional baseline and response transfer

The conventional baseline follows the framework of Seguin et al. (2023). Its predictors are:
- Euclidean distance between template parcel centroids (and its logarithm);
- normative structural connectivity (SC) and functional connectivity (FC) from 50 MICA-MICs participants;
- five communication measures on the SC graph: shortest-path efficiency, navigation efficiency, search information, communicability and diffusion efficiency.

A Lasso model is tuned by source-grouped inner cross-validation.

Response transfer adds, for a held-out source, a kernel-weighted average of the baseline residuals of the training sources. The kernel is Gaussian in the distance between stimulation sites. Its bandwidth (10, 30, 60 or 100 mm) is chosen on inner source folds that refit the whole baseline.

## Stage 2: stronger baselines, exclusions and controls

**Baseline search** (`run_crt_baselines.py`). Each outer training fold compares 345 specifications in five predictor families:

| Family | Predictors |
|---|---|
| B0 | Distance |
| B1 | B0 + SC, FC |
| B2 | B1 + five communication measures |
| B3 | B2 + nonlinear transforms and interactions |
| B3_sampling | B3 + source and receiver coordinates, and the log pair and implantation counts of each entry |

Three distance bases were used: logarithmic, cubic spline with fixed knots, and Gaussian radial basis. Three estimators were used:
- Ridge (6 penalties);
- elastic net, including the Lasso (15 settings per basis);
- histogram gradient boosting (6 settings per family).

Fits weight every source equally. The specification with the lowest inner source-held-out error is B\*. The sampling counts in B3_sampling describe how densely each pair was recorded. B\* therefore predicts responses given the sampling design; it does not predict where future electrodes will be placed.

**Exclusions** (`run_crt_transfer.py`). For every held-out source, training sources are removed by one of three rules:
- **Spatial:** within 0 to 60 mm of the source.
- **Connectome:** among the 5% to 50% most similar in FC or SC profile (Pearson correlation of normative connectivity rows; ties broken by atlas index).
- **Joint:** closer than 30 mm, or more FC-similar or SC-similar than the median between training sources.

The B\* specification of the outer fold is refitted on the remaining sources and on their inner folds, and the transfer kernel, its scale and a shrinkage factor (0, 0.5 or 1) are retuned on those inner folds. Inner folds are not themselves buffered, which can make the chosen kernel scale optimistic for extrapolation. The outer exclusions are exact.

**Transfer kernels.** Each kernel is a Gaussian of a distance between stimulation sites:
- geographic distance (scales 10 to 160 mm);
- correlation distance between SC, FC or communication profiles;
- equal mixtures of these;
- a response-informed kernel, whose coordinates are predicted from external descriptors by a ridge regression fitted to the training residual profiles.

The kernel used for the main result is selected among all of these by inner validation.

**Negative controls** (`run_crt_controls.py`). Each control replaces the training residuals and reruns the complete inner kernel selection, 19 times:

| Control | Replacement residuals |
|---|---|
| N1 | Drawn from the flexible spatial sampler |
| N2 | Sources relabelled within strata of mean distance |
| N3 | Taken from one of the 10% most SC-similar sources |
| N4 | Taken from one of the 10% most FC-similar sources |
| N5 | Taken from a source with similar coverage |
| N6 | Smooth spatial fields of matched rank |

Gaps in donor rows are filled with training receiver means before the original observation mask is restored.

**Spatial samplers** (`potent/simulation/crt_surrogates.py`, `check_crt_surrogates.py`). Four samplers of residual fields were developed on the training residuals of fold 0:
- **Separable:** Gaussian source and receiver covariances with iterative variance rescaling.
- **Mask-aware:** a Gaussian kernel mixture fitted with the observation mask taken into account.
- **Flexible:** as mask-aware, with Gaussian, exponential and wave kernels.
- **Conditional:** as flexible, after removing receiver and stratum means, with mirror-symmetric kernels.

Each was compared with the data on nine diagnostics:
- directed source and receiver variograms;
- source and receiver variances;
- variances within strata of distance, pair count, implantation count, source coverage and receiver coverage.

A sampler counted as calibrated if, for every diagnostic, at least 90% of at least three supported bins fell inside the central 95% envelope of 199 draws. This criterion was fixed before the samplers were run. A calibrated sampler would have been used for a significance test in all folds.

**Residual covariance** (`crt_covariance.py`). The training-source covariance of cross-fitted B3_sampling residuals was computed with receiver centring, zero imputation of missing entries, row normalisation and 10% diagonal shrinkage. It is kept for exploration and is not interpreted.

## Comparison with Seguin et al. (2023)

| Component | Here | Seguin et al. |
|---|---|---|
| Responses | F-TRACT P_11_v2307, 613 adults | 550 patients from 20 centres |
| Normative connectomes | 50 MICA-MICs participants | 1,000 HCP participants |
| Distance | Template centroid distance (fsLR-32k) | Original computation |
| SC | Mean log weights, edges present in ≥ 50% of participants; 87% dense | Consensus connectome |
| Communication measures | Python implementations; parity with the Brain Connectivity Toolbox not established | Brain Connectivity Toolbox |
| Regression | Lasso, 4 penalties, source-grouped inner folds | glmnet |
| Validation | CV0 to CV4: entries, receivers, sources or networks held out | Repeated random-pair and centre-half validation |

Seguin et al. did not publish code, and the centre partitions are not available, so this is an approximate reimplementation; no published statistic is reproduced exactly.

## Limitations

- The data are aggregate. Matrix cells pool different patients and electrode montages, and the counts are numbers of stimulation-recording pairs, not independent patients or pulses. Patient overlap between cells cannot be determined, so source-level intervals are descriptive.
- Missingness depends on distance and connectivity (`docs/results.md`), so every result applies to sampled receivers only.
- No calibrated spatial null distribution was obtained. Matching marginal variograms would not by itself make the replacements exchangeable with the real residuals, because a spatially coherent process correlates training and test responses.
