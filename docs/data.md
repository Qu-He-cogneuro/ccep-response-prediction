# Data sources

`scripts/download_data.py` downloads every file listed in `data/metadata/provenance.csv` (URL, access date, size and SHA-256) and stops if a hash differs. No data are redistributed here. Archive members have their own hashes, and Git sources are pinned to commits.

## F-TRACT P_11_v2307 (main data)

[EBRAINS record](https://search.kg.ebrains.eu/instances/ea46bcd6-d19b-479a-8d45-ecc486e3c8b1), [doi:10.25493/5AM4-J3F](https://doi.org/10.25493/5AM4-J3F), CC BY-NC-SA 4.0. All 923 files were downloaded:
- 23 parcellations, each with 39 compressed matrices and a label file;
- a descriptor, a licence file and a logo.

The cohort is 613 adults with 625 implantations.

Each parcellation provides:
- the response probability;
- the numbers of stimulation-recording pairs (`N_stimulations`) and of implantations (`N_implantations`) per cell;
- medians and median absolute deviations of amplitude, duration, integral, slope, peak delay, latency start and onset delay;
- three dynamic-causal-model parameters;
- eight conduction-speed estimates.

`N_stimulations` counts electrode pairs, not independent pulses or patients, and no identifiers allow cells to be de-duplicated. The median absolute deviation describes dispersion, not the standard error of a cohort mean.

For HCP-MMP1, 51,931 of the 129,240 directed off-diagonal pairs are observed (40.2%), from 356 of the 360 source parcels. The counts sum to 4,058,070 stimulation-recording pairs. In all 23 parcellations, the observed cells are exactly those with `N_stimulations` ≥ 10; the descriptor's text says N > 10.

The descriptor is inconsistent about spike filtering. The record description says all signals were used irrespective of interictal spikes; page 6 says contacts above the within-patient 80th percentile of spike rate were discarded. Responses are defined with a threshold of Z = 5 on the absolute signal within 200 ms. These features do not distinguish monosynaptic from polysynaptic responses, or excitation from inhibition.

Release history:
- Releases 1706 to 2112 report cohort sizes from 174 to 780 patients of all ages; release 2307 contains 613 adults.
- The DataCite registry lists six quality variants: P_00, P_01, P_10 and P_11 of release 2210, and P_01 and P_11 of release 2307. The variants differ in processing, not in patients.
- Releases 2210 and 2307 share cohort identifiers, and overlap with earlier releases is unknown, so no release can serve as an independent validation set.

## F-TRACT 2112 (stage-1 pilot)

[doi:10.5281/zenodo.7015415](https://doi.org/10.5281/zenodo.7015415): one ZIP archive of 915,288,088 bytes (published MD5 verified). It holds 374 CSV matrices (two age groups, eleven parcellations, seventeen features) and 44 regional vectors. Python pickles in the archive were not opened.

| Parcellation | Sources × receivers | Probability |
|---|---:|---|
| Lausanne2008-33 | 84 × 84 | Numerical |
| Lausanne2008-60 | 130 × 130 | Numerical |
| Lausanne2008-125 | 235 × 235 | Numerical |
| Lausanne2008-250 | 464 × 464 | Numerical |
| Lausanne2008-500 | 1016 × 1016 | Numerical |
| MNI-HCP-MMP1 | 360 × 360 | Numerical |
| AALDilate, AICHA, BrodmannDilate, Freesurfer, Hammers | various | Entirely missing in both age groups |

The website lists Lausanne-60 with 135 parcels; the files have 130. The adult Lausanne-33 matrix has 3,477 of 6,972 off-diagonal pairs observed (49.9%), and no source is observed at every receiver.

The licence is ambiguous: Zenodo's metadata say CC BY 4.0, while its description and the project website say research use only.

## LPFC F-TRACT matrices

[ins-amu/LPFC_F-TRACT](https://github.com/ins-amu/LPFC_F-TRACT) at commit `0589077`, accompanying [doi:10.1093/brain/awaf317](https://doi.org/10.1093/brain/awaf317). 454 numerical and support files were downloaded.

The main efferent matrix (Lausanne-125 to Lausanne-33) has 22 lateral prefrontal stimulation rows and 72 receivers. It contains 762 observed probabilities (48.1%) and 672,529 recordings, with 0 to 119 implantations per pair. The observed cells are exactly those with at least 50 recordings and 3 implantations. The confidence-interval files hold Agresti–Coull half-widths, which ignore clustering within patients. The repository has no data licence.

## Normative connectomes and coordinates

[MICA-MICs](https://doi.org/10.1038/s41597-022-01682-y) (CC0) provided structural connectivity, functional connectivity and geodesic distance in the Glasser atlas for 50 healthy participants (150 matrices):
- 14 subcortical and 2 medial-wall entries were removed from the 376 × 376 matrices, and the upper-triangular storage was symmetrised;
- all 360 remaining parcel names match F-TRACT's after reordering (`data/metadata/atlas_mapping.csv`).

Parcel coordinates are centroids on the fsLR-32k midthickness template, so distances do not depend on which pairs have responses.

HCP S1200 connectomes, used by Seguin et al. (1,000 participants), were not obtained; only release metadata were archived.

## Subject-level CCEP data

The [CCEP Medical Informatics Platform](https://search.kg.ebrains.eu/instances/ebe50517-41d5-4029-9355-04f1e49e23c8) ([doi:10.25493/SV5Z-FSB](https://doi.org/10.25493/SV5Z-FSB)) holds pseudonymised BIDS-iEEG data under a data use agreement. EBRAINS reports 300 patients and the DOI registry 217. Only metadata were downloaded.

## Combining atlas resolutions

Lausanne parcels of finer resolutions cannot be mapped onto coarser ones by name. Pair counts summed over candidate mappings do not match the coarse exports at any resolution, although the totals do (`results/tables/multiscale_audit.csv`). Missing fine-scale probabilities also prevent exact pooling. The cross-resolution scheme (CV6) was therefore not used.
