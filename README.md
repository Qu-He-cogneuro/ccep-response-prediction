# Predicting intracranial stimulation responses at unseen sites

Can the response to direct electrical stimulation of a cortical site be predicted from responses measured after stimulating other sites? This repository tests the question on the public [F-TRACT](https://f-tract.eu/) atlas of cortico-cortical evoked potentials, recorded with stereo-EEG in patients with drug-resistant epilepsy. It also examines what such aggregate data can and cannot identify.

**Result: the predictive information is local.** Transferring residual responses from training stimulation sites cut held-out error by 23.5% against a distance-and-connectome baseline. Against a stronger baseline the gain fell to 7.1%. It shrank to 1.5% when training sites within 30 mm of each test site were excluded, and disappeared at 40 mm.

![Transfer gain against spatial exclusion radius](results/crt/figures/B_buffers.png)

*Gain in equal-source mean squared error from response transfer as nearby training sites are excluded (source-held-out folds, 356 stimulation parcels). Bands are source-bootstrap intervals.*

## Data and design

| Item | Value |
|---|---|
| Response data | F-TRACT release P_11_v2307: 613 adults, 625 implantations, response probability per parcel pair |
| Atlas | HCP-MMP1, 360 cortical parcels; 51,931 observed directed pairs (40.2% of possible) |
| Baseline predictors | Euclidean distance, normative structural and functional connectivity (50 MICA-MICs participants), five network-communication measures |
| Validation | Five source-held-out folds; all scaling, imputation and tuning refitted inside the training sources |
| Tests of the gain | Stronger baseline search (345 specifications per fold), spatial exclusions of 0–60 mm, exclusions by structural and functional similarity, six negative controls |

None of four spatial samplers of the training residuals passed a calibration criterion fixed in advance, so no surrogate-based significance test is reported. Spatially smooth random fields matched the low-rank reconstruction diagnostics, so no low-dimensional response structure is claimed. Details are in [docs/results.md](docs/results.md), [docs/methods.md](docs/methods.md) and [docs/data.md](docs/data.md).

## Layout

```text
potent/          Python package: matrix input, atlas harmonisation, baselines, validation, samplers and null models
scripts/         Download, data checks, prediction, exclusion and sampler analyses
configs/         Seeds, rank grids, folds and null settings
tests/           Unit tests (two skip unless the downloaded data are present)
docs/            Data sources, methods and results
data/metadata/   Source URLs, sizes and SHA-256 hashes of every downloaded file
results/         Aggregate tables and figures written by the scripts
```

The package name `potent` comes from the project's working title, "perturbational operator learning". The analyses showed that the data do not support learning a general response operator, so none was built.

## Reproduce

Python 3.11 on macOS (ARM) was used. Stage 1 (data checks, coverage and the source-held-out pilot) runs from the repository root:

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/download_data.py      # about 1 GB; stops if a hash differs
.venv/bin/python scripts/audit_archive.py
.venv/bin/python scripts/audit_current.py
.venv/bin/python scripts/prepare_normative.py
.venv/bin/python scripts/run_audit.py --config configs/audit.json
.venv/bin/python scripts/run_lpfc.py
.venv/bin/python scripts/run_current.py
.venv/bin/python scripts/run_secondary.py
.venv/bin/python scripts/run_matched_nulls.py
.venv/bin/python scripts/audit_multiscale.py
.venv/bin/python scripts/plot_cortex.py
.venv/bin/python scripts/build_metadata.py
.venv/bin/python scripts/verify_outputs.py
.venv/bin/pytest -q
```

Stage 2 (stronger baselines, exclusions and controls) reuses the five CV2 folds of stage 1:

```sh
.venv/bin/python scripts/check_crt_folds.py           # folds against results/crt/fold_checksums.json
.venv/bin/python scripts/run_crt_baselines.py probability
.venv/bin/python scripts/run_crt_transfer.py probability 8
for s in separable mask_aware flexible conditional; do
  .venv/bin/python scripts/check_crt_surrogates.py $s
done
.venv/bin/python scripts/run_crt_controls.py
.venv/bin/python scripts/crt_covariance.py probability
.venv/bin/python scripts/make_crt_tables.py
.venv/bin/python scripts/verify_crt_outputs.py
```

## Data licences

No raw or processed data are redistributed. `scripts/download_data.py` fetches them from the original sources and checks their hashes.

- F-TRACT P_11_v2307 (EBRAINS, [doi:10.25493/5AM4-J3F](https://doi.org/10.25493/5AM4-J3F)): CC BY-NC-SA 4.0
- MICA-MICs normative connectomes ([doi:10.1038/s41597-022-01682-y](https://doi.org/10.1038/s41597-022-01682-y)): CC0
- The baseline follows the framework of [Seguin et al., Neuron 2023](https://doi.org/10.1016/j.neuron.2023.01.027); it is an approximate reimplementation, not an exact reproduction.

## Licence

Code: MIT (see `LICENSE`).
