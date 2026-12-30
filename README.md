# Reliability of retinal disease recognition on BRSET: image quality, camera type and uncertainty

Code, pre-registered analysis plan and change log for the study "Retinal Disease Recognition with Robustness and Uncertainty Analysis" (working title; update after acceptance).

- Author: Adebayo Adewumi Abayomi-Alli, Vilnius Gediminas Technical University, Lithuania. ORCID: 0000-0002-3875-1606
- Pre-registration: GitHub release `v1.0-preregistration` (4 November 2026), archived on Zenodo: https://doi.org/10.5281/zenodo.23957486 (record: https://zenodo.org/records/23957486)
- Paper: [add citation and DOI after acceptance]
- Code licence: MIT (see `LICENSE`). The licence covers the code in this repository only, not the datasets.

## Research use only

The models and analyses here evaluate how image quality, camera type and uncertainty affect retinal image classifiers on retrospective data. They are not a medical device and must not be used for diagnosis, screening, triage or any decision about patients.

## Data access statement

This repository contains no retinal images, no label files, no patient or image identifiers, no patient-level data split and no image-level model predictions.

The datasets used are not ours to share. To reproduce the analyses you must obtain each dataset yourself:

| Dataset | Use in the study | How to obtain it | Licence |
|---|---|---|---|
| BRSET v1.0.2 (16,266 images, 8,524 patients) | training, validation, test | PhysioNet, credentialed access and data use agreement: https://doi.org/10.13026/mysn-8b26 | PhysioNet Credentialed Health Data License 1.5.0 and its data use agreement |
| mBRSET v1.0 | external test only, no retraining | PhysioNet, credentialed access: https://doi.org/10.13026/qxpd-1y65 | PhysioNet Credentialed Health Data License 1.5.0 and its own data use agreement |
| IDRiD | external test only, no retraining | IEEE Dataport: https://doi.org/10.21227/H25W98 | CC BY 4.0 |

Rules that follow from the licences and that apply to anyone using this repository:

1. Do not upload BRSET or mBRSET images, label files or derived per-image files (splits, predictions, image lists, review keys) to this repository, to Zenodo or to any other public place.
2. Do not show BRSET or mBRSET images to people outside your approved data use agreement. The planned clinician review of high-confidence errors in this study was not carried out for this reason.
3. Only aggregate results (counts, rates, metrics with confidence intervals) are published. Do not add example images from BRSET or mBRSET to figures.
4. `audit_review_key.csv`, `audit_review_form.csv` and `stage4_figure19_key.csv` list image identifiers. They are produced locally by `stage4_audit.py` and are never committed.

### Verifying the data split

The study used one fixed patient-level 70/15/15 split (random seed 42, iterative stratification on findings, diabetic retinopathy, low-quality flag and camera; `code/data.py`, function `make_split`). The split file is not published because it contains BRSET patient identifiers. `CHECKSUMS.txt` holds its SHA-256 checksum. The checksum was computed on a Windows computer, so the file has Windows line endings (CRLF).

To check that you obtain the same split (BRSET version used in the study: v1.0.2, published 27 July 2026):

1. Install the pinned environment (`requirements_frozen.txt`; the split depends on iterative-stratification 0.1.9, scikit-learn 1.9.1, numpy 2.5.4 and pandas 3.1.0).
2. Make sure `splits/split_seed42.csv` does not exist. `data.py` reuses an existing split file and only creates a new one if none is found.
3. Run `python code/data.py --root <your BRSET folder>`. This writes `splits/split_seed42.csv` and prints the split report. The study split has 11,384 training images (5,966 patients), 2,440 validation images and 2,442 test images (1,279 patients).
4. Compute the checksum, independent of your operating system, and compare it with the split-file line in `CHECKSUMS.txt`:

```
python -c "import hashlib; d=open('splits/split_seed42.csv','rb').read().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'); print(hashlib.sha256(d).hexdigest())"
```

If the checksums differ, your split is not the one used in the paper (for example because of a different dataset version or library version). Please report this when comparing results.

## Reproducing the analyses

1. Create the environment: Python 3.13.2 and the pinned packages in `requirements_frozen.txt` (`requirements.txt` lists the direct dependencies). PyTorch 2.6.0 with CUDA 12.4 was used. The older instructions in `README_windows.md` mention other Python versions; the paper used 3.13.2.
2. Set the paths to your own copy of the data: `BRSET_ROOT`, `BRSET_LABELS`, `BRSET_IMGDIR` and `BRSET_CACHE` (see `README_windows.md`).
3. Follow `RUN_ORDER.md`: it lists each script, its command and what it produces. Scripts after `stage4_uncertainty.py` need no GPU and read saved logits only.
4. Bootstrap settings: patient-level cluster bootstrap, 2,000 replicates, seed 0. Training: 5 seeds per configuration. Exact hyperparameters are in the paper (Table 2) and in `train.py`.

Table and figure numbers inside `RUN_ORDER.md` and in script docstrings follow the internal numbering used while the analyses were run. They differ from the numbers in the published paper; the mapping is given in `RUN_ORDER.md`.

Two scripts can write images from BRSET (`stage3_figure10.py` and the figure output of `stage4_audit.py`). The images are for local inspection only and must not be published (rule 3 above).

Hardware used: Windows laptop (Lenovo Legion 9 16IRX9, NVIDIA RTX 4090 GPU, driver 566.26, CUDA 12.7 reported by nvidia-smi). Training used bfloat16 autocast, final predictions float32. Results on other hardware or library versions may differ slightly.

## Repository contents

| Item | Description |
|---|---|
| `PREREGISTRATION.md` | the registered analysis plan (v1.0, 4 November 2026) |
| `CHECKSUMS.txt` | SHA-256 of the split file and of the analysis code at registration |
| `POST_REGISTRATION_CHANGES.md` | every deviation from and addition to the registered plan, with status |
| `EXTERNAL_VALIDATION_PRESPEC.md` | plan for the exploratory external test, written before any external result |
| `MODEL_AND_DATA_CARD.md`, `DATA_DESCRIPTION.md` | model card and data card (working documents) |
| `limitations_and_deviations.md` | limitations of the study |
| `CLAIM_2024_checklist.md`, `TRIPOD_AI_checklist.md` | reporting checklists with the location of each item |
| `code/` | analysis code, by stage (`stage0_*` to `stage5_*`) |
| `RUN_ORDER.md`, `README_windows.md` | how to run the code |

Trained model weights are not released. Whether weights trained on BRSET may be redistributed under the PhysioNet licence has not been verified.

## Registered analyses and later changes

The plan was registered after the baseline, image-quality and camera analyses had been run (section 7 of the registration). The hypotheses on architecture comparison, image quality, synthetic degradation and camera transfer are therefore pre-specified analyses of results seen before registration, not blind confirmatory tests. The hypotheses on input preprocessing, uncertainty, recalibration and conformal prediction were registered before any analysis. The external evaluation on mBRSET and IDRiD was added later and is exploratory. See `POST_REGISTRATION_CHANGES.md` for the full list.

## How to cite

Cite the paper once published. Until then, cite the registration: Abayomi-Alli, A. A. (2026). Pre-registration: reliability of fine-tuned deep learning models for retinal disease recognition on BRSET (v1.0). Zenodo. https://doi.org/10.5281/zenodo.23957486

Also cite the datasets you use (BRSET: Nakayama et al., 2026; Nakayama et al., 2024b, PLOS Digital Health 3(7):e0000454; mBRSET: Nakayama et al., 2024a; IDRiD: Porwal et al., 2018).

## Contact

Adebayo Adewumi Abayomi-Alli, Vilnius Gediminas Technical University. Questions about the code: open an issue in this repository.
