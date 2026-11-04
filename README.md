# Reliability of fine-tuned deep learning models for retinal disease recognition on BRSET

Pre-registration and analysis code for a study of image quality, camera type, preprocessing, uncertainty and conformal guarantees on the BRSET fundus dataset.

Author: Adebayo Adewumi Abayomi-Alli, Vilnius Gediminas Technical University, Lithuania (ORCID 0000-0002-3875-1606)

Registered: 4 November 2026 (version v1.0)

## Contents

- `PREREGISTRATION.md`: aims, research questions, hypotheses (H1 to H7b), definitions, statistical analysis plan, plans for Stages 3 and 4, analyses already done before registration, deviations, and analyses not yet performed.
- `CHECKSUMS.txt`: SHA-256 checksums of the patient-level split file and of every script in `code/`.
- `code/`: Python scripts for the data split, training, evaluation, camera and quality analyses, and the paper tables, plus `requirements.txt`.
- `.zenodo.json`: metadata used by Zenodo to archive this release.

## What is not included

- The BRSET images and labels. The dataset is available from PhysioNet under its own access terms.
- The split file `splits/split_seed42.csv`. Only its SHA-256 checksum is published in `CHECKSUMS.txt`.
- Trained model weights and prediction files.

## Environment

Install the packages in `code/requirements.txt`. PyTorch and torchvision are not listed there because the correct build depends on the CUDA version, so install them from pytorch.org for your system. `python-docx` is optional and only needed to write the Word versions of the tables.

## Checking the deposit

To verify that a script is unchanged, compute its SHA-256 hash and compare it with the value in `CHECKSUMS.txt`.

## Citation

Archived at Zenodo: https://doi.org/10.5281/zenodo.23957486 (GitHub release v1.0-preregistration)

Abayomi-Alli, A. (2026). Pre-registration and analysis code: reliability of fine-tuned deep learning models for retinal disease recognition on BRSET [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23957486
