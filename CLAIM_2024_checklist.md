# CLAIM 2024 checklist, working draft (7 November 2026, updated 30 December 2026)

Study: Retinal disease recognition with robustness and uncertainty analysis on BRSET. Pre-registration: GitHub release v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486.

How this was made. CLAIM 2024 (Tejani, Klontzas, Gatti et al., Radiology: Artificial Intelligence 2024;6(4):e240300, doi:10.1148/ryai.240300) has 44 items; two independent sources agree on the count. I could not download the official form (the publisher site blocked the download), so the item descriptions below are my short paraphrases of each item as summarised from the article, and the item numbers follow that summary. BEFORE SUBMISSION: copy the answers into the official checklist file (ryai240300_CLAIMchecklist.docx, supplement of the CLAIM 2024 article), check each item's exact wording and number there, and use the "applicable / not applicable" options the 2024 form offers.

Status: DONE = the study already contains it (evidence named). MANUSCRIPT = content exists, text to be written. CHECK = a fact must be confirmed from a file or from the dataset documentation before it is written. GAP = not done, either do it or justify it in the paper. "Where" = manuscript section, to be filled when the manuscript exists.

## Table and figure numbers

Numbers in this document are the internal numbers used while the analyses were run. The paper (manuscript v4, 30 December 2026) renumbers them. Main tables: 1 to Table 6, 3 to Table 7, 5 to Table 8, 9 to Table 9, 12 to Table 10, 16 to Table 11, 18 to Table 12, 20 (compact) to Table 13, 22 to Table 14. Supplementary tables: 4 to S1, 6 to S2, 8 to S3, 10 to S4, 13 (GEE) to S5, 17 to S6, 19 to S7. Figures: 3 to Figure 2, 8 to Figure 3, 16 to Figure 4, 17 to Figure 5, 18 to Figure 6, 4 to S1, 6 to S2, 14 to S3. Internal Tables 2, 7, 11, 14, 15 and 21 and the internal supplementary Tables S1 to S13 of the study plan that are not listed here (group sizes S7, severity S8 and S9, confusion matrix S10, sex and age S11, external S12 and S13, camera error detection S5, camera conformal S6) are not in the paper; they exist as outputs in the repository scripts. The full mapping is at the end of RUN_ORDER.md.

| # | Item (paraphrase) | Status | Evidence in this study | Where |
|---|---|---|---|---|
| 1 | Title or abstract identifies AI methodology and technology | MANUSCRIPT | Title contains "recognition"; name deep learning in title or abstract | |
| 2 | Structured abstract: design, data, split level, statistics, availability | MANUSCRIPT | Retrospective, BRSET, patient-level split, patient-level bootstrap, code released, data under PhysioNet licence | |
| 3 | Background, intended role of AI, prior work | MANUSCRIPT | | |
| 4 | Aims, objectives, hypotheses (pre-specified) | DONE | H1 to H7b and E-numbers in the registered plan; registration v1.0 on Zenodo; deviations in POST_REGISTRATION_CHANGES.md | |
| 5 | Prospective or retrospective | DONE | Retrospective analysis of a public dataset | |
| 6 | Study goal, intended use, prediction type and target | MANUSCRIPT | Primary: referable DR (ICDR >= 2, binary); secondary: multi-label findings. State that this is a research evaluation, not a deployment claim | |
| 7 | Data sources, match to target population | MANUSCRIPT | BRSET v1.0.2 (PhysioNet), 16,266 images, Brazil, Canon and Nikon cameras; single country is limitation 1 | |
| 8 | Inclusion and exclusion criteria, case selection | DONE | Stage 0 audit: 16,266 images, 8,524 patients, no duplicated identifiers or label rows, no missing ICDR or quality flags, so no image needs excluding. Splits sum to 16,266 images (11,384 + 2,440 + 2,442; Table 6 of manuscript v4), so none excluded | |
| 9 | Preprocessing steps and software | DONE | data.py: fundus crop, resize to 384 px (area interpolation), four input transforms (rgb, CLAHE on LAB lightness, green channel, Frangi vesselness); OpenCV and scikit-image | |
| 10 | Whether data subsets were selected and how | MANUSCRIPT | High-quality test subset (2,139 images) for synthetic degradation; camera-specific and size-matched training subsets (subsample.py, patient-level, per-seed); validation-only calibration sets | |
| 11 | De-identification | DONE | BRSET: file identifiers, patient name, exam date and headers removed and every image reviewed; UNIFESP review board approval, consent waived (PhysioNet page) |  |
| 12 | Missing data and bias | DONE | Image-only models use no tabular data. Age missing for 5,446 images (33%), used only in Table 1 and S11 (own row); other clinical columns mostly missing and not used (limitation 5b) | |
| 13 | Image acquisition protocol | DONE | BRSET: Nikon NF505 and Canon CR-2 cameras, three centres in Sao Paulo, trained non-medical staff, pharmacological mydriasis, fovea-centred 45 degree images, JPEG without preprocessing (PhysioNet page, cite the dataset) |  |
| 14 | Reference standard definition | DONE | Dataset ICDR grade; referable DR = ICDR >= 2 (dr_threshold = 2; the audit script asserts it reproduces the saved labels) | |
| 15 | Justify reference standard, its errors and bias | MANUSCRIPT | Limitation 4 (dataset's own labels, no re-grading, boundary noise) | |
| 16 | Annotation source, annotator number, qualifications, training | DONE | BRSET: one retinal specialist ophthalmologist labelled all images with criteria set by the research group; no other qualifications or training given (PhysioNet page) |  |
| 17 | How the test set was annotated | DONE | Same single-annotator labels for all partitions; no separate test annotation (PhysioNet page) |  |
| 18 | Inter-rater and intra-rater variability | GAP | Not measured and not measurable: the dataset has one annotator and reports no agreement. The planned clinician review of 48 images will not be done (the data use agreement did not allow showing images to reviewers, and PhysioNet did not reply); state this as a limitation (limitations 4, 23 to 25) |  |
| 19 | How data were assigned to train, tune, test; proportions | DONE | Fixed 70/15/15 multilabel-stratified patient-level split, seed 42 (data.py); test 2,442 images, validation 2,440 | |
| 20 | Level at which partitions are disjoint | DONE | Patient level (1,279 patients each in validation and test; Table S7) | |
| 21 | Intended test sample size and how determined | GAP | No a priori calculation: the test set is what the fixed split gives. Report instead the precision (CIs) and counts (145 positives, 83 patients, 13 low-quality positives; Table S7) and say there was no power calculation | |
| 22 | Model architecture in enough detail to reconstruct | MANUSCRIPT | ResNet-50, DenseNet-121, EfficientNet-B3, ViT-B/16 (timm names in config.json); winner EfficientNet-B3 with green input; single logit output, dropout 0.3, drop path 0.1 where supported (train.py defaults; confirm from config.json) | |
| 23 | Software libraries and versions | DONE | requirements.txt pinned from the frozen environment (torch 2.6.0+cu124, torchvision 0.21.0+cu124, timm 1.0.30, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, scikit-image 0.26.0, opencv-python-headless 5.0.0.93); Python 3.13.2; NVIDIA driver 566.26, CUDA 12.7 (nvidia-smi) | |
| 24 | Parameter initialisation, transfer learning | DONE | timm pretrained weights (pretrained=True in build_model); record the exact weight tag from pretrained_cfg saved in each config.json | |
| 25 | Training procedure: augmentation, stopping, hyperparameters, loss | DONE | AdamW, one-cycle cosine schedule (10% warm-up), 20 epochs, binary cross-entropy (optional class weight set per frozen config), bf16 autocast for training and per-epoch validation, geometric augmentation only (flip, rotation 15, random resized crop 0.85 to 1.0); learning rates by architecture (Methods 3.2 of the paper), frozen across inputs (limitation 6) | |
| 26 | Final model selection method and metric | DONE | Checkpoint with best validation AUPRC; winner by highest mean validation AUPRC over 3 seeds (stage3_select.py); limitation 7 | |
| 27 | Ensemble components and combination | DONE | 5 seeds, mean of the 5 sigmoid probabilities; also MC dropout variants (Stage 4) | |
| 28 | Performance metrics and why | MANUSCRIPT | AUROC, AUPRC, sensitivity and specificity at the validation-fixed 90%-sensitivity threshold, ECE, Brier, NLL, coverage and set size | |
| 29 | Uncertainty measures and significance tests, software | DONE | Patient-level cluster bootstrap (2,000 replicates), paired differences, Holm within families, GEE for interactions (statsmodels); versions from pip freeze | |
| 30 | Robustness or sensitivity to assumptions | DONE | Quality and camera subgroups, cross-camera transfer, synthetic degradation (Table 11, S8, S9), 5-seed variability. Split sensitivity (Table S2, E1.3) is still deferred, so say so | |
| 31 | Explainability or interpretability | GAP | No saliency or similar method was used. State that explicitly (item can be marked not applicable only if the paper says so) | |
| 32 | Internal evaluation, consistency with training | MANUSCRIPT | Validation versus test results; training curves in run logs | |
| 33 | External testing, or justification | DONE | Exploratory external test of the BRSET-trained winner without retraining on mBRSET (4,884 images) and IDRiD (516 images), Tables S12 and S13; pre-specified before any result (EXTERNAL_VALIDATION_PRESPEC.md, commit 998abbb); results in limitations 27 to 31 | |
| 34 | Trial registration if applicable | N/A | Not a clinical trial; analysis plan was pre-registered (Zenodo DOI above) | |
| 35 | Numbers included and excluded, flowchart | MANUSCRIPT | Counts in Table 6 of the paper (group sizes with patients, internal S7, are not in the paper); flowchart not yet drawn (images, patients, split, subsets); depends on item 8 | |
| 36 | Demographics and clinical characteristics per partition, sources of bias | DONE | Table 1 (age, sex, diabetes status, camera, quality); check the final table covers every partition | |
| 37 | Performance with uncertainty on all partitions and demographic subgroups | DONE | Quality and camera subgroups with CIs; Table S11 by sex (female 84.6% vs male 83.8% sensitivity, difference +0.9, CI -12.3 to +15.0) and age band (only 60 and over has 30 or more positives; under 40 has 2, 40 to 59 has 16, descriptive); age missing for 827 test images | |
| 38 | Accuracy with CIs, calibration, handling of class imbalance | DONE | Tables 3, 5, 19; prevalence 5.9% handled with AUPRC, a sensitivity-fixed threshold and class-conditional conformal sets; state whether class weighting was used (from config.json) | |
| 39 | Failure analysis, confusion matrix, error examples | DONE | Confusion matrix (TP 122, FN 23, FP 16, TN 2,281 on test; script output, not in manuscript v4) and the high-confidence error audit (section 4.8.3 of the paper) | |
| 40 | Limitations | DONE | limitations_and_deviations.md (items 1 to 32 plus lettered sub-items) | |
| 41 | Implications for practice, clinical role, barriers | MANUSCRIPT | Keep within what the data show: uncertainty is a weak quality detector; a quality gate is still needed | |
| 42 | Reference to full protocol and technical detail | DONE | Registration on Zenodo; POST_REGISTRATION_CHANGES.md; RUN_ORDER.md; manuscript v4 Methods 3.1 and Code Availability (release v1.1 to be tagged) | |
| 43 | Access to software, model, data and conditions | MANUSCRIPT | Code on GitHub; data only via PhysioNet credentialed access (cannot be shared); trained weights: decide whether to release; no BRSET or mBRSET images in the paper because PhysioNet did not reply |  |
| 44 | Funding and role of funders | DONE | No external funding (author statement, 16 December 2026) |  |

## Counts by status
DONE 27, GAP 3, MANUSCRIPT 13, N/A 1. Total 44. GAP items: 18, 21, 31. Remaining CHECK items: none.

## Actions that would turn GAPs into DONE
1. Item 37: sex and age-band subgroup table (no new model runs; uses the saved Stage 4 arrays and the label file).
2. Item 39: confusion-matrix counts at the operating point.
3. Item 8, 12: write down the audit result (exclusions, missing values).
4. Item 23: send the output of `pip freeze` so the versions can be pinned.
5. Items 18, 21, 31, 33: justify in the text (not fixable by analysis); item 18 improves if the clinician review happens.
6. Item 30: run Table S2 (split sensitivity, E1.3) or state it as not done.
