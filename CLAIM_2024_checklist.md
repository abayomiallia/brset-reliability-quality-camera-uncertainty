# CLAIM 2024 checklist, working draft (7 November 2026)

Study: Retinal disease recognition with robustness and uncertainty analysis on BRSET. Pre-registration: GitHub release v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486.

How this was made. CLAIM 2024 (Tejani, Klontzas, Gatti et al., Radiology: Artificial Intelligence 2024;6(4):e240300, doi:10.1148/ryai.240300) has 44 items; two independent sources agree on the count. I could not download the official form (the publisher site blocked the download), so the item descriptions below are my short paraphrases of each item as summarised from the article, and the item numbers follow that summary. BEFORE SUBMISSION: copy the answers into the official checklist file (ryai240300_CLAIMchecklist.docx, supplement of the CLAIM 2024 article), check each item's exact wording and number there, and use the "applicable / not applicable" options the 2024 form offers.

Status: DONE = the study already contains it (evidence named). MANUSCRIPT = content exists, text to be written. CHECK = a fact must be confirmed from a file or from the dataset documentation before it is written. GAP = not done, either do it or justify it in the paper. "Where" = manuscript section, to be filled when the manuscript exists.

| # | Item (paraphrase) | Status | Evidence in this study | Where |
|---|---|---|---|---|
| 1 | Title or abstract identifies AI methodology and technology | MANUSCRIPT | Title contains "recognition"; name deep learning in title or abstract | |
| 2 | Structured abstract: design, data, split level, statistics, availability | MANUSCRIPT | Retrospective, BRSET, patient-level split, patient-level bootstrap, code released, data under PhysioNet licence | |
| 3 | Background, intended role of AI, prior work | MANUSCRIPT | | |
| 4 | Aims, objectives, hypotheses (pre-specified) | DONE | H1 to H7b and E-numbers in the registered plan; registration v1.0 on Zenodo; deviations in POST_REGISTRATION_CHANGES.md | |
| 5 | Prospective or retrospective | DONE | Retrospective analysis of a public dataset | |
| 6 | Study goal, intended use, prediction type and target | MANUSCRIPT | Primary: referable DR (ICDR >= 2, binary); secondary: multi-label findings. State that this is a research evaluation, not a deployment claim | |
| 7 | Data sources, match to target population | MANUSCRIPT | BRSET v1.0.2 (PhysioNet), 16,266 images, Brazil, Canon and Nikon cameras; single country is limitation 1 | |
| 8 | Inclusion and exclusion criteria, case selection | DONE | Stage 0 audit: 16,266 images, 8,524 patients, no duplicated identifiers or label rows, no missing ICDR or quality flags, so no image needs excluding. Confirm that the three splits sum to 16,266 (train should be 11,384) before writing "none excluded" | |
| 9 | Preprocessing steps and software | DONE | data.py: fundus crop, resize to 384 px (area interpolation), four input transforms (rgb, CLAHE on LAB lightness, green channel, Frangi vesselness); OpenCV and scikit-image | |
| 10 | Whether data subsets were selected and how | MANUSCRIPT | High-quality test subset (2,139 images) for synthetic degradation; camera-specific and size-matched training subsets (subsample.py, patient-level, per-seed); validation-only calibration sets | |
| 11 | De-identification | CHECK | Data are de-identified by the dataset providers and distributed under the PhysioNet credentialed licence; confirm wording against the BRSET data descriptor | |
| 12 | Missing data and bias | DONE | Image-only models use no tabular data. Age missing for 5,446 images (33%), used only in Table 1 and S11 (own row); other clinical columns mostly missing and not used (limitation 5b) | |
| 13 | Image acquisition protocol | CHECK | Take camera models and acquisition details from the BRSET data descriptor and cite it; the study uses camera_name only | |
| 14 | Reference standard definition | DONE | Dataset ICDR grade; referable DR = ICDR >= 2 (dr_threshold = 2; the audit script asserts it reproduces the saved labels) | |
| 15 | Justify reference standard, its errors and bias | MANUSCRIPT | Limitation 4 (dataset's own labels, no re-grading, boundary noise) | |
| 16 | Annotation source, annotator number, qualifications, training | CHECK | Not in our files: take from the BRSET data descriptor and cite | |
| 17 | How the test set was annotated | CHECK | Same labels as training, no separate annotation; confirm from the data descriptor | |
| 18 | Inter-rater and intra-rater variability | GAP | Not measured by us. A clinician review of 48 images is planned (24 high-confidence errors plus 24 controls) but pending; state this as a limitation either way (limitations 23 to 25) | |
| 19 | How data were assigned to train, tune, test; proportions | DONE | Fixed 70/15/15 multilabel-stratified patient-level split, seed 42 (data.py); test 2,442 images, validation 2,440 | |
| 20 | Level at which partitions are disjoint | DONE | Patient level (1,279 patients each in validation and test; Table S7) | |
| 21 | Intended test sample size and how determined | GAP | No a priori calculation: the test set is what the fixed split gives. Report instead the precision (CIs) and counts (145 positives, 83 patients, 13 low-quality positives; Table S7) and say there was no power calculation | |
| 22 | Model architecture in enough detail to reconstruct | MANUSCRIPT | ResNet-50, DenseNet-121, EfficientNet-B3, ViT-B/16 (timm names in config.json); winner EfficientNet-B3 with green input; single logit output, dropout 0.3, drop path 0.1 where supported (train.py defaults; confirm from config.json) | |
| 23 | Software libraries and versions | DONE | requirements.txt pinned from the frozen environment (torch 2.6.0+cu124, torchvision 0.21.0+cu124, timm 1.0.30, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, scikit-image 0.26.0, opencv-python-headless 5.0.0.93); Python 3.13.2; still to add: GPU driver version | |
| 24 | Parameter initialisation, transfer learning | DONE | timm pretrained weights (pretrained=True in build_model); record the exact weight tag from pretrained_cfg saved in each config.json | |
| 25 | Training procedure: augmentation, stopping, hyperparameters, loss | DONE | AdamW, one-cycle cosine schedule (10% warm-up), 20 epochs, binary cross-entropy (optional class weight set per frozen config), bf16 autocast for training and per-epoch validation, geometric augmentation only (flip, rotation 15, random resized crop 0.85 to 1.0); learning rates from Table S1, frozen across inputs (limitation 6) | |
| 26 | Final model selection method and metric | DONE | Checkpoint with best validation AUPRC; winner by highest mean validation AUPRC over 3 seeds (stage3_select.py); limitation 7 | |
| 27 | Ensemble components and combination | DONE | 5 seeds, mean of the 5 sigmoid probabilities; also MC dropout variants (Stage 4) | |
| 28 | Performance metrics and why | MANUSCRIPT | AUROC, AUPRC, sensitivity and specificity at the validation-fixed 90%-sensitivity threshold, ECE, Brier, NLL, coverage and set size | |
| 29 | Uncertainty measures and significance tests, software | DONE | Patient-level cluster bootstrap (2,000 replicates), paired differences, Holm within families, GEE for interactions (statsmodels); versions from pip freeze | |
| 30 | Robustness or sensitivity to assumptions | DONE | Quality and camera subgroups, cross-camera transfer, synthetic degradation (Table 11, S8, S9), 5-seed variability. Split sensitivity (Table S2, E1.3) is still deferred, so say so | |
| 31 | Explainability or interpretability | GAP | No saliency or similar method was used. State that explicitly (item can be marked not applicable only if the paper says so) | |
| 32 | Internal evaluation, consistency with training | MANUSCRIPT | Validation versus test results; training curves in run logs | |
| 33 | External testing, or justification | PLANNED | Exploratory external test of the BRSET-trained winner (inference only) on mBRSET and IDRiD, possibly Messidor-2; outside the registration; pre-specification to be written before any run. If not done: justify (limitation 1) | |
| 34 | Trial registration if applicable | N/A | Not a clinical trial; analysis plan was pre-registered (Zenodo DOI above) | |
| 35 | Numbers included and excluded, flowchart | MANUSCRIPT | Counts in Tables 1, 2 and S7; flowchart not yet drawn (images, patients, split, subsets); depends on item 8 | |
| 36 | Demographics and clinical characteristics per partition, sources of bias | DONE | Table 1 (age, sex, diabetes status, camera, quality); check the final table covers every partition | |
| 37 | Performance with uncertainty on all partitions and demographic subgroups | DONE | Quality and camera subgroups with CIs; Table S11 by sex (female 84.6% vs male 83.8% sensitivity, difference +0.9, CI -12.3 to +15.0) and age band (only 60 and over has 30 or more positives; under 40 has 2, 40 to 59 has 16, descriptive); age missing for 827 test images | |
| 38 | Accuracy with CIs, calibration, handling of class imbalance | DONE | Tables 3, 5, 19; prevalence 5.9% handled with AUPRC, a sensitivity-fixed threshold and class-conditional conformal sets; state whether class weighting was used (from config.json) | |
| 39 | Failure analysis, confusion matrix, error examples | DONE | Table S10 confusion matrix (TP 122, FN 23, FP 16, TN 2,281 on test) and the high-confidence error audit (Table 21, Figure 19) | |
| 40 | Limitations | DONE | limitations_and_deviations.md (26 items plus 3b, 17b, 22b) | |
| 41 | Implications for practice, clinical role, barriers | MANUSCRIPT | Keep within what the data show: uncertainty is a weak quality detector; a quality gate is still needed | |
| 42 | Reference to full protocol and technical detail | DONE | Registration on Zenodo; POST_REGISTRATION_CHANGES.md; RUN_ORDER.md | |
| 43 | Access to software, model, data and conditions | MANUSCRIPT | Code on GitHub; data only via PhysioNet credentialed access (cannot be shared); trained weights: decide whether to release; Figure 10 and 19 images pending the PhysioNet reply | |
| 44 | Funding and role of funders | CHECK | Fill in from the project funding statement | |

## Counts by status
DONE 16, MANUSCRIPT 13 (content exists, text to write), CHECK 8 (confirm a fact first), GAP 5 (items 18, 21, 31, 33, 37), PARTLY 1 (item 39), not applicable 1 (item 34). Total 44.

## Actions that would turn GAPs into DONE
1. Item 37: sex and age-band subgroup table (no new model runs; uses the saved Stage 4 arrays and the label file).
2. Item 39: confusion-matrix counts at the operating point.
3. Item 8, 12: write down the audit result (exclusions, missing values).
4. Item 23: send the output of `pip freeze` so the versions can be pinned.
5. Items 18, 21, 31, 33: justify in the text (not fixable by analysis); item 18 improves if the clinician review happens.
6. Item 30: run Table S2 (split sensitivity, E1.3) or state it as not done.
