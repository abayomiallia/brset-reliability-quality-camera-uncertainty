# Model and data card: referable diabetic retinopathy classifier on BRSET (research use only)

Working draft, 10 November 2026, updated 30 December 2026. Every number below comes from a project file or a pasted script output; items marked CHECK are not in our files and must be confirmed before the card is published. Registration: GitHub release v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486 (repository brset-reliability-quality-camera-uncertainty).

## Table and figure numbers

Numbers in this document are the internal numbers used while the analyses were run. The paper (manuscript v4, 30 December 2026) renumbers them. Main tables: 1 to Table 6, 3 to Table 7, 5 to Table 8, 9 to Table 9, 12 to Table 10, 16 to Table 11, 18 to Table 12, 20 (compact) to Table 13, 22 to Table 14. Supplementary tables: 4 to S1, 6 to S2, 8 to S3, 10 to S4, 13 (GEE) to S5, 17 to S6, 19 to S7. Figures: 3 to Figure 2, 8 to Figure 3, 16 to Figure 4, 17 to Figure 5, 18 to Figure 6, 4 to S1, 6 to S2, 14 to S3. Internal Tables 2, 7, 11, 14, 15 and 21 and the internal supplementary Tables S1 to S13 of the study plan that are not listed here (group sizes S7, severity S8 and S9, confusion matrix S10, sex and age S11, external S12 and S13, camera error detection S5, camera conformal S6) are not in the paper; they exist as outputs in the repository scripts. The full mapping is at the end of RUN_ORDER.md.

## Part A. Model card

### A1. Model details
- Name: Stage 3 winner, EfficientNet-B3 with green-channel input, 5-seed ensemble.
- Task: binary classification of referable diabetic retinopathy (DR), defined as ICDR grade 2 or higher, from one colour fundus photograph.
- Architecture: timm `efficientnet_b3`, ImageNet-pretrained, one output logit, dropout 0.3, stochastic depth 0.1. The exact pretrained tag is stored in each run's saved configuration.
- Input: fundus crop (pixels above grey level 10 define the field of view), padded to a square, resized to 384 x 384 px with area interpolation, green channel only, replicated to 3 channels.
- Training (identical for all architectures and inputs): 20 epochs, batch size 32, AdamW with weight decay 0.01, one-cycle cosine schedule with 10% warm-up, binary cross-entropy without class weights, gradient clipping at norm 1.0, learning rate by architecture (ResNet-50 1e-4, DenseNet-121 1e-4, EfficientNet-B3 2e-4, ViT-B/16 5e-5; frozen after a three-value search on seed 0, see Methods 3.2 of the paper), bf16 autocast for training, geometric augmentation only (horizontal flip, rotation up to 15 degrees, random resized crop with scale 0.85 to 1.0). The checkpoint with the best validation AUPRC is kept; final predictions are made in float32.
- Ensemble: five independently trained models (seeds 0 to 4); the ensemble probability is the mean of the five sigmoid outputs.
- Selection: registered rule, highest mean validation AUPRC over seeds 0 to 2 among four architectures and four input transforms (0.9015, SD 0.0053). Seeds 3 and 4 were trained afterwards with the frozen settings.
- Decision rule: ensemble probability at or above 0.3319, the threshold fixed on the BRSET validation set for 90% sensitivity.
- Optional post-processing, both fitted on BRSET validation only: temperature scaling (T = 2.697, applied to the ensemble logit) and class-conditional split conformal prediction.
- Software: Python 3.13.2, pinned in requirements.txt and requirements_frozen.txt; NVIDIA driver 566.26 with CUDA 12.7 as reported by `nvidia-smi` (PyTorch built for CUDA 12.4, see requirements.txt). Hardware: Windows laptop with an RTX 4090.
- Model weights: not released. Whether weights trained on BRSET may be shared under the PhysioNet licence is not verified (CHECK before any release).

### A2. Intended use
- Intended: research on the reliability of retinal image classifiers (image quality, camera type, uncertainty and calibration).
- Not intended: clinical decision making, screening, triage or any use with patients. The model has not been prospectively validated, is not a medical device, and its operating point did not transfer to two external datasets (A6).

### A3. Training and evaluation data
See Part B. Training uses the BRSET training split (11,384 images, 5,966 patients, 639 referable; confirmed against Table 6 of manuscript v4). Thresholds, temperature and conformal quantiles use the validation split (2,440 images, 141 referable). All reported BRSET results use the held-out test split (2,442 images, 1,279 patients, 145 referable, 5.9%).

### A4. Performance on the BRSET test split (ensemble; 95% patient-level cluster-bootstrap CIs, 2,000 replicates)
- AUROC 0.984 (0.971, 0.994); AUPRC 0.907 (0.855, 0.947).
- At the validation-fixed threshold: sensitivity 84.1% (76.8, 90.8; 122 of 145), specificity 99.3% (98.9, 99.7), PPV 88.4% (81.0, 94.3). The 90% sensitivity target was not reproduced in point estimate.
- By camera: sensitivity Canon 79.5% (69.4, 89.0), Nikon 90.3% (80.3, 98.0); not tested formally. By quality: low-quality images 9 of 13 positives (descriptive). By sex: no detectable difference, wide intervals (female minus male +0.9 points, CI -12.3 to +15.0).
- Calibration: ECE 0.64% (0.19, 1.24) raw, 0.45% (0.22, 1.04) after temperature scaling; NLL x100 8.57 to 5.47.
- Conformal prediction (class-conditional, BRSET calibration): coverage 90.0% at alpha 0.10 and 94.8% at alpha 0.05; 9.0% and 0.7% of sets are empty, and sets almost never contain both classes because the ensemble is very confident.

### A5. Robustness and uncertainty findings (BRSET test)
- Uncertainty did not track image quality: the uncertainty-based detector of native low quality had AUROC 0.535 (0.499, 0.571). Ensembling gave no error-detection gain over a single model.
- Error detection by ensemble entropy: AUROC 0.928 (0.882, 0.967).
- Synthetic degradation of the 2,139 high-quality test images (Table S8, S9): blur makes predictions confidently negative (referable-DR AUROC 0.986 clean, 0.714 at blur severity 5); noise reduces AUROC to 0.651 at severity 1 while entropy rises; illumination changes little. Uncertainty therefore does not signal blur-type degradation.
- Camera shift (Stage 2 and Table S6, RGB EfficientNet-B3 models, not the winner): coverage calibrated on the source camera falls below target on the other camera; calibrating on the target camera restores it.

### A6. External test (exploratory, no retraining, Table 22 and Tables S12 to S13)
- mBRSET (4,884 images, 1,287 patients, 17.6% referable): AUROC 0.909 (0.891, 0.926); sensitivity 57.2% (52.3, 62.0) and specificity 98.6% at the BRSET threshold; conformal coverage 58.6% at alpha 0.10 with 38.7% empty sets.
- IDRiD (516 images, 62.6% referable): AUROC 0.951 (0.933, 0.965); sensitivity 90.7% (87.3, 93.6) and specificity 77.7% (71.6, 83.7); conformal coverage 76.7% at alpha 0.10 (referable 92.9%, non-referable 49.7%).
- Interpretation: ranking transfers reasonably, the operating threshold, calibration and conformal guarantee do not. Causes (device, image appearance, grading protocol, prevalence) are confounded and were not separated.

### A7. Limitations
Full list in limitations_and_deviations.md (items 1 to 32). The main ones: one dataset from one country with two camera types; one fixed split; 13 low-quality positives (10 Nikon); ICDR labels without independent re-grading; the validation split reused for threshold, temperature and conformal calibration; sensitivity below the 90% target on the test split; no clinician review of high-confidence errors (the images could not be shown to clinicians under the data use agreement and PhysioNet did not reply, so the registered expert audit was replaced by an automated audit); labels from a single retinal specialist, so annotator variability is unknown; external results exploratory and confounded by prevalence and grading.

### A8. Ethical and fairness considerations
Sex subgroup results show no detectable difference but with wide intervals; age is missing for 33% of images, so age subgroups are descriptive; BRSET does not provide race or ethnicity and covers one nationality (Brazilian), so no fairness claim can be made by ethnicity. No performance claim is made for populations outside the Brazilian BRSET cohort.

## Part B. Data card

### B1. BRSET (development data)
- Source and access: Brazilian Multilabel Ophthalmological Dataset, PhysioNet, credentialed access, version 1.0.2, PhysioNet Credentialed Health Data License. Data cannot be shared; only aggregate results are published.
- Size: 16,266 fundus images from 8,524 patients, no duplicated identifiers or label rows (Stage 0 audit).
- Collection: three ophthalmology centres in Sao Paulo (not named), patients evaluated 2010 to 2020, Nikon NF505 and Canon CR-2 cameras, photographs by previously trained non-medical staff under pharmacological mydriasis, JPEG without preprocessing. 10 patients have images from both cameras. Camera is used as a proxy for centre because the label file has no centre column.
- Provider inclusion and exclusion: fovea-centred 45 degree images with both temporal arcades visible; fluorescein angiograms, non-retinal and duplicate images excluded.
- Ethics and de-identification: UNIFESP institutional review board approval (CAAE 33842220.7.0000.5505), individual consent waived; identifiers, names, exam dates and headers removed.
- Citation: Nakayama et al. 2026, BRSET version 1.0.2, PhysioNet, https://doi.org/10.13026/mysn-8b26 (RRID:SCR_007345); original paper PLOS Digit Health 2024;3(7):e0000454.
- Eyes: right 8,103, left 8,163 images.
- Age 5 to 97 years, missing for 5,446 images (33%); sex and age conflict between images for 19 and 8 patients. Comorbidity, diabetes duration and insulin fields are mostly missing and unused; the diabetes field is unreliable (395 images with ICDR > 0 recorded as no diabetes).
- Reference standard: ICDR grade 0 to 4 (0: 15,183; 1: 158; 2: 451; 3: 78; 4: 396); referable DR = ICDR >= 2 (925 images, 5.7%). The DR flag disagrees with ICDR > 0 for 15 images; referable DR is defined from ICDR only. Labels from one retinal specialist ophthalmologist using criteria set by the research group; no second reader or agreement statistic is reported by the dataset.
- Quality flags: focus, illumination, image field, artifacts; satisfactory = 1; low quality = any flag other than 1.
- Near-duplicates: none identical; 58 pairs with correlation >= 0.90, of which 12 link different patients in different splits (none >= 0.95).
- Split: fixed patient-level multilabel-stratified 70/15/15 split, seed 42, only the split-file checksum is published.
  - Test: 2,442 images, 1,279 patients, 145 referable from 83 patients; high quality 2,139 (132 referable), low quality 303 (13 referable); Canon 1,597 (83), Nikon 845 (62).
  - Validation: 2,440 images, 1,279 patients, 141 referable from 84 patients; high quality 2,130 (128), low quality 310 (13); Canon 1,586 (83), Nikon 854 (58).
  - Low-quality positives are mostly Nikon (10 of 13 in test, 12 of 13 in validation).
- Exclusions: none (no missing ICDR, quality or finding values). Train + validation + test = 11,384 + 2,440 + 2,442 = 16,266 images and 5,966 + 1,279 + 1,279 = 8,524 patients (Table 6 of manuscript v4).

### B2. External data (exploratory)
- mBRSET v1.0 (PhysioNet, Credentialed Health Data License 1.5.0 and its own data use agreement): 5,164 images from 1,291 patients with diabetes; handheld smartphone fundus camera (Phelcom Eyer), 1600 x 1600 px, 45 degrees; ICDR by two ophthalmologists with a third adjudicating. Used: 4,884 graded images (280 without ICDR excluded), 1,287 patients, 862 referable (17.6%). The 280 excluded images include 267 of the 292 flagged as insufficient quality.
- IDRiD, disease grading part (CC BY 4.0): 516 images, Kowa VX-10 alpha camera, 50 degrees, 4288 x 2848 px, eye clinic in Nanded, India; ICDR by medical experts (not named on the dataset page). Used: all 516, 323 referable (62.6%), no patient identifier.
- Messidor-2: considered and not used (no DR ground truth in its release).
- Pre-specification: EXTERNAL_VALIDATION_PRESPEC.md, commit 998abbb, 9 November 2026, before any external result.

### B3. Preprocessing and subsets
Input transforms compared in Stage 3: RGB, CLAHE on LAB lightness, green channel, Frangi vesselness (all after the same crop and 384 px resize). Synthetic degradations (blur sigma 1 to 8, illumination gamma with vignette, noise sigma 5 to 40) applied to the cached 384 px RGB image of the 2,139 high-quality test images. Camera-transfer experiments train on Canon only, Nikon only or pooled data with size-matched subsets (counts CHECK).

### B4. Licence and sharing
BRSET and mBRSET images, label files and image-identifier files (audit_review_key.csv, stage4_figure19_key.csv) are not released. PhysioNet did not reply to the request of 7 November 2026, so no BRSET or mBRSET images are published (the example images and the error gallery, internal Figures 10 and 19, are not in the paper); IDRiD may be redistributed under CC BY 4.0 with attribution.

## Part C. Items to confirm
1. Done (30 December 2026): train counts and totals agree with Table 6 of manuscript v4.
2. Camera-transfer subset counts (stage2_camera_counts output).
3. Whether model weights may be shared under the PhysioNet licence (currently not released).
4. Funding: no external funding (author statement). Conflicts: none declared. Ethics: author states that no university ethics approval is needed because no human subjects were directly involved; the BRSET approval above is cited.
5. mBRSET collection dates, centres and ethics statement, and IDRiD dates, from their dataset pages.
