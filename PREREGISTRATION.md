# Pre-registration: reliability of fine-tuned deep learning models for retinal disease recognition on BRSET

**Study:** image quality, camera type, preprocessing, uncertainty and conformal guarantees on the BRSET dataset
**Author:** Adebayo Adewumi Abayomi-Alli, Vilnius Gediminas Technical University, Lithuania. ORCID: 0000-0002-3875-1606
**Registered:** 4 November 2026 (date of the tagged release)   **Version:** v1.0
**Status at registration:** Stages 0 to 2 and the multi-label baseline (E1.2) are complete. Stage 3 (preprocessing) and Stage 4 (uncertainty, recalibration, conformal prediction) have not been started. Section 7 lists exactly what was already analysed, so that confirmatory and exploratory analyses can be told apart.

## 1. Aim and research questions

To determine how image quality, camera type and input preprocessing jointly shape the discrimination, calibration and uncertainty of fine-tuned convolutional and transformer models for retinal disease recognition on BRSET, and whether uncertainty-aware selective prediction and group-conditional conformal prediction make these models safer to deploy when image quality and acquisition conditions vary.

- RQ1. Do transformer and CNN families differ in discrimination and calibration beyond seed-to-seed variation?
- RQ2. How much do discrimination and calibration degrade on low-quality images, and does confidence fall as accuracy does?
- RQ3. Do native quality gaps agree with the dose-response under controlled synthetic degradation?
- RQ4. How well do models transfer between the two cameras, and how much of the calibration change is explained by prevalence?
- RQ5. Do CLAHE, green-channel and vessel-enhanced inputs change accuracy, calibration or camera predictability, and do these effects depend on quality, camera and architecture?
- RQ6. Which uncertainty measure best detects errors and low-quality images, and does a quality gate combined with uncertainty improve referral?
- RQ7. Do global recalibration and marginal conformal prediction leave low-quality images under-calibrated or under-covered, and do per-group recalibration and Mondrian conformal prediction fix this?

## 2. Data, split and models

- **Data:** BRSET, 16,266 colour fundus photographs from 8,524 patients, two cameras (Canon CR and Nikon NF5050 in the labels file). Access under the PhysioNet data use agreement.
- **Split:** one fixed patient-level 70/15/15 split (random seed 42), iteratively stratified on the findings, DR, any-low-quality and camera (`data.py`, `make_split`). No patient appears in more than one split. Images: 11,384 train, 2,440 validation, 2,442 test (1,279 test patients; test cameras: 1,597 Canon, 845 Nikon). The split file is `splits/split_seed42.csv` (not published; its SHA-256 is in `CHECKSUMS.txt`).
- **Primary task:** referable diabetic retinopathy (ICDR grade 2 or higher). Secondary: the dataset's binary diabetic retinopathy label and multi-label findings with at least 100 positive training images (nine findings: diabetic retinopathy, macular edema, scar, AMD, hypertensive retinopathy, drusen, myopic fundus, increased cup-to-disc ratio, other).
- **Quality:** four native flags (focus, illumination, image field, artifacts). Satisfactory = value 1. Low quality = any flag not satisfactory; each flag is also analysed separately.
- **Architectures (timm, ImageNet-pretrained):** ResNet-50, DenseNet-121, EfficientNet-B3, ViT-B/16 (augreg in21k, fine-tuned in1k).
- **Training (identical for all architectures):** 384 px input; 20 epochs; batch size 32; AdamW, weight decay 0.01, one-cycle cosine schedule with 10% warm-up; dropout 0.3, stochastic depth 0.1; binary cross-entropy without class weights; geometric augmentation only (horizontal flip, rotation up to 15 degrees, random resized crop with scale 0.85 to 1.0); bf16 autocast for training; the checkpoint with the best validation AUPRC (macro AUPRC for the multi-label task) is kept; final predictions are made in float32.
- **Learning rates:** a three-value grid (5e-5, 1e-4, 2e-4) was searched on seed 0 only (Table S1). Frozen rates: ResNet-50 1e-4, DenseNet-121 1e-4, EfficientNet-B3 2e-4, ViT-B/16 5e-5. All later stages reuse these rates. The multi-label task has no separate search.
- **Seeds:** 5 seeds (0 to 4) per architecture and task for Stages 1 and 2 and for the ensemble in Stage 4; 3 seeds per cell in Stage 3.

## 3. Hypotheses and primary tests

| ID | RQ | Prediction | Primary test |
|---|---|---|---|
| H1 | RQ1 | No architecture family is consistently better; between-family differences are comparable to seed spread. | Paired patient-level bootstrap of AUROC and AUPRC differences, Holm-corrected. |
| H2 | RQ2 | Sensitivity and AUROC are lower on low-quality images, and mean confidence falls by less than accuracy (positive overconfidence gap). | Low-minus-high gap with paired patient-level bootstrap CI; reliability diagrams. |
| H3 | RQ3 | Synthetic severity produces monotone loss of AUROC and rising ECE; the native low-quality gap lies inside the synthetic range. | Dose-response slope per degradation type; native gap versus interpolated synthetic gap. |
| H4 | RQ4 | Cross-camera AUROC drops more than within-camera; most of the ECE change disappears after prevalence adjustment. | Cross-camera versus within-camera AUROC difference; ECE before and after prior-shift correction. |
| H5a | RQ5 | CLAHE is architecture-dependent and may worsen calibration or certainty; it is less helpful on low-quality images. | Transform x quality interaction (GEE); change in ECE and AUROC per architecture. |
| H5b | RQ5 | CLAHE lowers camera predictability from penultimate features. | Primary: small-sample linear-probe camera AUROC (100 training images per camera) per transform, paired patient-level bootstrap difference from RGB. Secondary: the same with the full training set. |
| H5c | RQ5 | Green-channel input helps haemorrhage-driven findings and hurts colour-dependent findings (exudates, drusen). | Transform x finding per-label AUROC differences. |
| H5d | RQ5 | Vessel-enhanced input is worst on low-quality images and on non-vascular findings. | Transform x quality interaction; per-finding AUROC. |
| H6a | RQ6 | Ensemble epistemic uncertainty beats single-model entropy for error detection and for low-quality detection. | Error-detection AUROC and AURC with patient-level CI. |
| H6b | RQ6 | A quality gate plus uncertainty retains higher sensitivity than uncertainty alone at equal referral rate. | Retained sensitivity at fixed referral fractions. |
| H7a | RQ7 | Global temperature scaling leaves low-quality images under-calibrated; per-group Platt or isotonic scaling reduces group ECE. | Group ECE and Brier before and after recalibration. |
| H7b | RQ7 | Marginal conformal sets under-cover positives and low-quality images; Mondrian sets restore nominal coverage per group. | Coverage by group and class at alpha = 0.05 and 0.10. |

H5c refers to findings such as exudates; the multi-label task contains only the nine findings listed in Section 2, so H5c will be tested on those: haemorrhage-driven findings are not available as a label with enough training positives (hemorrhage has 67 training positives, below the threshold of 100). Drusen is the colour-dependent finding in this test.

## 4. Definitions fixed before analysis

- **Operating point:** the threshold on the validation set that gives 90% sensitivity (screening), fixed separately for each trained model (each seed). Youden threshold is secondary.
- **Calibration:** positive-class ECE with 10 equal-mass bins is primary; ECE with 10 equal-width bins is reported for comparability with FOCUS; Brier score is reported.
- **Overconfidence gap:** mean confidence (maximum of p and 1 - p) minus accuracy at the validation-fixed threshold.
- **Error:** misclassification at the validation-fixed threshold.
- **Camera transfer (E2.5):** single-camera models trained and checkpoint-selected on one camera only; thresholds and temperatures from that camera's validation images; prior-shift correction adds logit(target prevalence) minus logit(source training prevalence), with target prevalence from the target camera's train and validation labels (never test labels); the alternative correction refits only the intercept on the target camera's validation images. A size-matched control trains on a random patient-level subsample of Canon images matched to the Nikon training set in images and positives.
- **Synthetic degradation (E2.4):** blur, illumination and additive noise at five fixed severities, applied to the high-quality test images; grid fixed before the analysis.

## 5. Statistical analysis

- Every confidence interval is a patient-level cluster bootstrap (2,000 replicates; the same patient resample for all models in a comparison). Metrics are computed per seed and averaged over seeds within each replicate; the 95% CI is the percentile interval. Seed spread (SD over seeds) is reported separately.
- Differences between models, groups or transforms use paired resampling; p-values come from the bootstrap distribution of the difference, Holm-corrected within each family of comparisons (for example the 6 model pairs for one metric).
- Strata with fewer than 30 positives are descriptive only: no formal test and no CI for ranked metrics (AUROC, AUPRC, sensitivity). n_img, n_pat and n_pos are reported for every cell.
- CIs for exploratory analyses are not adjusted for multiplicity and are labelled as such.
- Interaction tests (Stage 3): logistic GEE on per-image correctness at the validation-fixed threshold, patient as cluster, terms transform, quality, camera and their two-way interactions, one model per architecture. Working correlation: exchangeable. Holm correction is applied within each family, defined as the transform x quality terms and, separately, the transform x camera terms of one architecture.

## 6. Stage-specific confirmatory plans (not yet started)

**Stage 3, preprocessing (H5a to H5d).**
- Architectures: the best CNN by mean validation AUPRC over the 5 Stage 1 seeds, and ViT-B/16.
- Transforms: original RGB; CLAHE (clip limit 2.0, 8 x 8 tiles on LAB lightness); green channel replicated to 3 channels; Frangi vesselness (sigmas 1, 2, 3) on CLAHE-enhanced green with the field-of-view border masked.
- 3 seeds per architecture and transform; same hyperparameters, split, augmentation and budget as RGB (the RGB cells reuse Stage 1 seeds 0 to 2).
- Outputs: change in AUROC and ECE relative to RGB with paired patient-level CIs, by quality group and camera; GEE interaction tests; camera-probe AUROC per transform; multi-label transform x finding analysis; effect on ECE and mean confidence.
- Camera predictability (H5b): an L2 logistic-regression probe on the standardised penultimate features (Nikon versus Canon), scored on the test split. Primary probe: trained on 100 randomly drawn train images per camera (5 draws, regularisation C = 1). Secondary probe: trained on all train images, C chosen on the validation split by log-loss from the grid 0.001, 0.01, 0.1, 1, 10. Each transform is compared with RGB by a paired patient-level bootstrap of the AUROC difference (same test patient resample), averaged over seeds, with the Stage 1 RGB seeds 0 to 2 as reference. The RGB baseline (E2.6) was analysed before any Stage 3 result existed.

**Stage 4, uncertainty and guarantees (H6a, H6b, H7a, H7b).**
- Model: the Stage 3 winner, defined as the (architecture, transform) pair with the highest mean validation AUPRC over its 3 Stage 3 seeds on the primary referable-DR task, with no margin rule. The winning configuration is then trained with 5 seeds (seeds 0 to 4; seeds not already trained in Stage 1 or Stage 3 are added) for the ensemble. Dropout 0.3 plus stochastic depth; 30 MC passes; BatchNorm in eval mode.
- Uncertainty measures: predictive entropy, MC dropout, deep ensemble, ensemble plus MC; mutual information for the epistemic part.
- Referral levels 0, 5, 10, 15, 20 and 30%; policies: uncertainty only, quality gate only, combined.
- Recalibration: temperature, Platt and isotonic, each global and per quality group, fitted on the validation split only.
- Conformal prediction: alpha = 0.05 and 0.10; calibration set is the validation split; marginal, class-conditional and Mondrian (quality x class) sets; fall back to marginal quantiles for strata with too few calibration samples, and report this.
- High-confidence error audit: confidence above 0.9 and wrong; blind review by an ophthalmologist with a cause taxonomy fixed beforehand.

## 7. What had been analysed before this registration

Disclosed so that the status of each hypothesis is clear. All of the following were run on the held-out test set of the fixed split.

- **E1.1, E1.2 (H1):** four architectures x 5 seeds for referable DR and for the nine-finding multi-label task, with patient-level CIs and paired Holm-corrected differences.
- **E2.1, E2.2, E2.3 (H2):** metrics by quality group and by flag, confidence analysis, and reweighted gaps adjusted for camera mix and prevalence.
- **E2.4 (H3):** synthetic degradation dose-response, including a per-seed diagnostic.
- **E2.5 (H4):** camera transfer with 40 single-camera runs, the prior-shift and intercept-refit decomposition, and the 20-run size-matched control.
- **E2.6 (baseline for H5b):** the camera probe was run on the RGB models (4 architectures x 5 seeds) and on the ImageNet-pretrained backbones before Stage 3 started. Probe AUROC with the full training set was 0.984 to 0.989 for every model, i.e. close to the ceiling, so it cannot separate the models; the small-sample probe (100 images per camera) gave 0.964 to 0.969 for fine-tuned ResNet-50, EfficientNet-B3 and ViT-B/16, 0.983 for DenseNet-121, and 0.982 to 0.984 for the pretrained backbones. Because of this ceiling, the small-sample probe was designated the primary probe for H5b after seeing these RGB results and before any Stage 3 result existed. These results are the RGB reference for H5b and are not themselves a test of H5b.
- Therefore H1 to H4 are tested on data whose results were seen before registration; they are registered as pre-specified analyses, not as blind confirmatory tests. H5 to H7 are untouched.

## 8. Deviations from the original plan so far

1. The validation-fixed threshold is set per seed, not once per architecture.
2. The size-matched control for camera transfer (E2.5) was added after the first camera-transfer results were seen.
3. The multi-label baseline (E1.2) uses the Stage 1 learning rates without its own search.
4. The learning-rate search used seed 0 only and three values; the selected rate is at the edge of the grid for EfficientNet-B3 and ViT-B/16.
5. Camera is a proxy for centre: the labels file has no centre column.
6. No 512 px resolution sensitivity run and no frozen-encoder linear probe (E1.4) had been performed at registration; if either is run later it will be reported as exploratory.

## 9. Analyses planned but not yet done

- E1.3 split sensitivity on two extra split seeds (Table S2).
- Stage 3 and Stage 4 in full (Section 6).
- The 512 px resolution sensitivity run and the optional frozen-encoder probe E1.4 (see Section 8).

## 10. Deposit contents and integrity

`PREREGISTRATION.md` (this file), `CHECKSUMS.txt` (SHA-256 of the split file and of the analysis code at registration), and the analysis code (`code/`). The split file itself (`splits/split_seed42.csv`) is not published, because it contains BRSET patient identifiers; only its SHA-256 checksum is published, which allows anyone with legitimate access to BRSET to verify that the split is unchanged.
