# Pre-specification: exploratory external test of the BRSET-trained model (9 November 2026)

Status. Written before any external image was processed and before any model output on external data was seen. The only external information seen so far is the content of the label files (counts, column names). To be committed to the repository (and tagged) BEFORE the inference script is run. This is an addition outside the registered plan (v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486) and will be reported as exploratory, in POST_REGISTRATION_CHANGES.md and in the manuscript. Closes CLAIM 2024 item 33.

## 1. Aim
Describe how the Stage 3 winner (EfficientNet-B3, green-channel input, 5 seeds, frozen) behaves on independent datasets with a different population, device and prevalence: discrimination, operating point, calibration, conformal coverage and uncertainty. No retraining, no fine-tuning, no change of any threshold or calibrator.

## 2. Datasets (counts from the label files)
| Dataset | Source and access | Images used | Referable (ICDR >= 2) | Notes |
|---|---|---|---|---|
| mBRSET v1.0 | PhysioNet, credentialed licence; Brazil; smartphone camera (Phelcom Eyer) | 4,884 graded of 5,164 (280 images have no ICDR grade and are excluded) | 862 (17.6%) | patient column present; final_quality "no" for 292 of 5,164 images |
| IDRiD, disease grading part | CC BY 4.0; India; Kowa VX-10 alpha | 516 (413 training and 103 testing sets, all used) | 323 (62.6%) | no patient identifier; image names repeat between the two sets, so the set is part of the key |
| Messidor-2 | not used | none | none | Considered and dropped on 9 November 2026, before any external result: the owners state the dataset contains no diabetic retinopathy ground truth (874 examinations, 1,748 images), and no grade file with verified provenance and terms was obtained. Reported as not used, with this reason |
BRSET test for comparison: 2,442 images, 145 referable (5.9%).

## 3. Outcome and labels
Primary: referable DR = ICDR grade >= 2 (mBRSET final_icdr; IDRiD Retinopathy grade), the same definition as BRSET. Secondary, exploratory variant (as used in the FOCUS benchmark): referable if ICDR >= 2 or suspected macular edema (mBRSET final_edema = yes; IDRiD risk of macular edema = 2). Images without a grade are excluded and counted.

## 4. Model and processing
- Same models and input as in BRSET: five winner checkpoints, crop of the fundus, resize to 384 px, green channel replicated to three channels, same normalisation, deterministic float32 forward pass, logits stored as float64.
- Ensemble probability = mean of the five sigmoids. Operating threshold = the BRSET validation-fixed 90%-sensitivity threshold of this ensemble (0.3319), not refitted.
- Calibrators and conformal quantiles come from BRSET validation only (global temperature scaling; class-conditional split conformal at alpha 0.10 and 0.05). Nothing is fitted on external data.

## 5. Outputs (all descriptive, no hypothesis tests)
1. AUROC and AUPRC with 95% CIs.
2. Sensitivity, specificity and PPV at the fixed threshold, with the dataset prevalence shown next to PPV.
3. ECE, Brier score and NLL, uncalibrated and after the BRSET temperature scaling.
4. Class-conditional conformal coverage (overall, positives, negatives), mean set size and empty-set share at alpha 0.10 and 0.05, with the BRSET quantiles.
5. Mean ensemble entropy and error-detection AUROC for the ensemble entropy (descriptive).
6. For mBRSET, the same measures for final_quality = no versus yes (exploratory; this flag is not defined like BRSET's four quality flags).
7. A table next to the BRSET test results. Differences from BRSET are described, not tested: populations, devices and prevalence differ.
Intervals: patient-level cluster bootstrap (2,000 replicates, seed 0) for mBRSET; image-level bootstrap for IDRiD (no patient identifier, so clustering cannot be accounted for); A cell with fewer than 30 positives or fewer than 30 negatives is descriptive only (no CI).

## 6. Interpretation rules fixed in advance
- There is no success criterion and nothing is tuned after seeing results; all results are reported, including poor ones.
- Prevalence differs widely (BRSET 5.9%, mBRSET 17.6%, IDRiD 62.6%). PPV, ECE, Brier, NLL and marginal conformal quantities depend on prevalence, so they are not read as evidence of a better or worse model.
- Grading procedures, devices and image sizes differ between datasets; a difference cannot be attributed to any single cause.

## 7. Known limitations (to be copied to the limitations list)
Different grading protocols and graders; prevalence shift; IDRiD small and without patient identifiers; mBRSET quality flag not comparable with BRSET's; Messidor-2 was not used (no ground truth); one model family and one threshold; no retraining, so a shortfall may reflect domain shift or label definitions, which are not separated here.

## 8. Data governance
Only aggregate statistics are written. No mBRSET or Messidor-2 images appear in figures or are shared; mBRSET is under the PhysioNet credentialed licence and its data use agreement. IDRiD is CC BY 4.0 (attribution required). Messidor-2 was not used.

## 9. Order of work
1. Commit this file. 2. Run inference and analysis once (stage5_external.py, not yet written). 3. Report all results.
