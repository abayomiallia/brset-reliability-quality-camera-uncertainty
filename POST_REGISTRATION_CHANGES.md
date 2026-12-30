# Changes after the registration (v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486)

Nothing in the registered hypotheses, primary outcomes, split or frozen hyperparameters was changed. The items below are code additions and analysis choices
that the registration text did not fix. They are also listed as limitations in the manuscript.

## Code added or changed
- New or changed scripts since the registration (all in code/): stage3_analyze.py, stage3_check.py, stage3_check_multi.py, stage3_figure10.py, stage3_gee.py, stage3_multi.py, stage3_probe.py, stage3_select.py, stage3_winner.py, table12.py, table13.py (GEE interaction table), stage4_uncertainty.py, stage4_lib.py, stage4_errors.py, stage4_errors_camera.py, stage4_referral.py, stage4_recal.py, stage4_conformal.py, stage4_conformal_camera.py, stage4_group_sizes.py, stage4_severity.py, stage4_subgroups.py, stage4_audit.py, stage5_external.py. The older uncertainty.py and analyze.py are superseded (they used bf16 inference and omitted functional dropout).
- paper_tables.py: portrait layout option for tables.
- requirements.txt: statsmodels, python-docx and pillow added.
- 29 December 2026: table13_conformal.py (compact conformal table at the 90% target, built from stage4_table20_cells.csv). In the manuscript this table is Table 13 and the GEE interaction table is renumbered; table numbers in scripts and file names are not changed.

## Analysis choices not fixed by the registration
1. Stage 4 inference in float32; logits saved in float64; uncertainty computed from logits. MC dropout: dropout active, batch normalisation in evaluation mode, 30 passes.
2. Single-model and MC-dropout statistics are averaged over the 5 seeds inside each bootstrap replicate.
3. Error-detection and other ranked cells with fewer than 30 positives or errors are descriptive only (no confidence interval).
4. Holm families: 6 comparisons for error detection, 5 for recalibration, 2 for conformal coverage.
5. Referral policies: uncertainty only; quality gate only (average of 10 random orders); combined (low-quality first, ordered by uncertainty). Primary referral score: ensemble predictive entropy. Referral levels 0, 5, 10, 15, 20, 30%. System sensitivity is exploratory.
6. Recalibration: temperature, Platt and isotonic, global and per quality group, fitted on validation only; reference is global temperature scaling.
7. Conformal prediction: calibration on the validation split; Mondrian strata with fewer than 30 calibration images use the marginal quantile; two exploratory variants (class-conditional fallback, finite-quantile minimum); alpha grid in Figure 18 exploratory.
8. Audit: the registration specified a blind ophthalmologist review. Because the images could not be shown to clinicians under the data use agreement, an automated audit on the label file was added (cause categories fixed before any error was inspected; prediction cut-off 0.5; high-confidence error = confidence above 0.9). A clinician review with 24 correctly classified control images was then planned; it will not be done (see deviation D7). Status: closed, not done.

8b. Learning rates (added 29 December 2026). The registration states the three-value grid (5e-5, 1e-4, 2e-4), the seed-0 search and the frozen rates. For ResNet-50 and DenseNet-121 the frozen rate (1e-4) was not the rate with the highest seed-0 validation AUPRC (2e-4: +0.0048 and +0.0072; for DenseNet-121 also 5e-5: +0.0017). No record (code, registration, study plan, logs) states the criterion for retaining 1e-4, and none is reconstructed here. The rates were frozen before test evaluation (registration of 4 November 2026). Values: Methods 3.2 of the paper (grid values in the text).
9. Camera names: the registration uses the spelling of the labels file; the manuscript uses the dataset descriptor names (Canon CR-2, Nikon NF505). No analysis is affected.

## Deviation table (the paper lists the main deviations in Methods 3.1 and refers to this file)
Status: R = registered in section 8 of the registration, P = post-registration, E = exploratory addition. All dates are 2026.

| ID | Deviation or addition | Type | Decided | Effect on registered hypotheses |
|---|---|---|---|---|
| D1 | Validation-fixed threshold set per seed, not once per architecture | R | before registration | none |
| D2 | Size-matched control for camera transfer (E2.5) added after first camera-transfer results | R | before registration | none (added control) |
| D3 | Multi-label baseline (E1.2) uses Stage 1 learning rates, no own search | R | before registration | none |
| D4 | Learning-rate search on seed 0 only, three values; selected rate at grid edge for EfficientNet-B3 and ViT-B/16 | R | before registration | none |
| D4b | For ResNet-50 and DenseNet-121 the frozen 1e-4 was not the best seed-0 validation AUPRC; criterion not recorded | P (disclosed 29 Dec) | frozen at registration | none known; unequal tuning of the architectures cannot be excluded |
| D5 | Camera used as proxy for centre (no centre column) | R | before registration | limits RQ4 interpretation |
| D6 | No 512 px sensitivity run, no frozen-encoder probe (E1.4); split sensitivity (E1.3, Table S2) deferred | R, P | not run | none |
| D7 | Blind ophthalmologist review replaced by automated audit on label file, then planned 48-image review, finally not done (16 Dec) | P | 16 Dec | audit describes where errors occur, not their clinical cause |
| D8 | Conformal: Mondrian strata with fewer than 30 calibration images use the marginal quantile; two exploratory variants | P | timing not recorded (CHECK) | low-quality positive stratum (13 images) always falls back |
| D9 | E4.6 conformal within camera uses Stage 2 camera-transfer models (EfficientNet-B3, RGB), not the green-channel winner | P | timing not recorded (CHECK) | registered model not used for E4.6 |
| D10 | Stage 4 inference in float32, MC dropout with BatchNorm in eval mode, 30 passes; seed statistics averaged inside bootstrap | P | timing not recorded (CHECK) | none |
| D11 | Descriptive-only rule for cells with fewer than 30 positives or errors; Holm families fixed (6, 5, 2) | P | timing not recorded (CHECK) | none |
| D12 | Referral policies and levels, primary score (entropy), system sensitivity exploratory | P | timing not recorded (CHECK) | none |
| D13 | Sex and age-band subgroups (Table S11), confusion matrix (Table S10) added for CLAIM 2024 | E | after registration | none (exploratory) |
| D14 | External test on mBRSET and IDRiD without retraining (EXTERNAL_VALIDATION_PRESPEC.md written before external results; commit 998abbb) | E | before external results | none (exploratory) |
| D15 | Figures 10 and 19 (BRSET images) not published because of the data licence and no PhysioNet reply to the request of 7 Nov; both are absent from manuscript v4 | P | 16 Dec | none |
| D16 | mBRSET quality-flag table (S13) not reported (25 graded images, 1 referable) | E | 10 Nov | none |

Disclosure in the registration itself (section 7): H1 to H4 were tested on results seen before registration (pre-specified, not blind); H5 to H7 were untouched.

## Closed items
- Clinician review: not done (16 December); reason: BRSET images could not be shown to clinicians under the PhysioNet data use agreement and PhysioNet did not reply.
- Reply from PhysioNet on supervised on-screen review and publishing example images: none received; treated as not permitted (16 December).
- Stage 4 tables and Table S5 to S11: run; E4.3 clean-logit check passed (median |diff| about 0.004, max 0.059; tolerance median < 0.01, max < 0.1).
- External test: run on 10 November 2026 (Tables S12 and S13); S13 not reported.
- Model and data card, CLAIM 2024 and TRIPOD+AI checklists: drafted; descriptor facts, funding (none), conflicts (none), GPU driver (566.26, CUDA 12.7) added 16 December. They remain working drafts until the submission.
- 29 December 2026: registration identifiers confirmed by the author: Zenodo record https://zenodo.org/records/23957486 (DOI 10.5281/zenodo.23957486) and https://github.com/abayomiallia/brset-reliability-quality-camera-uncertainty.

## Still open
- Table S2 (split sensitivity, E1.3): deferred, not run.
- 512 px run and frozen-encoder probe (E1.4): not run; if run, exploratory.
- Optional sensitivity analysis excluding the 12 cross-split near-duplicate pairs: not run.
- Methods 3.1 of the paper lists sex and age subgroups, the confusion matrix and the camera-specific conformal analysis among the deviations, but v4 reports none of their results: either add the results or shorten the sentence.
- Ethics statement: manuscript v4 has none; add one.
- RETFound extension: decision pending; if adopted it will be added here as a post-registration exploratory addition.
- Release v1.1: commit this file, the newer Stage 4 and 5 scripts and the updated notes (no label files, images, audit key files or C:/brset_runs outputs); tag v1.1; new Zenodo version.
