# Changes after the registration (v1.0-preregistration, Zenodo DOI 10.5281/zenodo.23957486)

Nothing in the registered hypotheses, primary outcomes, split or frozen hyperparameters was changed. The items below are code additions and analysis choices
that the registration text did not fix. They are also listed as limitations in the manuscript.

## Code added or changed
- New scripts: stage3_gee.py, stage3_probe.py, stage3_multi.py, stage3_winner.py, stage3_check_multi.py, table13.py, stage4_uncertainty.py, stage4_lib.py, stage4_errors.py,
  stage4_referral.py, stage4_recal.py, stage4_conformal.py, stage4_audit.py. The older uncertainty.py and analyze.py are superseded (they used bf16 inference and omitted functional dropout).
- paper_tables.py: portrait layout option for tables.
- requirements.txt: statsmodels, python-docx and pillow added.

## Analysis choices not fixed by the registration
1. Stage 4 inference in float32; logits saved in float64; uncertainty computed from logits. MC dropout: dropout active, batch normalisation in evaluation mode, 30 passes.
2. Single-model and MC-dropout statistics are averaged over the 5 seeds inside each bootstrap replicate.
3. Error-detection and other ranked cells with fewer than 30 positives or errors are descriptive only (no confidence interval).
4. Holm families: 6 comparisons for error detection, 5 for recalibration, 2 for conformal coverage.
5. Referral policies: uncertainty only; quality gate only (average of 10 random orders); combined (low-quality first, ordered by uncertainty). Primary referral score: ensemble predictive entropy. Referral levels 0, 5, 10, 15, 20, 30%. System sensitivity is exploratory.
6. Recalibration: temperature, Platt and isotonic, global and per quality group, fitted on validation only; reference is global temperature scaling.
7. Conformal prediction: calibration on the validation split; Mondrian strata with fewer than 30 calibration images use the marginal quantile; two exploratory variants (class-conditional fallback, finite-quantile minimum); alpha grid in Figure 18 exploratory.
8. Audit: the registration specified a blind ophthalmologist review. Because no clinician was available when the analyses were run, an automated audit on the label file was added (cause categories fixed before any error was inspected; prediction cut-off 0.5; high-confidence error = confidence above 0.9). A clinician review with 24 correctly classified control images is planned if a reviewer is found and the data licence permits it. Status at the time of writing: pending.

## Open items at the time of writing
- Reply from PhysioNet on supervised on-screen review and on publishing example images (Figures 10 and 19), requested 7 November 2026.
- Clinician reviewer: not yet found.
- Table S2 (split sensitivity, E1.3): deferred.
- Plan items run after the first version of this file: group sizes with patient counts for every group (Table S7, stage4_group_sizes.py; the other tables keep images and positives in their labels and refer to Table S7 for patients); NLL in Table 19; empty-set rate and under-coverage gap in Table 20; error detection by camera (Table S5); E4.6 conformal prediction within camera and under cross-camera shift (Table S6, stage4_conformal_camera.py). E4.6 uses the Stage 2 camera-transfer models (EfficientNet-B3, RGB input, 5-seed ensembles), not the green-channel Stage 3 winner, because no single-camera winner models were trained: a deviation from the registered model.
- E4.3 (uncertainty versus synthetic severity) is run: Table S8, stage4_severity.py (GPU inference and analysis done; clean-logit check against the saved logits: median |diff| about 0.005, max 0.059, inputs verified identical, tolerance median < 0.01 and max < 0.1; winner ensemble without MC dropout, high-quality test images, same degradations as Table 11). Table S9 adds referable-DR AUROC by severity with CIs for the winner ensemble (green input); Table 11 used the four RGB models.
- Added for CLAIM 2024 (not in the registration, exploratory): confusion matrix at the operating point (Table S10) and performance by sex and age band (Table S11, stage4_subgroups.py; age bands under 40, 40 to 59, 60 and over fixed before looking at results; sex and age taken from the dataset label file; aggregate statistics only).
- Added after the registration, exploratory (EXTERNAL_VALIDATION_PRESPEC.md, written before any external result): external test of the BRSET-trained winner on mBRSET and IDRiD without retraining (stage5_external.py, Tables S12 and S13); threshold, temperature and conformal quantiles from BRSET validation only. Messidor-2 considered and not used (no ground truth). Status: script written, not yet run.
- Plan items still not run: model and data card, CLAIM 2024 and TRIPOD+AI checklists. Each will be run or listed here as not done before submission.
