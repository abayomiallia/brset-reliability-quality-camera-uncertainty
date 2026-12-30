# Run order (Stages 3 and 4) and where each table and figure comes from

Commands are written for a Jupyter cell on Windows, as used for the study. Put `import sys` in its own cell first, then run each command in its own cell
(straight quotes). Folders: runs `C:/brset_runs`, Stage 2 and 3 outputs `C:/brset_runs/stage2`, Stage 4 outputs `C:/brset_runs/stage4`, cache `C:/brset_cache`.
Set `BRSET_ROOT`, `BRSET_LABELS`, `BRSET_IMGDIR` and `BRSET_CACHE` as in README_windows.md. Earlier stages (0 to 2): the commands are in the docstring at the top of each script. Which script produces which table or figure (taken from the script text):

| Script | Produces |
|---|---|
| `stage0_audit.py`, `stage0_tables.py` | Stage 0 data audit; Tables 1 and 2, Figures 1 and 2 |
| `table3.py`, `table4.py`, `figures_stage1.py` | Tables 3 and 4, Figures 3 to 5 (Stage 1 baselines) |
| `stage2_quality.py` | Tables 5 to 7, Figures 6 and 7 |
| `stage2_camera.py` | Tables 8 to 10, Figure 9 |
| `stage2_degrade.py`, `stage2_table11_paper.py` | Table 11, Figure 8 |
| `table12.py` | Table 12 and Table S3 (Figure 11 comes from `stage3_analyze.py`) |

## Stage 3: preprocessing (needs a GPU for training)
| Step | Command | Produces |
|---|---|---|
| Train all inputs, DR task | `run_stage3.py --runs C:/brset_runs` | runs for 4 inputs x architectures x seeds |
| Health check | `stage3_check.py --runs C:/brset_runs --out C:/brset_runs/stage2` | check of runs |
| Main analysis | `stage3_analyze.py --runs C:/brset_runs --out C:/brset_runs/stage2` | Tables 12 and related, Figure 11 |
| Example figure | `stage3_figure10.py --out C:/brset_runs/stage2` | Figure 10 |
| Interaction tests (GEE) | `stage3_gee.py --runs C:/brset_runs --out C:/brset_runs/stage2` | Table 13 (then `table13.py`) |
| Camera probe | `stage3_probe.py --runs C:/brset_runs --out C:/brset_runs/stage2` | Table 14, Figure 12 |
| Multi-label | `run_stage3.py --runs C:/brset_runs --task multi`, `stage3_check_multi.py`, then `stage3_multi.py --runs C:/brset_runs --out C:/brset_runs/stage2` | Figure 13, Tables 15 and S4 |
| Winner | `stage3_winner.py --runs C:/brset_runs --out C:/brset_runs/stage2` | stage3_winner.json (rule: highest mean validation AUPRC over seeds 0 to 2); prints the command for the missing seeds |

## Stage 4: uncertainty and guarantees
| Step | Command | Produces |
|---|---|---|
| Predictions with uncertainty (GPU, about 50 min) | `stage4_uncertainty.py --runs C:/brset_runs --out C:/brset_runs/stage4` | unc_val.npz, unc_test.npz, unc_check.csv |
| Error detection, quality | `stage4_errors.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Tables 16 and 17, Figures 14 and 15 |
| Referral policies | `stage4_referral.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Table 18, Figure 16 |
| Recalibration | `stage4_recal.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Table 19, Figure 17 |
| Conformal prediction | `stage4_conformal.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Table 20, Figure 18 |
| Audit | `stage4_audit.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4/audit` | Table 21, Figure 19, review form and key |
| Error detection by camera | `stage4_errors_camera.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Table S5 |
| Conformal, camera shift (no GPU) | `stage4_conformal_camera.py --runs C:/brset_runs --out C:/brset_runs/stage4` | Table S6 (uses the Stage 2 camera-transfer runs) |
| Uncertainty vs synthetic severity (GPU, resumable) | `stage4_severity.py --runs C:/brset_runs --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4/severity` (add `--analysis_only` to redo the analysis) | Table S8, Table S9 (referable-DR AUROC by severity), severity figure; needs the BRSET_* environment variables |
| Confusion matrix and sex/age subgroups (no GPU) | `stage4_subgroups.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Table S10 (confusion matrix), Table S11 (sex and age band); needs BRSET_ROOT and BRSET_LABELS |
| External test, exploratory (GPU, resumable) | `stage5_external.py --mbrset_dir ... --idrid_dir ... --out C:/brset_runs/stage5 --check_only` first, then without `--check_only` and with `--runs C:/brset_runs --stage4 C:/brset_runs/stage4` | Table S12 (mBRSET, IDRiD, BRSET test), Table S13 (mBRSET quality flag); follows EXTERNAL_VALIDATION_PRESPEC.md, commit that first |
| Group sizes (no GPU) | `stage4_group_sizes.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4` | Table S7 (images, patients, positives per group) |

The analysis scripts after `stage4_uncertainty.py` need no GPU and read only the saved logits. They accept `--n_boot 50` for a quick test and `--tables_only` to redraw from saved csv files.
Bootstrap: patient-level cluster bootstrap, 2,000 replicates, seed 0.

## Data licence
BRSET is distributed by PhysioNet under the Credentialed Health Data License. This repository contains no images, no identifiers of images beyond what the analysis needs for the audit key,
and no label files. `audit_review_key.csv`, `audit_review_form.csv` and `stage4_figure19_key.csv` list image identifiers: check the licence before publishing them.

## Mapping to the table and figure numbers of the paper (manuscript v4)
The scripts and the tables above use the internal numbering from the study plan (Tables 1 to 22, Figures 1 to 19). The paper renumbers them. Tables were matched by comparing the numbers in the internal-numbering manuscript with manuscript v4 (all numbers agree, apart from rounding of standard deviations and ECE from four to three decimals in Tables 7 and 8). Figures were matched by comparing the embedded image files, except where marked.

| Paper (v4) | Internal number | Script |
|---|---|---|
| Table 6 (dataset characteristics) | Table 1 | `stage0_tables.py` |
| Table 3 (synthetic degradation parameters) | grid in `stage2_degrade.py` (no separate table) | `stage2_degrade.py` |
| Table 7 (baseline performance) | Table 3 | `table3.py` |
| Supplementary Table S1 (per-finding, multi-label) | Table 4 | `table4.py` |
| Table 8 (performance by native image quality) | Table 5 | `stage2_quality.py` |
| Supplementary Table S2 (raw and adjusted gaps) | Table 6 | `stage2_quality.py` |
| Supplementary Table S3 (within-camera, single-camera vs pooled) | Table 8 | `stage2_camera.py` |
| Table 9 (cross-camera transfer, including size-matched control) | Table 9 | `stage2_camera.py`, `run_e25.py` |
| Supplementary Table S4 (prior-shift and residual calibration change) | Table 10 | `stage2_camera.py` |
| Table 10 (input preprocessing by quality and camera) | Table 12 | `table12.py`, `stage3_analyze.py` |
| Supplementary Table S5 (GEE interaction tests) | Table 13 (GEE) | `stage3_gee.py`, `table13.py` |
| Table 11 (uncertainty methods, error detection) | Table 16 | `stage4_errors.py` |
| Supplementary Table S6 (uncertainty by quality group) | Table 17 | `stage4_errors.py` |
| Table 12 (referral policies) | Table 18 | `stage4_referral.py` |
| Supplementary Table S7 (recalibration) | Table 19 | `stage4_recal.py` |
| Table 13 (conformal coverage, set size, 90% target) | Table 20, compact version | `stage4_conformal.py` (cells file), `table13_conformal.py` |
| Table 14 (external test) | Table 22 | `stage5_external.py` |
| Section 4.8.3 (high-confidence errors, text only) | Table 21 | `stage4_audit.py` |
| Figure 1 (study design) | redrawn for the paper, not produced by the scripts | n/a |
| Figure 2 (ROC and precision-recall) | Figure 3 | `figures_stage1.py` |
| Figure 3 (dose-response under degradation) | Figure 8 | `stage2_degrade.py` |
| Figure 4 (referral workload and retained performance) | Figure 16 | `stage4_referral.py` |
| Figure 5 (reliability before and after recalibration) | Figure 17 | `stage4_recal.py` |
| Figure 6 (conformal coverage, observed vs nominal) | Figure 18 | `stage4_conformal.py` |
| Supplementary Figure S1 (forest plot of paired AUROC differences) | Figure 4 | `figures_stage1.py` |
| Supplementary Figure S2 (reliability diagrams by quality) | Figure 6 | `stage2_quality.py` |
| Supplementary Figure S3 (uncertainty distributions, correct vs wrong) | Figure 14 | `stage4_errors.py` |

Not in the paper: internal Table 7 (per quality flag), Table 11 (synthetic degradation summary; shown as Figure 3), Table 14 (camera predictability), Table 15 (per-finding by input), the study-plan Tables S5 to S13, and the figures that show BRSET images (internal Figures 10 and 19), which are not published because of the data licence. Other internal figures (2, 5, 7, 9 to 13, 15) are also not in the paper.
