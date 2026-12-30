# Data description for the Methods (data collection sub-section), working draft, updated 30 December 2026

Source tags: [audit] = Stage 0 audit output (e01_summary.txt); [S7] = Table S7 output; [run] = a script output pasted in the project; [derived] = arithmetic from tagged numbers, to be confirmed against Tables 1 and 2; [source] = dataset page or paper, read on 7 to 9 November 2026; CHECK = not in our files, take from the dataset descriptor and cite.

## Table and figure numbers

Numbers in this document are the internal numbers used while the analyses were run. The paper (manuscript v4, 30 December 2026) renumbers them. Main tables: 1 to Table 6, 3 to Table 7, 5 to Table 8, 9 to Table 9, 12 to Table 10, 16 to Table 11, 18 to Table 12, 20 (compact) to Table 13, 22 to Table 14. Supplementary tables: 4 to S1, 6 to S2, 8 to S3, 10 to S4, 13 (GEE) to S5, 17 to S6, 19 to S7. Figures: 3 to Figure 2, 8 to Figure 3, 16 to Figure 4, 17 to Figure 5, 18 to Figure 6, 4 to S1, 6 to S2, 14 to S3. Internal Tables 2, 7, 11, 14, 15 and 21 and the internal supplementary Tables S1 to S13 of the study plan that are not listed here (group sizes S7, severity S8 and S9, confusion matrix S10, sex and age S11, external S12 and S13, camera error detection S5, camera conformal S6) are not in the paper; they exist as outputs in the repository scripts. The full mapping is at the end of RUN_ORDER.md.

## 1. Development data: BRSET (Brazilian Multilabel Ophthalmological Dataset)
- Version and access: PhysioNet, credentialed access (CITI training and data use agreement), version 1.0.2 (published 27 July 2026), PhysioNet Credentialed Health Data License 1.5.0; the data cannot be shared. Citation: Nakayama LF, Goncalves M, Zago Ribeiro L, Santos H, Ferraz D, Malerbi F, Celi LA, Regatieri C (2026). A Brazilian Multilabel Ophthalmological Dataset (BRSET) (version 1.0.2). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/mysn-8b26. The page also asks to cite the original paper: Nakayama LF et al., BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos, PLOS Digit Health 2024;3(7):e0000454, doi:10.1371/journal.pdig.0000454. [source, PhysioNet page read 16 December 2026; the paper citation is taken from that page and not checked against the paper]
- Collection: three ophthalmology centres in Sao Paulo, Brazil (not named on the page); patients evaluated from 2010 to 2020 (exact months not stated); Nikon NF505 and Canon CR-2 retinal cameras; photographs taken by previously trained non-medical professionals under pharmacological mydriasis; one macula-centred paired exam per patient according to the page (our audit found 33 patient-eye combinations with two images); images exported as JPEG without preprocessing. [source]
- Inclusion and exclusion by the dataset providers: fovea-centred, 45 degree, optic-disc-centred images showing both temporal vascular arcades and at least one disc diameter of retina nasal to the disc were included; fluorescein angiogram photographs, non-retinal images and duplicate images were excluded. [source]
- De-identification and ethics: file identifiers, patient name, exam date and headers removed and every image reviewed for remaining sensitive data; approved by the UNIFESP institutional review board (CAAE 33842220.7.0000.5505) with individual consent waived. [source]
- Not provided: race or ethnicity (the page says future releases may add it); the page states a single nationality (Brazilian), an unbalanced disease distribution and some low-quality images as limitations. [source]
- Content: 16,266 fundus images, 8,524 patients, no duplicated image identifiers or label rows. [audit]
- Cameras: Canon and Nikon (camera_name in the label file); 10 patients were imaged with both cameras (4 train, 4 test, 2 validation). Camera is a proxy for centre; the label file has no centre column. [audit]
- Eyes: right 8,103 and left 8,163 images (exam_eye 1 and 2); 33 patient-eye combinations have more than one image (maximum 2). [audit]
- Age: 5 to 97 years; missing for 5,446 images (33%); age differs between images for 8 patients, sex for 19 patients. Comorbidities, diabetes duration and insulin are mostly missing and unused. [audit]
- Reference standard: ICDR grade 0 to 4 (0: 15,183; 1: 158; 2: 451; 3: 78; 4: 396). Referable DR = ICDR >= 2 (925 images, 5.7%) [derived]. Labels: one retinal specialist ophthalmologist labelled all images, using criteria set by the research group; the page gives no further qualifications, no second reader and no inter-rater agreement. [source]
- Label consistency: the DR finding flag disagrees with ICDR > 0 for 15 images; the diabetes field is unreliable (395 images with ICDR > 0 recorded as no diabetes). Referable DR is defined from ICDR only. [audit]
- Quality flags: four dataset flags (focus, illumination, image field, artifacts); satisfactory = value 1 (focus 1: 15,723, 2: 541, 0: 2; illumination 1: 16,182, 2: 84; image field 1: 14,865, 2: 1,401; artifacts 1: 16,209, 2: 57). Low quality = any flag other than 1 (this includes the 2 images with focus code 0). [audit, run]
- Other findings: multi-label finding flags exist; the referable-DR task is primary and the multi-label task secondary.
- Near-duplicates: no identical images; 58 pairs with correlation >= 0.90 (12 link different patients in different splits, none >= 0.95). [audit]
- Exclusions: none needed (no missing ICDR, quality or finding values). Train + validation + test = 16,266 images and 8,524 patients (Table 6 of manuscript v4). [audit]

## 2. Split (fixed before the experiments, seed 42)
- Patient-level multilabel-stratified split, 70/15/15, so no patient appears in two splits. [data.py, S7]
- Test: 2,442 images, 1,279 patients, 145 referable (5.9%) from 83 patients. [S7]
- Validation: 2,440 images, 1,279 patients, 141 referable from 84 patients. [S7]
- Train: 11,384 images, 5,966 patients, 639 referable (5.6%). [Table 6 of manuscript v4]
- Quality (test): high 2,139 images (1,212 patients, 132 referable), low 303 (249 patients, 13 referable). Validation: high 2,130 (128 referable), low 310 (13 referable). [S7]
- Camera (test): Canon 1,597 images (832 patients, 83 referable), Nikon 845 (451 patients, 62 referable). Validation: Canon 1,586 (83 referable), Nikon 854 (58 referable). [S7]
- Camera by quality (test): Canon high 1,445 (80 referable), Canon low 152 (3), Nikon high 694 (52), Nikon low 151 (10). Validation: Canon low 140 (1), Nikon low 170 (12). Low-quality referable images are mostly Nikon. [S7]
- Sex (test): female 1,537 images (800 patients, 65 referable), male 905 (481, 80); age missing for 827 test images. [run]

## 3. Subsets used in experiments
- Input transforms (Stage 3): rgb, CLAHE on LAB lightness, green channel, Frangi vesselness; all after fundus crop and resize to 384 px (area interpolation). [data.py]
- Camera-transfer experiments (Stage 2): training on Canon only, Nikon only or pooled, with size-matched subsets; counts CHECK from stage2_camera_counts output.
- Synthetic degradation (Stage 2 and E4.3): the 2,139 high-quality test images; blur (sigma 1, 2, 3, 5, 8), illumination (gamma with vignette, 5 levels), noise (sigma 5 to 40); degradations applied to the cached 384 px RGB image. [stage2_degrade.py]
- Stage 4: validation set for thresholds, recalibration and conformal quantiles; test set for all reported results; high-confidence error audit of 24 errors (15 false negatives, 9 false positives) plus 24 matched controls for a planned clinician review. [run]

## 4. External data (exploratory; EXTERNAL_VALIDATION_PRESPEC.md, committed 9 November 2026, commit 998abbb)
- mBRSET v1.0 (PhysioNet, credentialed; Credentialed Health Data License 1.5.0): 5,164 images from 1,291 patients with diabetes; Phelcom Eyer handheld smartphone camera (Samsung Galaxy S10), 1600 x 1600 pixels, 45 degrees; images taken by non-medical personnel under pharmacological mydriasis; ICDR 0 to 4 by two retina and vitreous ophthalmologists with a third senior specialist adjudicating disagreements; artifact and final quality flags (94.3% sufficient quality). [source] Used here: 4,884 graded images from 1,287 patients (280 without ICDR excluded); referable 862 (17.6%); 895 with the macular-edema variant; quality flag no for 292 of 5,164 images, of which 267 are among the 280 ungraded images and only 25 among the 4,884 graded images (1 referable). [run, derived]
- IDRiD, disease grading part (CC BY 4.0): 516 images (413 training set, 103 testing set), Kowa VX-10 alpha camera, 50 degrees, 4288 x 2848 pixels, eye clinic in Nanded, Maharashtra, India; International Clinical DR Scale and macular edema risk grades by "medical experts" (graders not named on the page). [source] Used here: all 516; referable 323 (62.6%); no patient identifier; ICDR counts 0: 168, 1: 25, 2: 168, 3: 93, 4: 62; the macular-edema variant gives the same 323. [run]
- Messidor-2: considered and not used. The owners state it has 874 examinations (1,748 images: 529 examinations from Messidor-Original, PNG; 345 from Messidor-Extension, Brest University Hospital, Topcon TRC NW6, 45 degrees, JPG) and contains no diabetic retinopathy ground truth; third-party annotations exist but are independent of the dataset. [source]

## 5. To confirm before the paper is written
1. BRSET descriptor facts and citation: done on 16 December 2026 from the PhysioNet page (collection dates are given as 2010 to 2020 only; centre names, age distribution and image resolution are not on the page).
2. Done (30 December 2026): train counts agree with Table 6 of manuscript v4.
3. Camera-transfer subset counts.
4. Data availability statement (BRSET and mBRSET under PhysioNet licences; IDRiD CC BY 4.0). Funding: no external funding (author statement, 16 December 2026).
