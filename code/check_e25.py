"""check_e25.py - quick progress and sanity check of the E2.5 runs (CPU only, safe to run while training goes on).
Lists every finished single-camera run (and the pooled Stage 1 run of the same seed) with test AUROC on the Canon and Nikon
test images and the number of test rows.

    python check_e25.py --runs C:/brset_runs
"""
import argparse, glob, os
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); a = ap.parse_args()
rows = []
for d in sorted(glob.glob(os.path.join(a.runs, "dr_*_rgb_train*_s*")) + glob.glob(os.path.join(a.runs, "dr_*_rgb_s[0-9]"))):
    f = os.path.join(d, "preds_test.csv")
    if not os.path.exists(f):
        continue
    t = pd.read_csv(f); cam = t.camera_name.astype(str).str.split().str[0].str.capitalize()
    r = {"run": os.path.basename(d), "n_test": len(t)}
    for c in ("Canon", "Nikon"):
        m = cam == c
        r[f"auroc_{c}"] = round(roc_auc_score(t.y_0[m], t.logit_0[m]), 3)
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
