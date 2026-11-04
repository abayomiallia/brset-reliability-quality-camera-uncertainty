"""repredict.py - regenerate the FINAL validation/test predictions of finished runs in full float32.

Why: runs trained before this change saved logits from a bf16 forward pass (only a few hundred distinct
values for 2,442 images, so many artificial ties). No retraining: the saved best.pt is reused.

For every run folder that has best.pt and config.json:
  preds_val.csv, preds_test.csv, thr.json  -> rewritten from a float32 forward pass (binary DR and multi-label runs;
  for multi-label runs thr.json refers to label 0 = diabetic_retinopathy, as in train.py)
  preds_val_bf16.csv, preds_test_bf16.csv, thr_bf16.json -> the old files, kept as backups
A run that already has preds_test_bf16.csv is skipped, so the script can be stopped and restarted.
Use --only multi_ to process only the multi-label runs. A comparison table (old vs new) is written to <runs>/stage1_repredict_comparison.csv.

Run as a separate process (Windows DataLoader workers):
    !"{sys.executable}" repredict.py --runs C:/brset_runs
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader

import metrics as M
from data import Cfg, attach_split, load_labels, make_ds
from train import build_model, predict

META = ["image_id", "patient_id", "camera_id", "camera_name", "low_quality",
        "lq_focus", "lq_illum", "lq_field", "lq_artifact"]


def summarise(run_dir, suffix=""):
    te = pd.read_csv(run_dir / f"preds_test{suffix}.csv")
    thr = json.load(open(run_dir / f"thr{suffix}.json"))
    r = M.binary_summary(te["y_0"].values, M.sigmoid(te["logit_0"].values), thr["sens90"])
    return r, int(te["logit_0"].nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--root", default=Cfg.root)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="process only run folders whose name contains this text")
    a = ap.parse_args()
    dev = "cuda"
    rows_out = []
    dfs = {}                                                 # cache of label tables per (size, dr_threshold, split_seed)

    for run_dir in sorted(Path(a.runs).iterdir()):
        if not (run_dir / "best.pt").exists() or not (run_dir / "config.json").exists():
            continue
        if a.only and a.only not in run_dir.name:
            continue
        c = json.load(open(run_dir / "config.json"))
        if not (run_dir / "preds_test_bf16.csv").exists():   # not yet re-predicted
            key = (c["size"], c["dr_threshold"], c.get("split_seed", 42))
            if key not in dfs:
                cfg = Cfg(root=a.root, size=key[0], dr_threshold=key[1], split_seed=key[2])
                dfs[key] = (cfg, attach_split(load_labels(cfg), cfg))
            cfg, df = dfs[key]
            labels = c["label_cols"]
            model = build_model(c["arch"], len(labels), cfg.size, c["drop"], c["drop_path"], pretrained=False).to(dev)
            model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
            dc = timm.data.resolve_data_config({}, model=model)
            new = {}
            for split in ("val", "test"):
                dl = DataLoader(make_ds(df, cfg, split, labels, c["prep"], dc["mean"], dc["std"]), 64,
                                shuffle=False, num_workers=a.workers)
                lg, y, rows = predict(model, dl, dev, amp=False)
                meta = df.loc[rows, META].reset_index(drop=True)
                for k in range(len(labels)):
                    meta[f"y_{k}"] = y[:, k]
                    meta[f"logit_{k}"] = lg[:, k]
                new[split] = (meta, lg, y)
            # back up the old files, then write the new ones
            for f in ("preds_val", "preds_test"):
                shutil.copy2(run_dir / f"{f}.csv", run_dir / f"{f}_bf16.csv")
            shutil.copy2(run_dir / "thr.json", run_dir / "thr_bf16.json")
            lg, y = new["val"][1], new["val"][2]
            p = M.sigmoid(lg[:, 0])
            thr = {"sens90": M.thr_at_sensitivity(y[:, 0], p, 0.90),
                   "youden": M.thr_youden(y[:, 0], p),
                   "T": M.fit_temperature(lg[:, 0], y[:, 0])}
            json.dump(thr, open(run_dir / "thr.json", "w"))
            for split in ("val", "test"):
                new[split][0].to_csv(run_dir / f"preds_{split}.csv", index=False)
            del model
            torch.cuda.empty_cache()
        old, n_old = summarise(run_dir, "_bf16")
        cur, n_new = summarise(run_dir, "")
        rows_out.append({"run": run_dir.name, "distinct_logits_old": n_old, "distinct_logits_new": n_new,
                         **{f"{k}_old": float(old[k]) for k in ("auroc", "auprc", "sens", "spec", "ece")},
                         **{f"{k}_new": float(cur[k]) for k in ("auroc", "auprc", "sens", "spec", "ece")}})
        r = rows_out[-1]
        print(f"{run_dir.name}: distinct logits {n_old}->{n_new} | AUROC {r['auroc_old']:.4f}->{r['auroc_new']:.4f} "
              f"| AUPRC {r['auprc_old']:.4f}->{r['auprc_new']:.4f} | sens {r['sens_old']:.3f}->{r['sens_new']:.3f}",
              flush=True)

    out = Path(a.runs) / "stage1_repredict_comparison.csv"
    pd.DataFrame(rows_out).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
