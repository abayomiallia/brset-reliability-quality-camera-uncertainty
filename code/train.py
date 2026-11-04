"""train.py - one run = one (task, arch, preprocessing, seed). Same split, augmentation and budget for all.

python train.py --arch resnet50 --prep rgb --seed 0
python train.py --arch vit_base_patch16_224.augreg_in21k_ft_in1k --prep rgb --seed 0 --lr 5e-5
"""
from __future__ import annotations
import argparse, contextlib, json, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

import metrics as M
from data import Cfg, attach_split, load_labels, make_ds, select_findings
from subsample import match_subsample

try:
    import mlflow
except ImportError:
    mlflow = None


def build_model(arch, K, size, drop=0.3, drop_path=0.1, pretrained=True):
    kw = dict(pretrained=pretrained, num_classes=K, drop_rate=drop)
    if "vit" in arch or "deit" in arch:
        kw["img_size"] = size                       # pos-embeddings are interpolated on load
    try:
        return timm.create_model(arch, drop_path_rate=drop_path, **kw)
    except TypeError:                               # e.g. DenseNet has no stochastic depth
        return timm.create_model(arch, **kw)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, dl, dev, amp=True):
    """amp=True: bf16 autocast (fast; used for the per-epoch validation score that picks the checkpoint).
    amp=False: full float32 forward pass (used for the FINAL saved predictions): bf16 outputs are rounded to
    ~3 significant digits, which leaves only a few hundred distinct logits and creates many artificial ties."""
    model.eval()
    L, Y, R = [], [], []
    for x, y, r in dl:
        with (torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()):
            L.append(model(x.to(dev, non_blocking=True)).float().cpu())
        Y.append(y); R.append(r)
    # float64 logits: sigmoid of float32 logits above ~17 rounds to exactly 1.0 and creates artificial ties
    return torch.cat(L).numpy().astype(np.float64), torch.cat(Y).numpy(), torch.cat(R).numpy()


def val_score(y, logits):
    p = M.sigmoid(logits)
    s = [average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(s))                         # (macro) AUPRC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="dr", choices=["dr", "multi"])
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--prep", default="rgb", choices=["rgb", "clahe", "green", "vessel"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--dr_threshold", type=int, default=2)
    ap.add_argument("--train_cam", default="all", help="all, Canon or Nikon: train and select the checkpoint on this camera only (E2.5). "
                    "Validation and test predictions are still saved for ALL images; thresholds use the source-camera validation images only.")
    ap.add_argument("--match_to", default="none", help="E2.5 size-matched control: with --train_cam Canon --match_to Nikon, the Canon training and "
                    "validation sets are replaced by a random patient-level subsample (different for every --seed) with about the same number of images and positives as the Nikon sets.")
    ap.add_argument("--split_seed", type=int, default=42)   # 42 = the main split; others are for E1.3 only
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--pos_weight", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--root", default=Cfg.root)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()

    set_seed(a.seed)
    dev = "cuda"
    cfg = Cfg(root=a.root, size=a.size, dr_threshold=a.dr_threshold, split_seed=a.split_seed)
    df = attach_split(load_labels(cfg), cfg)
    df["camera_name"] = df.camera_name.astype(str).str.strip().str.replace("NIKON", "Nikon", regex=False)
    src = None
    if a.train_cam != "all":
        def resolve(name):
            h = sorted(c for c in set(df.camera_name) if c.lower().startswith(name.lower()))
            assert len(h) == 1, f"camera {name} must match exactly one of {sorted(set(df.camera_name))}"
            return h[0]
        hit = resolve(a.train_cam)
        a.train_cam = hit.split()[0]                      # "Canon CR" -> "Canon", "Nikon NF5050" -> "Nikon" (used in the run name)
        src = (df.camera_name == hit).values
        if a.match_to != "none":
            ref_name = resolve(a.match_to); assert ref_name != hit, "--match_to must be the other camera"
            a.match_to = ref_name.split()[0]
            ref = (df.camera_name == ref_name).values
            m_tr, i_tr = match_subsample(df, src, ref, "train", np.random.default_rng([a.seed, 1]))
            m_va, i_va = match_subsample(df, src, ref, "val", np.random.default_rng([a.seed, 2]))
            src = m_tr | m_va                               # rows of the subsample (train and val); the camera test images are never used for training
            matched_info = [i_tr, i_va]
            print("size-matched subsample:", matched_info)
    elif a.match_to != "none":
        raise SystemExit("--match_to needs --train_cam")
    label_cols = ["y_dr"] if a.task == "dr" else select_findings(df, cfg)
    K = len(label_cols)

    model = build_model(a.arch, K, a.size, a.drop, a.drop_path).to(dev)
    dc = timm.data.resolve_data_config({}, model=model)
    mk = lambda split, mask=None: make_ds(df, cfg, split, label_cols, a.prep, dc["mean"], dc["std"], mask)
    ds = {"train": mk("train", src), "val": mk("val"), "test": mk("test")}
    ds["val_src"] = mk("val", src)                      # checkpoint selection (== val when training on all cameras)
    print({k: len(v) for k, v in ds.items()}, "training camera:", a.train_cam)
    tr_dl = DataLoader(ds["train"], a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                       pin_memory=True, persistent_workers=a.workers > 0)
    ev_dl = {s: DataLoader(ds[s], 64, shuffle=False, num_workers=a.workers) for s in ("val", "val_src", "test")}

    # default settings (referable DR, split 42) keep the old names; anything else gets a suffix
    suffix = ("" if a.dr_threshold == 2 else f"_dr{a.dr_threshold}") + \
             ("" if a.split_seed == 42 else f"_split{a.split_seed}") + \
             ("" if a.train_cam == "all" else f"_train{a.train_cam}") + \
             ("" if a.match_to == "none" else f"Match{a.match_to}")
    name = f"{a.task}_{a.arch.split('.')[0]}_{a.prep}{suffix}_s{a.seed}"
    run_dir = Path(a.out) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfgd = dict(vars(a), label_cols=label_cols, timm=timm.__version__, torch=torch.__version__,
                split_file=cfg.split_file, pretrained_cfg=str(getattr(model, "pretrained_cfg", {})))
    json.dump(cfgd, open(run_dir / "config.json", "w"), indent=2)
    if a.match_to != "none":
        json.dump(matched_info, open(run_dir / "matched_subsample.json", "w"), indent=2)
    if mlflow:
        mlflow.set_tracking_uri(os.environ.get("BRSET_MLFLOW", "file:./mlruns")); mlflow.set_experiment(f"brset_{a.task}")
        mlflow.start_run(run_name=name); mlflow.log_params({k: v for k, v in vars(a).items()})
        mlflow.log_artifact(cfg.split_file); mlflow.log_artifact(str(run_dir / "config.json"))

    pw = None
    if a.pos_weight:
        yt = ds["train"].y
        pw = ((len(yt) - yt.sum(0)) / yt.sum(0).clamp(min=1)).to(dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr_dl),
                                                pct_start=0.1, anneal_strategy="cos")
    best, t0 = -1.0, time.time()
    for ep in range(a.epochs):
        model.train()
        for x, y, _ in tr_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            loss = loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        lv, yv, _ = predict(model, ev_dl["val_src"], dev)
        s = val_score(yv, lv)
        print(f"ep {ep:02d} loss {loss.item():.4f} val_auprc {s:.4f} ({time.time() - t0:.0f}s)")
        if mlflow:
            mlflow.log_metrics({"train_loss": loss.item(), "val_auprc": s}, step=ep)
        if s > best:
            best = s; torch.save(model.state_dict(), run_dir / "best.pt")

    model.load_state_dict(torch.load(run_dir / "best.pt"))
    thr = {}
    for split in ("val", "test"):
        lg, y, rows = predict(model, ev_dl[split], dev, amp=False)   # final predictions in float32
        meta = df.loc[rows, ["image_id", "patient_id", "camera_id", "camera_name", "low_quality",
                             "lq_focus", "lq_illum", "lq_field", "lq_artifact"]].reset_index(drop=True)
        for k in range(K):
            meta[f"y_{k}"] = y[:, k]; meta[f"logit_{k}"] = lg[:, k]
        meta.to_csv(run_dir / f"preds_{split}.csv", index=False)
        if split == "val":
            ks = np.ones(len(rows), bool) if src is None else src[rows]      # thresholds from source-camera validation images only
            thr = {"sens90": M.thr_at_sensitivity(y[ks, 0], M.sigmoid(lg[ks, 0]), 0.90),
                   "youden": M.thr_youden(y[ks, 0], M.sigmoid(lg[ks, 0])),
                   "T": M.fit_temperature(lg[ks, 0], y[ks, 0])}
            json.dump(thr, open(run_dir / "thr.json", "w"))
        else:
            res = M.binary_summary(y[:, 0], M.sigmoid(lg[:, 0]), thr["sens90"])
            print("TEST", {k: round(float(v), 4) for k, v in res.items()})
            if mlflow:
                mlflow.log_metrics({f"test_{k}": float(v) for k, v in res.items()})
    if mlflow:
        [mlflow.log_artifact(str(f)) for f in run_dir.iterdir() if f.suffix != ".pt"]  # checkpoints stay out of MLflow
        mlflow.end_run()


if __name__ == "__main__":
    main()
