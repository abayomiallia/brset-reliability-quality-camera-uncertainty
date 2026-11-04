"""probe_camera.py - E2.6 / E3.4: how well can the CAMERA be predicted from the penultimate features of a trained model?

For every run: load best.pt, extract the penultimate (pooled, pre-classifier) features of ALL images without augmentation
(cached in <out>/feats/<run>.npz as float16), fit an L2 logistic regression predicting camera (Nikon vs Canon) on the
TRAIN-split images (features standardised on train; C chosen on the validation split by log-loss from a fixed grid), and score the
TEST split. The probe is fixed; uncertainty is a patient-level cluster bootstrap over test patients (2,000 replicates, same
resample for every run); each replicate averages the 5 seeds of an architecture. Lower camera AUROC = more camera-invariant features.

Two probes per run:
  full   : trained on all train images
  small  : trained on --small_n images per camera (random, --draws repeats, C = 1) so that the result does not sit at the AUROC ceiling
Reference rows: the ImageNet-pretrained backbone of each architecture WITHOUT fine-tuning (--pretrained), the "no task training" baseline.

Camera is read from the labels file (camera_name, normalised); camera is a proxy for centre and also differs in resolution and field of view.

    !"{sys.executable}" probe_camera.py --runs C:/brset_runs --out C:/brset_runs/stage2 --pretrained
Stage 3 (per transform, e.g. clahe):  --prep clahe --pattern "dr_{tag}_{prep}_s{seed}" --archs resnet50 vit_base_patch16_224 --seeds 0 1 2 --tag e36_clahe
Writes <out>/<tag>_runs.csv (one row per run), <out>/<tag>_summary.csv and prints the summary.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

TAGS = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121", "EfficientNet-B3": "efficientnet_b3", "ViT-B/16": "vit_base_patch16_224"}
FULL = {"resnet50": "resnet50", "densenet121": "densenet121", "efficientnet_b3": "efficientnet_b3",
        "vit_base_patch16_224": "vit_base_patch16_224.augreg_in21k_ft_in1k"}
C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def auc(y, s):
    P = int(y.sum()); N = len(y) - P
    return np.nan if P == 0 or N == 0 else (rankdata(s)[y == 1].sum() - P * (P + 1) / 2) / (P * N)


# ------------------------------------------------------------------ probe (numpy / sklearn only)
def fit_probe(Xtr, ytr, Xva, yva, C=None):
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xva)
    if C is None:
        best = None
        for c in C_GRID:
            m = LogisticRegression(C=c, max_iter=3000).fit(A, ytr)
            ll = log_loss(yva, m.predict_proba(B)[:, 1], labels=[0, 1])
            if best is None or ll < best[0]:
                best = (ll, c)
        C = best[1]
    return sc, LogisticRegression(C=C, max_iter=3000).fit(A, ytr), C


def probe_scores(F, cam, split, small_n, draws, seed):
    """returns {'full': score vector on test rows, 'small': [score vectors]}, test row index, chosen C"""
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    X = F.astype(np.float32)
    sc, m, C = fit_probe(X[tr], cam[tr], X[va], cam[va])
    out = {"full": m.decision_function(sc.transform(X[te])), "small": []}
    rng = np.random.default_rng(seed)
    for d in range(draws):
        pick = np.concatenate([rng.choice(tr[cam[tr] == k], small_n, replace=False) for k in (0, 1)])
        sc2, m2, _ = fit_probe(X[pick], cam[pick], X[va], cam[va], C=1.0)
        out["small"].append(m2.decision_function(sc2.transform(X[te])))
    return out, te, C


# ------------------------------------------------------------------ feature extraction (needs torch + the project code)
def extract(arch_full, ckpt, df, cfg, prep, workers):
    import timm, torch
    from torch.utils.data import DataLoader
    from data import FundusDS
    from train import build_model
    dev = "cuda"
    model = build_model(arch_full, 1, cfg.size, pretrained=ckpt is None).to(dev)
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.reset_classifier(0)                                    # forward() now returns the pooled penultimate features
    model.eval()
    dc = timm.data.resolve_data_config({}, model=model)
    ds = FundusDS(Path(cfg.cache_dir) / f"{prep}_{cfg.size}.npy", np.arange(len(df)), np.zeros(len(df)), False, dc["mean"], dc["std"])
    out = []
    with torch.no_grad():
        for x, _, _ in DataLoader(ds, 64, shuffle=False, num_workers=workers):
            out.append(model(x.to(dev)).float().cpu().numpy())    # float32 forward, no autocast
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="stage2")
    ap.add_argument("--archs", nargs="+", default=list(TAGS.values()), choices=list(TAGS.values()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--prep", default="rgb"); ap.add_argument("--pattern", default="dr_{tag}_{prep}_s{seed}")
    ap.add_argument("--pretrained", action="store_true", help="also probe the ImageNet-pretrained backbones without fine-tuning")
    ap.add_argument("--small_n", type=int, default=100); ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="e26_camera_probe"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); (out / "feats").mkdir(parents=True, exist_ok=True)
    from data import Cfg, attach_split, load_labels
    cfg = Cfg(root=a.root) if a.root else Cfg()
    df = attach_split(load_labels(cfg), cfg)
    camn = df.camera_name.astype(str).str.strip().str.replace("NIKON", "Nikon", regex=False)
    cam = camn.str.startswith("Nikon").astype(int).values
    split = df.split.values
    print("cameras:", camn.value_counts().to_dict(), "| test camera counts:", camn[split == "test"].value_counts().to_dict())
    pid = df.patient_id.values

    jobs = [(t, s, runs / a.pattern.format(tag=t, prep=a.prep, seed=s), f"{a.tag}_{a.pattern.format(tag=t, prep=a.prep, seed=s)}") for t in a.archs for s in a.seeds]
    if a.pretrained:
        jobs += [(t, -1, None, f"{a.tag}_pretrained_{t}") for t in a.archs]
    series, meta = [], []                              # score vectors on the test rows, and who they belong to
    for t, s, d, name in jobs:
        f = out / "feats" / f"{name}.npz"
        if f.exists():
            F = np.load(f)["x"]
        else:
            if d is not None and not (d / "best.pt").exists():
                print("MISSING", d); continue
            F = extract(FULL[t], None if d is None else d / "best.pt", df, cfg, a.prep, a.workers)
            np.savez_compressed(f, x=F)
        o, te, C = probe_scores(F, cam, split, a.small_n, a.draws, a.seed + max(s, 0))
        yte = cam[te]
        for kind, sc in [("full", [o["full"]])] + [("small", o["small"])]:
            for k, v in enumerate(sc):
                series.append(v); meta.append(dict(arch=t, seed=s, kind=kind, draw=k, run=name, C=C if kind == "full" else 1.0,
                                                   auroc=auc(yte, v), bal_acc=float(np.mean([(v[yte == c] > 0).mean() if c else (v[yte == c] <= 0).mean() for c in (0, 1)]))))
        print(f"{name}: probe AUROC full {meta[-1 - a.draws]['auroc']:.4f} | small {np.mean([m['auroc'] for m in meta[-a.draws:]]):.4f} | C {C}", flush=True)
    meta = pd.DataFrame(meta); meta.to_csv(out / f"{a.tag}_runs.csv", index=False)
    S = np.stack(series); yte = cam[te]

    # patient-level bootstrap over test patients; group = (arch, pretrained?, kind); average over seeds and draws
    byp = list(pd.Series(np.arange(len(te))).groupby(pid[te]).indices.values())
    meta["group"] = np.where(meta.seed < 0, "pretrained", "fine-tuned")
    keys = meta.groupby(["arch", "group", "kind"]).indices
    rng = np.random.default_rng(a.seed); rep = {k: np.zeros(a.n_boot) for k in keys}
    for b in range(a.n_boot):
        idx = np.concatenate([byp[i] for i in rng.integers(0, len(byp), len(byp))])
        yb = yte[idx]
        au = np.array([auc(yb, S[i, idx]) for i in range(len(S))])
        for k, ii in keys.items():
            rep[k][b] = np.nanmean(au[ii])
    rows = []
    for k, ii in keys.items():
        lo, hi = np.percentile(rep[k], [2.5, 97.5])
        rows.append(dict(architecture=k[0], model=k[1], probe=k[2], n_runs=len(ii), auroc=meta.auroc.values[ii].mean(), ci_lo=lo, ci_hi=hi,
                         auroc_sd_over_runs=meta.auroc.values[ii].std(ddof=1) if len(ii) > 1 else np.nan, bal_acc=meta.bal_acc.values[ii].mean()))
    summ = pd.DataFrame(rows); summ.to_csv(out / f"{a.tag}_summary.csv", index=False)
    print(f"\nTest set: {len(te)} images, {len(byp)} patients, Nikon share {yte.mean():.3f}")
    print("Camera-probe AUROC (mean over seeds [and draws], 95% patient-level CI); lower = more camera-invariant")
    print(summ.assign(c=lambda d: d.apply(lambda r: f"{r.auroc:.3f} ({r.ci_lo:.3f}, {r.ci_hi:.3f})", axis=1)).pivot_table(
        index=["architecture", "model"], columns="probe", values="c", aggfunc="first").to_string())
    print("\nsaved", out / f"{a.tag}_runs.csv", "and", out / f"{a.tag}_summary.csv")


if __name__ == "__main__":
    main()
