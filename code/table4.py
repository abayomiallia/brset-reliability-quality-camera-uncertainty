"""table4.py - Table 4: per-finding AUROC and AUPRC (multi-label task, E1.2) with positive counts and patient-level 95% CIs.

Reads <runs>/multi_<arch>_rgb_s<seed>/preds_test.csv + config.json (label_cols) for the 4 architectures x 5 seeds.
Bootstrap (same design as table3.py): each replicate resamples TEST PATIENTS with replacement; the same resample is used for all
models and findings; each metric is computed for each of the 5 seeds and averaged; 95% CI = 2.5th and 97.5th percentile over
2000 replicates; point estimate = mean over seeds on the full test set. A replicate with no positive for a finding is skipped for that finding
(percentage reported). Findings with fewer than 30 test positives are descriptive only (estimate without CI in the paper table).
Macro average = unweighted mean over the findings in the table. Paired macro differences use Holm adjustment (6 pairs per metric).

    !"{sys.executable}" table4.py --runs C:/brset_runs --out C:/brset_runs/stage2        (about 10 minutes; --n_boot 50 for a quick test)
Writes: <out>/table4_numeric.csv, table4_macro_pairwise.csv, paper/table4_paper.docx, .csv, .md
Train/validation positive counts are read from the labels file when the BRSET_* environment variables are set (else omitted).
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import metrics as M
from paper_tables import T, cell, write, DAG

MODELS = {"ResNet-50": "resnet50", "DenseNet-121": "densenet121", "EfficientNet-B3": "efficientnet_b3", "ViT-B/16": "vit_base_patch16_224"}
SEEDS = range(5)
MIN_POS = 30
NAMES = {"diabetic_retinopathy": "Diabetic retinopathy (dataset label)", "macular_edema": "Macular edema", "scar": "Retinal scar", "nevus": "Nevus",
         "amd": "Age-related macular degeneration", "vascular_occlusion": "Vascular occlusion", "hypertensive_retinopathy": "Hypertensive retinopathy",
         "drusen": "Drusen", "hemorrhage": "Hemorrhage", "retinal_detachment": "Retinal detachment", "myopic_fundus": "Myopic fundus",
         "increased_cup_disc": "Increased cup-to-disc ratio", "other": "Other findings"}


def auc(y, p):
    P = int(y.sum()); N = len(y) - P
    if P == 0 or N == 0:
        return np.nan
    return (rankdata(p)[y == 1].sum() - P * (P + 1) / 2) / (P * N)


def ap(y, p):
    if y.sum() == 0:
        return np.nan
    o = np.argsort(-p, kind="stable"); ps, ys = p[o], y[o]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    tpd, fpd = tp[last], fp[last]
    prec, rec = tpd / (tpd + fpd), tpd / tp[-1]
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def pct(v):
    v = v[np.isfinite(v)]
    return (np.nan, np.nan) if len(v) < 20 else tuple(np.percentile(v, [2.5, 97.5]))


def train_counts():
    try:
        from data import Cfg, attach_split, load_labels
        cfg = Cfg(); df = attach_split(load_labels(cfg), cfg)
        return {s: {c: int(df.loc[df.split == s, c].sum()) for c in df.columns if c in NAMES} for s in ("train", "val")}
    except Exception as e:
        print("train/val positive counts skipped:", type(e).__name__, str(e)[:100])
        return None


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--runs", default="runs"); ap_.add_argument("--out", default="stage2")
    ap_.add_argument("--n_boot", type=int, default=2000); ap_.add_argument("--seed", type=int, default=0)
    a = ap_.parse_args()
    runs, out = Path(a.runs), Path(a.out); (out / "paper").mkdir(parents=True, exist_ok=True)

    data, ref, labels = {}, None, None
    for m, tag in MODELS.items():
        data[m] = []
        for s in SEEDS:
            d = runs / f"multi_{tag}_rgb_s{s}"
            te = pd.read_csv(d / "preds_test.csv"); lab = json.load(open(d / "config.json"))["label_cols"]
            if ref is None:
                ref, labels = te[["image_id", "patient_id"]].copy(), lab
            assert lab == labels, f"label order differs in {d}"
            assert (te.image_id.values == ref.image_id.values).all(), f"image order differs in {d}"
            data[m].append((np.stack([te[f"y_{k}"].values for k in range(len(lab))], 1).astype(int),
                            np.stack([te[f"logit_{k}"].values for k in range(len(lab))], 1)))
    Y = data[next(iter(MODELS))][0][0]
    for m in data:                                   # labels must agree across all runs
        assert all((y == Y).all() for y, _ in data[m]), "test labels differ between runs"
    K = len(labels); npos = Y.sum(0)
    by_pat = list(ref.groupby("patient_id").indices.values())
    print(f"{len(ref)} test images, {len(by_pat)} patients, findings: {labels}")

    def vals(idx):
        """array [model, finding, 2 metrics] averaged over seeds"""
        r = np.full((len(MODELS), K, 2), np.nan)
        for i, m in enumerate(MODELS):
            v = np.array([[[auc(y[idx, k], l[idx, k]), ap(y[idx, k], l[idx, k])] for k in range(K)] for y, l in data[m]])
            r[i] = np.nanmean(v, 0) if not np.isnan(v).all() else np.nan
        return r

    full = np.arange(len(ref)); point = vals(full)
    sd = np.array([[[np.nanstd([[auc(y[:, k], l[:, k]), ap(y[:, k], l[:, k])][j] for y, l in data[m]], ddof=1) for j in (0, 1)] for k in range(K)] for m in MODELS])
    rng = np.random.default_rng(a.seed); rep = np.zeros((a.n_boot, len(MODELS), K, 2))
    for b in range(a.n_boot):
        pick = rng.integers(0, len(by_pat), len(by_pat))
        rep[b] = vals(np.concatenate([by_pat[i] for i in pick]))
        if (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)

    rows = []
    for i, m in enumerate(MODELS):
        for k, f in enumerate(labels):
            for j, met in enumerate(("auroc", "auprc")):
                lo, hi = pct(rep[:, i, k, j])
                rows.append(dict(model=m, finding=f, metric=met, estimate=point[i, k, j], ci_lo=lo, ci_hi=hi, seed_sd=sd[i, k, j],
                                 test_positives=int(npos[k]), descriptive_only=bool(npos[k] < MIN_POS), skipped_pct=100 * np.isnan(rep[:, i, k, j]).mean()))
        for j, met in enumerate(("auroc", "auprc")):
            lo, hi = pct(np.nanmean(rep[:, i, :, j], 1))
            rows.append(dict(model=m, finding="macro average", metric=met, estimate=np.nanmean(point[i, :, j]), ci_lo=lo, ci_hi=hi,
                             seed_sd=np.nan, test_positives=np.nan, descriptive_only=False, skipped_pct=0.0))
    num = pd.DataFrame(rows); num.to_csv(out / "table4_numeric.csv", index=False)

    pw = []
    for j, met in enumerate(("auroc", "auprc")):
        tmp, pv = [], []
        for (i1, m1), (i2, m2) in itertools.combinations(enumerate(MODELS), 2):
            d = np.nanmean(rep[:, i1, :, j], 1) - np.nanmean(rep[:, i2, :, j], 1)
            p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (a.n_boot + 1)); pv.append(p)
            lo, hi = pct(d)
            tmp.append(dict(metric=met, model_a=m1, model_b=m2, diff_a_minus_b=np.nanmean(point[i1, :, j]) - np.nanmean(point[i2, :, j]), ci_lo=lo, ci_hi=hi, p_raw=p))
        for r, q in zip(tmp, M.holm(pv)):
            r["p_holm"] = float(q); pw.append(r)
    pw = pd.DataFrame(pw); pw.to_csv(out / "table4_macro_pairwise.csv", index=False)

    tc = train_counts()
    head = ["Finding", "Positives train / val / test", *MODELS]
    t = T("table4_paper", f"Table 4. Per-finding discrimination in the multi-label task. AUROC (Panel A) and AUPRC (Panel B) of the four architectures on the held-out test set "
          f"({len(ref):,} images, {len(by_pat):,} patients) for the {K} findings with at least 100 positive training images. Values are means over 5 seeds with 95% patient-level cluster-bootstrap "
          "confidence intervals (2,000 replicates; the same patient resample is used for all models). Positive counts are images.",
          head, [4.6, 3.2, 3.4, 3.4, 3.4, 3.4],
          ["Macro average = unweighted mean over the findings listed. The diabetic retinopathy row is the dataset's binary diabetic retinopathy label, which differs from the referable-DR task (ICDR grade 2 or higher) of Table 3.",
           "No separate learning-rate search was run for the multi-label task: each architecture uses the learning rate frozen in Stage 1.",
           f"{DAG} Fewer than {MIN_POS} test positives: descriptive only."])
    t.nlabel = 2
    order = sorted(range(K), key=lambda k: -npos[k])
    for letter, met, title in (("A", "auroc", "AUROC"), ("B", "auprc", "AUPRC")):
        t.panel(f"{letter}. {title}")
        for k in order:
            f = labels[k]
            cnt = f"{tc['train'][f]} / {tc['val'][f]} / {int(npos[k])}" if tc else f"{int(npos[k])} (test)"
            r = [NAMES.get(f, f), cnt]
            for m in MODELS:
                x = num[(num.model == m) & (num.finding == f) & (num.metric == met)].iloc[0]
                r.append(cell(x.estimate, x.ci_lo, x.ci_hi, 3, desc=bool(x.descriptive_only)))
            t.add(*r)
        r = ["Macro average", ""]
        for m in MODELS:
            x = num[(num.model == m) & (num.finding == "macro average") & (num.metric == met)].iloc[0]
            r.append(cell(x.estimate, x.ci_lo, x.ci_hi, 3))
        t.add(*r)
    s = pw[pw.p_holm < 0.05]
    for met in ("auroc", "auprc"):
        q = s[s.metric == met]
        t.notes.append(f"Paired macro {met.upper()} differences with Holm-adjusted p < 0.05: " +
                       ("; ".join(f"{r.model_a} minus {r.model_b} {r.diff_a_minus_b:+.3f} (95% CI {r.ci_lo:+.3f}, {r.ci_hi:+.3f})" for r in q.itertuples()) or "none") + ".")
    write(t, out / "paper")
    print("\nTable 4 (AUROC, AUPRC; mean over 5 seeds, 95% CI)")
    for met in ("auroc", "auprc"):
        print(f"\n{met}")
        print(num[num.metric == met].assign(c=lambda d: d.apply(lambda r: cell(r.estimate, r.ci_lo, r.ci_hi, 3, bool(r.descriptive_only)), axis=1))
              .pivot(index="finding", columns="model", values="c")[list(MODELS)].to_string())
    print("\nMacro pairwise:\n", pw.round(4).to_string(index=False))
    print("\nsaved table4_numeric.csv, table4_macro_pairwise.csv and paper/table4_paper.* in", out)


if __name__ == "__main__":
    main()
