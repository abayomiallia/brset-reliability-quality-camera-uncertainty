"""stage3_multi.py - Stage 3, E3.5: transform x finding analysis in the multi-label task (H5c, H5d). Table 15, Table S4, Figure 13.

Per architecture (selected CNN and ViT-B/16), finding (nine, plus the unweighted macro average) and input (RGB, CLAHE, green, vessel):
AUROC and AUPRC on the test set, mean over 3 seeds (RGB = Stage 1 multi seeds 0 to 2), with 95% patient-level cluster-bootstrap CIs
(2,000 replicates; one patient resample shared by all architectures, inputs, findings and seeds; percentile CI).
Change from RGB (delta) has a paired CI from the same replicates and a two-sided bootstrap p; Holm adjustment over the 3 transforms
within (architecture, finding, metric). Findings with fewer than 30 test positives are descriptive only (no CI, no p). The macro
average is the unweighted mean over the nine findings, as in Table 4. A replicate with no positive for a finding is skipped for that
finding. Nothing is tuned and no learning-rate search exists for the multi-label task (limitation).
H5c: green-channel change in drusen (the colour-dependent finding); haemorrhage has too few training positives (67) to be a label.
H5d: vessel change per finding. No finding grouping (vascular vs non-vascular) was registered, so none is imposed here.

Writes to --out: stage3_table15_cells.csv, stage3_table15_delta.csv, stage3_figure13.png/pdf, paper/table15_paper.docx/.csv/.md (AUROC)
and paper/tableS4_paper.docx/.csv/.md (AUPRC).

    !"{sys.executable}" stage3_multi.py --runs C:/brset_runs --out C:/brset_runs/stage2      (about 20 minutes)
    --n_boot 50 for a quick test; --tables_only redraws the figure and tables from the saved csv files
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import metrics as M
from paper_tables import DAG, STAR, T, cell, write
from table4 import ap as avg_prec, auc, pct

PREPS = ["rgb", "clahe", "green", "vessel"]
TRANSFORMS = PREPS[1:]
NAMES = {"efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "vit_base_patch16_224": "ViT-B/16"}
LABEL = {"diabetic_retinopathy": "Diabetic retinopathy (dataset label)", "macular_edema": "Macular edema", "scar": "Retinal scar",
         "amd": "Age-related macular degeneration", "hypertensive_retinopathy": "Hypertensive retinopathy", "drusen": "Drusen",
         "myopic_fundus": "Myopic fundus", "increased_cup_disc": "Increased cup-to-disc ratio", "other": "Other findings",
         "macro average": "Macro average"}
SHORT = {"diabetic_retinopathy": "Diabetic retinopathy", "amd": "AMD", "hypertensive_retinopathy": "Hypertensive retinopathy",
         "increased_cup_disc": "Increased cup/disc", "macular_edema": "Macular edema", "scar": "Retinal scar", "drusen": "Drusen",
         "myopic_fundus": "Myopic fundus", "other": "Other findings", "macro average": "Macro average"}
INPUT_LABEL = {"rgb": "RGB", "clahe": "CLAHE", "green": "Green", "vessel": "Vesselness"}
MIN_POS = 30
METRICS = ("auroc", "auprc")


def pval(d):
    d = d[~np.isnan(d)]
    return np.nan if len(d) == 0 else min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def load(runs, tags, seeds):
    data, ref, labels = {}, None, None
    for tag in tags:
        for prep in PREPS:
            L = []
            for s in seeds:
                d = Path(runs) / f"multi_{tag}_{prep}_s{s}"
                if not (d / "preds_test.csv").exists():
                    raise SystemExit(f"missing run {d.name}")
                te = pd.read_csv(d / "preds_test.csv"); lab = json.load(open(d / "config.json"))["label_cols"]
                if ref is None:
                    ref, labels = te[["image_id", "patient_id"]].copy(), lab
                assert lab == labels, f"finding order differs in {d.name}"
                assert (te["image_id"].values == ref["image_id"].values).all(), f"image order differs in {d.name}"
                K = len(lab)
                L.append((np.stack([te[f"y_{k}"].values for k in range(K)], 1).astype(int),
                          np.stack([te[f"logit_{k}"].values for k in range(K)], 1)))
            data[(tag, prep)] = L
    Y = data[(tags[0], "rgb")][0][0]
    assert all((y == Y).all() for L in data.values() for y, _ in L), "test labels differ between runs"
    return ref, labels, data, Y


def metric_array(data, tags, idx, K):
    """[arch, prep, finding, metric] averaged over seeds, on the test rows idx"""
    r = np.full((len(tags), len(PREPS), K, 2), np.nan)
    for i, t in enumerate(tags):
        for j, p in enumerate(PREPS):
            v = np.array([[[auc(y[idx, k], l[idx, k]), avg_prec(y[idx, k], l[idx, k])] for k in range(K)] for y, l in data[(t, p)]])
            r[i, j] = np.nanmean(v, 0)
    return r


def analyse(a, tags, out):
    ref, labels, data, Y = load(a.runs, tags, a.seeds)
    K = len(labels); npos = Y.sum(0)
    by_pat = list(ref.groupby("patient_id").indices.values())
    print(f"{len(ref)} test images, {len(by_pat)} patients, {K} findings, positives {dict(zip(labels, map(int, npos)))}")
    point = metric_array(data, tags, np.arange(len(ref)), K)
    sd = np.full(point.shape, np.nan)
    for i, t in enumerate(tags):
        for j, p in enumerate(PREPS):
            v = np.array([[[auc(y[:, k], l[:, k]), avg_prec(y[:, k], l[:, k])] for k in range(K)] for y, l in data[(t, p)]])
            sd[i, j] = np.nanstd(v, 0, ddof=1) if len(v) > 1 else np.nan
    rng = np.random.default_rng(a.seed); rep = np.zeros((a.n_boot,) + point.shape)
    for b in range(a.n_boot):
        pick = rng.integers(0, len(by_pat), len(by_pat))
        rep[b] = metric_array(data, tags, np.concatenate([by_pat[i] for i in pick]), K)
        if (b + 1) % 50 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    fnd = labels + ["macro average"]
    cells, deltas = [], []
    for i, t in enumerate(tags):
        for k, f in enumerate(fnd):
            is_macro = f == "macro average"
            desc = False if is_macro else bool(npos[k] < MIN_POS)
            for m, met in enumerate(METRICS):
                def est(j): return np.nanmean(point[i, j, :, m]) if is_macro else point[i, j, k, m]
                def reps(j): return np.nanmean(rep[:, i, j, :, m], 1) if is_macro else rep[:, i, j, k, m]
                for j, p in enumerate(PREPS):
                    lo, hi = (np.nan, np.nan) if desc else pct(reps(j))
                    cells.append(dict(architecture=NAMES[t], transform=p, finding=f, metric=met, estimate=est(j), ci_lo=lo, ci_hi=hi,
                                      seed_sd=np.nan if is_macro else sd[i, j, k, m], test_positives=np.nan if is_macro else int(npos[k]),
                                      descriptive_only=desc, skipped_pct=100 * np.isnan(reps(j)).mean()))
                rows = []
                for j, p in enumerate(PREPS[1:], 1):
                    d = reps(j) - reps(0)
                    lo, hi = (np.nan, np.nan) if desc else pct(d)
                    rows.append(dict(architecture=NAMES[t], transform=p, finding=f, metric=met, delta=est(j) - est(0), ci_lo=lo, ci_hi=hi,
                                     p_raw=np.nan if desc else pval(d), descriptive_only=desc,
                                     test_positives=np.nan if is_macro else int(npos[k])))
                ph = M.holm([r["p_raw"] for r in rows]) if not desc else [np.nan] * 3
                for r, q in zip(rows, ph):
                    r["p_holm"] = float(q); deltas.append(r)
    cd, dd = pd.DataFrame(cells), pd.DataFrame(deltas)
    cd.to_csv(out / "stage3_table15_cells.csv", index=False); dd.to_csv(out / "stage3_table15_delta.csv", index=False)
    return cd, dd


def figure13(dd, out):
    fnd = list(dict.fromkeys(dd["finding"]))
    archs = list(dict.fromkeys(dd["architecture"]))
    npos = dd.drop_duplicates("finding").set_index("finding")["test_positives"]
    order = [f for f in sorted([x for x in fnd if x != "macro average"], key=lambda x: -npos[x])] + ["macro average"]
    cmap = LinearSegmentedColormap.from_list("div", ["#C25E00", "#E8E6E1", "#2A6FB5"])      # warm = worse, cool = better, gray midpoint
    sub = dd[dd["metric"] == "auroc"]
    lim = float(np.nanmax(np.abs(sub["delta"]))); lim = max(lim, 0.02)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, ax = plt.subplots(1, len(archs), figsize=(4.6 * len(archs) + 1.2, 0.46 * len(order) + 1.9), squeeze=False)
    for c, arch in enumerate(archs):
        A = ax[0, c]; mat = np.full((len(order), 3), np.nan)
        for r, f in enumerate(order):
            for q, tr in enumerate(TRANSFORMS):
                x = sub[(sub["architecture"] == arch) & (sub["finding"] == f) & (sub["transform"] == tr)].iloc[0]
                mat[r, q] = x["delta"]
        im = A.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        for r, f in enumerate(order):
            for q, tr in enumerate(TRANSFORMS):
                x = sub[(sub["architecture"] == arch) & (sub["finding"] == f) & (sub["transform"] == tr)].iloc[0]
                txt = f"{x['delta']:+.3f}" + (DAG if x["descriptive_only"] else "") + (STAR if (not x["descriptive_only"] and np.isfinite(x["p_holm"]) and x["p_holm"] < 0.05) else "")
                A.text(q, r, txt, ha="center", va="center", fontsize=8.5,
                       color="white" if abs(x["delta"]) > 0.6 * lim else "#1a1a1a")
        A.set_xticks(range(3)); A.set_xticklabels([INPUT_LABEL[t] for t in TRANSFORMS], fontsize=9)
        A.set_yticks(range(len(order)))
        A.set_yticklabels([f"{SHORT[f]} ({int(npos[f])})" if f != "macro average" else "Macro average" for f in order] if c == 0 else [""] * len(order), fontsize=9)
        A.set_title(arch, fontsize=10)
        A.set_xticks(np.arange(-.5, 3, 1), minor=True); A.set_yticks(np.arange(-.5, len(order), 1), minor=True)
        A.grid(which="minor", color="white", lw=2); A.tick_params(which="minor", length=0); A.tick_params(length=0)
        for s in A.spines.values():
            s.set_visible(False)
        A.axhline(len(order) - 1.5, color="white", lw=5)
    cb = fig.colorbar(im, ax=ax.ravel().tolist(), shrink=0.6, pad=0.02); cb.set_label("Change in AUROC from RGB", fontsize=9)
    fig.text(0.01, 0.005, f"Cell: mean change over 3 seeds (test positives in brackets). {STAR} Holm-adjusted p < 0.05 (3 inputs per architecture and finding). "
             f"{DAG} Fewer than {MIN_POS} positives, descriptive only.", fontsize=7.5)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage3_figure13.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def tables(cd, dd, out):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    archs = list(dict.fromkeys(cd["architecture"]))
    npos = cd.drop_duplicates("finding").set_index("finding")["test_positives"]
    order = [f for f in sorted([x for x in dict.fromkeys(cd["finding"]) if x != "macro average"], key=lambda x: -npos[x])] + ["macro average"]
    base = ("Mean over 3 seeds with 95% patient-level cluster-bootstrap CIs (2,000 replicates; the same resample for every architecture, input and finding). "
            "RGB: Stage 1 multi-label seeds 0 to 2. Positives: test images. Macro average: unweighted mean over the nine findings.")
    star = (f"{STAR} Change from RGB with Holm-adjusted p < 0.05 (3 inputs within architecture, finding and metric); not adjusted across findings (exploratory). "
            f"{DAG} Fewer than {MIN_POS} test positives: descriptive only, no CI. Changes with CIs: Figure 13 and stage3_table15_delta.csv. "
            "No separate learning-rate search was run for the multi-label task. Haemorrhage has too few training positives to be a label, so H5c is tested on drusen.")
    for name, met, title in (("table15_paper", "auroc", "Table 15. Multi-label task: test AUROC by input for each finding, for the selected CNN (EfficientNet-B3) and ViT-B/16."),
                             ("tableS4_paper", "auprc", "Table S4. Multi-label task: test AUPRC by input for each finding, for the selected CNN (EfficientNet-B3) and ViT-B/16.")):
        t = T(name, title, ["Finding", "Positives"] + [INPUT_LABEL[p] for p in PREPS], [4.0, 1.5, 3.1, 3.1, 3.1, 3.1], [base, star])
        t.nlabel = 2; t.portrait = True
        for arch in archs:
            t.panel(arch)
            for f in order:
                r = [LABEL[f] if f != "macro average" else "Macro average", "" if f == "macro average" else f"{int(npos[f])}"]
                for p in PREPS:
                    x = cd[(cd["architecture"] == arch) & (cd["transform"] == p) & (cd["finding"] == f) & (cd["metric"] == met)].iloc[0]
                    mark = ""
                    if p != "rgb":
                        d = dd[(dd["architecture"] == arch) & (dd["transform"] == p) & (dd["finding"] == f) & (dd["metric"] == met)].iloc[0]
                        if not d["descriptive_only"] and np.isfinite(d["p_holm"]) and d["p_holm"] < 0.05:
                            mark = STAR
                    r.append(cell(x["estimate"], x["ci_lo"], x["ci_hi"], 3, desc=bool(x["descriptive_only"]), mark=mark))
                t.add(*r)
        write(t, out / "paper")
        print("wrote", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default=".")
    ap.add_argument("--sel", default=None); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tables_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(a.sel or out / "stage3_selection.json")); tags = [sel["selected_cnn"], sel["vit"]]
    if a.tables_only:
        cd, dd = pd.read_csv(out / "stage3_table15_cells.csv"), pd.read_csv(out / "stage3_table15_delta.csv")
    else:
        cd, dd = analyse(a, tags, out)
    figure13(dd, out); tables(cd, dd, out)
    print("\nChange in AUROC from RGB (mean over seeds; * Holm p < 0.05; dagger = descriptive only)")
    for arch in dict.fromkeys(dd["architecture"]):
        s = dd[(dd["architecture"] == arch) & (dd["metric"] == "auroc")].copy()
        s["c"] = s.apply(lambda r: f"{r['delta']:+.3f}" + (DAG if r["descriptive_only"] else "") + (STAR if (not r["descriptive_only"] and r["p_holm"] < 0.05) else ""), axis=1)
        print(f"\n{arch}\n" + s.pivot(index="finding", columns="transform", values="c")[TRANSFORMS].to_string())
    print("\nsaved stage3_table15_cells.csv, stage3_table15_delta.csv, stage3_figure13.png/pdf, paper/table15_paper.*, paper/tableS4_paper.* in", out)


if __name__ == "__main__":
    main()
