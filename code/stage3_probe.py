"""stage3_probe.py - Stage 3, E3.4 (H5b): camera predictability from penultimate features, per input transform. Table 14, Figure 12.

For the two Stage 3 architectures and the four inputs (RGB, CLAHE, green, vessel), 3 seeds each (DR runs; RGB = Stage 1 seeds 0 to 2):
penultimate features of every image (float32 forward pass, no augmentation, cached in <out>/feats), an L2 logistic-regression probe
for camera (Nikon vs Canon) fitted on TRAIN images and scored on the TEST split, exactly as in probe_camera.py (E2.6):
  small (PRIMARY, registered for H5b): 100 train images per camera, 5 random draws, C = 1;
  full  (secondary): all train images, C from the validation log-loss grid 0.001 to 10.
The draws use the same random seed for every input of a given model seed, so inputs are compared on the same training images.
Lower camera AUROC = features carry less camera information. Each input is compared with RGB by a paired patient-level bootstrap of the
AUROC difference (2,000 replicates, the same test-patient resample for every model, input and probe; each replicate averages seeds, and
draws for the small probe). Holm over the 3 inputs within (architecture, probe). CI = percentile 95%.
RGB features are taken from the E2.6 files (feats/e26_camera_probe_dr_<arch>_rgb_s<seed>.npz) when present, else extracted.
Camera is a proxy for centre (it also differs in resolution and field of view); the probe measures information, not harm.

    !"{sys.executable}" stage3_probe.py --runs C:/brset_runs --out C:/brset_runs/stage2
    (needs the BRSET_* environment variables and the GPU; about 45 to 60 minutes the first time, features are then cached)
    --tables_only redraws Figure 12 and Table 14 from the saved csv files; --n_boot 50 for a quick test.
Writes <out>/stage3_probe_runs.csv, stage3_table14_cells.csv, stage3_table14_delta.csv, stage3_figure12.png/pdf, paper/table14_paper.*
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics as M
from paper_tables import STAR, T, cell, write
from probe_camera import FULL, auc, probe_scores

PREPS = ["rgb", "clahe", "green", "vessel"]
TRANSFORMS = PREPS[1:]
NAMES = {"efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "vit_base_patch16_224": "ViT-B/16"}
INPUT_LABEL = {"rgb": "RGB", "clahe": "CLAHE", "green": "Green channel", "vessel": "Vesselness"}
COL = {"rgb": "#6B6B6B", "clahe": "#E69F00", "green": "#009E73", "vessel": "#CC79A7"}
KINDS = [("small", "Small-sample probe (100 images per camera), primary"), ("full", "Full-training-set probe, secondary")]


def pct(v):
    return tuple(np.percentile(v, [2.5, 97.5]))


def pval(d):
    return min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def feature_file(out, tag, prep, s):
    if prep == "rgb":
        f = out / "feats" / f"e26_camera_probe_dr_{tag}_rgb_s{s}.npz"
        if f.exists():
            return f
    return out / "feats" / f"e36_{prep}_dr_{tag}_{prep}_s{s}.npz"


def analyse(a, tags, out):
    from data import Cfg, attach_split, load_labels
    cfg = Cfg(root=a.root) if a.root else Cfg()
    df = attach_split(load_labels(cfg), cfg)
    camn = df.camera_name.astype(str).str.strip().str.replace("NIKON", "Nikon", regex=False)
    cam = camn.str.startswith("Nikon").astype(int).values
    split, pid = df.split.values, df.patient_id.values
    (out / "feats").mkdir(parents=True, exist_ok=True)
    series, meta = [], []
    for t in tags:
        for prep in PREPS:
            for s in a.seeds:
                run = Path(a.runs) / f"dr_{t}_{prep}_s{s}"
                f = feature_file(out, t, prep, s)
                if f.exists():
                    F = np.load(f)["x"]
                else:
                    if not (run / "best.pt").exists():
                        raise SystemExit(f"missing run {run.name}")
                    from probe_camera import extract
                    F = extract(FULL[t], run / "best.pt", df, cfg, prep, a.workers)
                    np.savez_compressed(f, x=F)
                o, te, C = probe_scores(F, cam, split, a.small_n, a.draws, a.seed + s)
                yte = cam[te]
                for kind, sc in [("full", [o["full"]]), ("small", o["small"])]:
                    for k, v in enumerate(sc):
                        series.append(v)
                        meta.append(dict(architecture=NAMES[t], tag=t, transform=prep, seed=s, kind=kind, draw=k, C=C if kind == "full" else 1.0,
                                         auroc=auc(yte, v), feature_file=f.name))
                m = pd.DataFrame(meta)
                cur = m[(m["tag"] == t) & (m["transform"] == prep) & (m["seed"] == s)]
                print(f"{NAMES[t]} {prep} seed {s}: full {cur[cur.kind == 'full'].auroc.mean():.4f} | small {cur[cur.kind == 'small'].auroc.mean():.4f} | C {C}", flush=True)
    meta = pd.DataFrame(meta); meta.to_csv(out / "stage3_probe_runs.csv", index=False)
    S = np.stack(series); yte = cam[te]
    print(f"\ntest set: {len(te)} images, Nikon share {yte.mean():.3f}")
    byp = list(pd.Series(np.arange(len(te))).groupby(pid[te]).indices.values())
    keys = meta.groupby(["architecture", "transform", "kind"]).indices
    rng = np.random.default_rng(a.seed); rep = {k: np.zeros(a.n_boot) for k in keys}
    for b in range(a.n_boot):
        idx = np.concatenate([byp[i] for i in rng.integers(0, len(byp), len(byp))]); yb = yte[idx]
        au = np.array([auc(yb, S[i, idx]) for i in range(len(S))])
        for k, ii in keys.items():
            rep[k][b] = np.nanmean(au[ii])
        if (b + 1) % 250 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    cells, deltas = [], []
    for arch in dict.fromkeys(meta["architecture"]):
        for kind, _ in KINDS:
            for prep in PREPS:
                ii = keys[(arch, prep, kind)]; lo, hi = pct(rep[(arch, prep, kind)])
                per_run = meta.iloc[ii].groupby("seed").auroc.mean()
                cells.append(dict(architecture=arch, transform=prep, probe=kind, estimate=float(meta.auroc.values[ii].mean()), ci_lo=lo, ci_hi=hi,
                                  seed_sd=float(per_run.std(ddof=1)) if len(per_run) > 1 else np.nan, n_runs=len(per_run)))
            rows = []
            for prep in TRANSFORMS:
                d = rep[(arch, prep, kind)] - rep[(arch, "rgb", kind)]
                lo, hi = pct(d)
                rows.append(dict(architecture=arch, transform=prep, probe=kind, delta=float(meta.auroc.values[keys[(arch, prep, kind)]].mean()
                                                                                       - meta.auroc.values[keys[(arch, "rgb", kind)]].mean()),
                                 ci_lo=lo, ci_hi=hi, p_raw=pval(d)))
            for r, q in zip(rows, M.holm([r["p_raw"] for r in rows])):
                r["p_holm"] = float(q); deltas.append(r)
    cd, dd = pd.DataFrame(cells), pd.DataFrame(deltas)
    cd.to_csv(out / "stage3_table14_cells.csv", index=False); dd.to_csv(out / "stage3_table14_delta.csv", index=False)
    return cd, dd


def figure12(cd, dd, out):
    archs = list(dict.fromkeys(cd["architecture"]))
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), squeeze=False)
    for c, (kind, title) in enumerate(KINDS):
        A = ax[0, c]
        for ai, arch in enumerate(archs):
            for pi, prep in enumerate(PREPS):
                x = cd[(cd["architecture"] == arch) & (cd["transform"] == prep) & (cd["probe"] == kind)].iloc[0]
                xp = ai + (pi - 1.5) * 0.17
                A.plot([xp, xp], [x["ci_lo"], x["ci_hi"]], color="0.2", lw=1.2, zorder=2)
                A.scatter([xp], [x["estimate"]], s=48, color=COL[prep], edgecolor="white", linewidth=1.2, zorder=3,
                          label=INPUT_LABEL[prep] if (ai == 0 and c == 0) else None)
                if prep != "rgb":
                    d = dd[(dd["architecture"] == arch) & (dd["transform"] == prep) & (dd["probe"] == kind)].iloc[0]
                    if d["p_holm"] < 0.05:
                        A.text(xp, x["ci_hi"], STAR, ha="center", va="bottom", fontsize=11)
        A.set_xticks(range(len(archs))); A.set_xticklabels(archs)
        A.set_title(title, fontsize=9); A.set_ylabel("Camera-probe AUROC (lower = less camera information)" if c == 0 else "", fontsize=8.5)
        A.grid(axis="y", color="0.9", lw=0.8); A.set_axisbelow(True)
        for s in ("top", "right"):
            A.spines[s].set_visible(False)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.10))
    fig.text(0.01, 0.005, f"Points: mean over 3 seeds (and 5 draws for the small probe); bars: 95% patient-level CI.\n{STAR} Holm-adjusted p < 0.05 for the paired difference from RGB (3 inputs per architecture and probe); "
             "the paired CI is narrower than the bars shown, so bars can overlap\nRGB for a starred input.", fontsize=7.2)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"stage3_figure12.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def table14(cd, dd, out):
    (out / "paper").mkdir(parents=True, exist_ok=True)
    archs = list(dict.fromkeys(cd["architecture"]))
    head = ["Input"] + sum([[f"{a}: AUROC", "Change from RGB"] for a in archs], [])
    notes = ["Logistic-regression probe (L2) on the standardised penultimate features, camera (Nikon vs Canon) as target, fitted on train images and scored on the test split "
             "(2,442 images). Lower AUROC means the features carry less camera information. Mean over 3 seeds (RGB: Stage 1 seeds 0 to 2) with 95% patient-level "
             "cluster-bootstrap CIs (2,000 replicates; the same resample for every model, input and probe). The change from RGB is a paired difference with its CI.",
             f"{STAR} Holm-adjusted p < 0.05 for the change from RGB (3 inputs within architecture and probe). The small-sample probe was designated primary for H5b because the full probe "
             "is near the AUROC ceiling. Camera is a proxy for centre and also differs in resolution and field of view."]
    t = T("table14_paper", "Table 14. Camera predictability from penultimate features by input transform (referable-DR models).", head, [3.4, 3.3, 3.3, 3.3, 3.3], notes)
    t.nlabel = 1; t.portrait = True
    for letter, (kind, title) in zip("AB", KINDS):
        t.panel(f"{letter}. {title}")
        for prep in PREPS:
            r = [INPUT_LABEL[prep]]
            for arch in archs:
                x = cd[(cd["architecture"] == arch) & (cd["transform"] == prep) & (cd["probe"] == kind)].iloc[0]
                r.append(cell(x["estimate"], x["ci_lo"], x["ci_hi"], 3))
                if prep == "rgb":
                    r.append("reference")
                else:
                    d = dd[(dd["architecture"] == arch) & (dd["transform"] == prep) & (dd["probe"] == kind)].iloc[0]
                    r.append(cell(d["delta"], d["ci_lo"], d["ci_hi"], 3, mark=STAR if d["p_holm"] < 0.05 else ""))
            t.add(*r)
    write(t, out / "paper")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default=".")
    ap.add_argument("--sel", default=None); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--small_n", type=int, default=100); ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--root", default=None)
    ap.add_argument("--tables_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(a.sel or out / "stage3_selection.json")); tags = [sel["selected_cnn"], sel["vit"]]
    if a.tables_only:
        cd, dd = pd.read_csv(out / "stage3_table14_cells.csv"), pd.read_csv(out / "stage3_table14_delta.csv")
    else:
        cd, dd = analyse(a, tags, out)
    figure12(cd, dd, out); table14(cd, dd, out)
    print("\nCamera-probe AUROC (mean over seeds) and change from RGB; * Holm p < 0.05")
    for kind, title in KINDS:
        print(f"\n{title}")
        for arch in dict.fromkeys(cd["architecture"]):
            for prep in PREPS:
                x = cd[(cd["architecture"] == arch) & (cd["transform"] == prep) & (cd["probe"] == kind)].iloc[0]
                s = f"  {arch:16s} {prep:7s} {x['estimate']:.3f} ({x['ci_lo']:.3f}, {x['ci_hi']:.3f})"
                if prep != "rgb":
                    d = dd[(dd["architecture"] == arch) & (dd["transform"] == prep) & (dd["probe"] == kind)].iloc[0]
                    s += f"   change {d['delta']:+.3f} ({d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}) p_Holm {d['p_holm']:.3f}{STAR if d['p_holm'] < 0.05 else ''}"
                print(s)
    print("\nsaved stage3_probe_runs.csv, stage3_table14_cells.csv, stage3_table14_delta.csv, stage3_figure12.png/pdf, paper/table14_paper.* in", out)


if __name__ == "__main__":
    main()
