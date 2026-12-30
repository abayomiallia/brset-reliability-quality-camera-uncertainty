"""stage4_errors_camera.py - Stage 4, E4.2 by camera: error detection and uncertainty by camera (Canon, Nikon). Supplementary Table S5.

Same models, units, error definition and conventions as stage4_errors.py (Table 16 and 17): test split; an ERROR is a wrong decision at the model's own
validation-fixed 90%-sensitivity threshold; single model = mean over 5 seeds, ensembles = one object; 95% patient-level cluster bootstrap (2,000 replicates,
the same resample for every row). For each of three scores (single-model entropy, ensemble entropy, ensemble mutual information) and each group (all images,
Canon, Nikon) it reports images and errors, error rate, mean uncertainty, error-detection AUROC and AURC, plus the paired difference Nikon minus Canon
(error rate, mean uncertainty, error-detection AUROC). Error-detection AUROC and AURC are descriptive only (no CI) when a group has fewer than 30 errors;
the difference in AUROC is then also descriptive. Camera is a proxy for acquisition centre, and the two cameras differ in prevalence and quality mix, so
differences are not attributable to the camera alone. Differences are not adjusted for multiplicity (exploratory).

    !"{sys.executable}" stage4_errors_camera.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4
Writes stage4_tableS5_cells.csv, stage4_tableS5_delta.csv, paper/tableS5_paper.*   (--n_boot 50 for a quick test)
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper_tables import DAG, T, cell, write
from stage4_lib import METHOD_LABEL, SCORE_LABEL, aurc, auc, build_units, errors, load_split, pct, pval, resamples, units_of

COMBOS = [("single", "total"), ("ensemble", "total"), ("ensemble", "epi")]
GROUPS = ["all", "Canon", "Nikon"]
STATS = ["err_rate", "n_err", "mean_unc", "err_auroc", "aurc"]
MIN_ERR = 30


def unit_stats(u, score, y, masks, idx):
    out = np.full((len(masks), len(STATS)), np.nan)
    err, unc = errors(u, y)[idx], u[score][idx]
    for gi, m in enumerate(masks):
        sel = m[idx]
        if sel.sum() == 0:
            continue
        e, v = err[sel], unc[sel]
        out[gi, 0], out[gi, 1], out[gi, 2] = e.mean(), e.sum(), v.mean()
        if 0 < e.sum() < len(e):
            out[gi, 3], out[gi, 4] = auc(e, v), aurc(e, v)
        elif e.sum() == 0:
            out[gi, 4] = 0.0
    return out


def combo_stats(units, c, y, masks, idx):
    return np.stack([unit_stats(u, c[1], y, masks, idx) for u in units_of(units, c[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out or a.stage4); out.mkdir(parents=True, exist_ok=True); (out / "paper").mkdir(exist_ok=True)
    val, test = load_split(a.stage4, "val"), load_split(a.stage4, "test")
    units = build_units(val, test)
    y = test["y"].astype(int)
    cam = pd.Series(test["camera_name"]).astype(str).str.strip().str.split().str[0].str.capitalize().values
    assert set(cam) == {"Canon", "Nikon"}, f"unexpected cameras {set(cam)}"
    masks = [np.ones(len(y), bool), cam == "Canon", cam == "Nikon"]
    nimg = [int(m.sum()) for m in masks]; npos = [int(y[m].sum()) for m in masks]
    print(f"test: {len(y)} images; Canon {nimg[1]} images ({npos[1]} positives), Nikon {nimg[2]} images ({npos[2]} positives)")
    point = {c: combo_stats(units, c, y, masks, np.arange(len(y))) for c in COMBOS}
    rep = np.zeros((a.n_boot, len(COMBOS), len(GROUPS), len(STATS)))
    with np.errstate(all="ignore"):
        for b, idx in enumerate(resamples(test["patient_id"], a.n_boot, a.seed)):
            for ci, c in enumerate(COMBOS):
                rep[b, ci] = np.nanmean(combo_stats(units, c, y, masks, idx), 0)
            if (b + 1) % 250 == 0:
                print(f"  bootstrap {b + 1}/{a.n_boot}", flush=True)
    cells, deltas = [], []
    for ci, c in enumerate(COMBOS):
        pu = point[c]
        for gi, g in enumerate(GROUPS):
            ne = float(np.nanmean(pu[:, gi, 1]))
            cells.append(dict(method=c[0], score=c[1], group=g, stat="n_img", estimate=nimg[gi], ci_lo=np.nan, ci_hi=np.nan, descriptive_only=False, mean_errors=ne, n_pos=npos[gi]))
            for si, s in enumerate(STATS):
                est = float(np.nanmean(pu[:, gi, si]))
                desc = s in ("err_auroc", "aurc") and ne < MIN_ERR
                lo, hi = (np.nan, np.nan) if (desc or s == "n_err") else pct(rep[:, ci, gi, si])
                cells.append(dict(method=c[0], score=c[1], group=g, stat=s, estimate=est, ci_lo=lo, ci_hi=hi, descriptive_only=desc, mean_errors=ne, n_pos=npos[gi]))
        for s in ("err_rate", "mean_unc", "err_auroc"):
            si = STATS.index(s)
            d = rep[:, ci, 2, si] - rep[:, ci, 1, si]
            est = float(np.nanmean(pu[:, 2, si]) - np.nanmean(pu[:, 1, si]))
            desc = s == "err_auroc" and min(np.nanmean(pu[:, 1, 1]), np.nanmean(pu[:, 2, 1])) < MIN_ERR
            lo, hi = (np.nan, np.nan) if desc else pct(d)
            p = np.nan if desc else pval(d)
            deltas.append(dict(method=c[0], score=c[1], stat=s, delta=est, ci_lo=lo, ci_hi=hi, p_raw=p, descriptive_only=desc))
    cd, dd = pd.DataFrame(cells), pd.DataFrame(deltas)
    cd.to_csv(out / "stage4_tableS5_cells.csv", index=False); dd.to_csv(out / "stage4_tableS5_delta.csv", index=False)

    name = lambda c: f"{METHOD_LABEL[c[0]]}, {SCORE_LABEL[c[1]]}"
    g = lambda c, gr, s: cd[(cd["method"] == c[0]) & (cd["score"] == c[1]) & (cd["group"] == gr) & (cd["stat"] == s)].iloc[0]
    notes = ["Test split, referable diabetic retinopathy, EfficientNet-B3 with green-channel input. Same models and conventions as Tables 16 and 17: an error is a wrong decision at "
             "the validation-fixed 90%-sensitivity threshold of the model concerned; single model: mean over 5 seeds; 95% patient-level cluster-bootstrap CIs (2,000 replicates). "
             "Mean uncertainty in nats x 100. Last row of each panel: Nikon minus Canon, paired on the same resample.",
             f"{DAG} Fewer than {MIN_ERR} errors: error-detection AUROC and AURC are descriptive only (no CI). Camera is a proxy for acquisition centre, and the cameras differ in prevalence "
             f"and image-quality mix (positives: Canon {npos[1]}, Nikon {npos[2]}), so differences cannot be attributed to the camera alone. No adjustment for multiplicity (exploratory)."]
    t = T("tableS5_paper", "Table S5. Uncertainty and error detection by camera.",
          ["Group", "Images / errors", "Error rate, %", "Mean uncertainty (nats x 100)", "Error-detection AUROC", "AURC (x100)"], [3.0, 2.3, 2.5, 3.6, 3.6, 3.0], notes)
    t.nlabel = 1; t.portrait = True
    for letter, c in zip("ABC", COMBOS):
        t.panel(f"{letter}. {name(c)}")
        for gr in ("all", "Canon", "Nikon"):
            x = {s: g(c, gr, s) for s in ("n_img", "n_err", "err_rate", "mean_unc", "err_auroc", "aurc")}
            t.add("All images" if gr == "all" else gr, f"{x['n_img']['estimate']:,.0f} / {x['n_err']['estimate']:.0f}",
                  cell(x["err_rate"]["estimate"] * 100, x["err_rate"]["ci_lo"] * 100, x["err_rate"]["ci_hi"] * 100, 2),
                  cell(x["mean_unc"]["estimate"] * 100, x["mean_unc"]["ci_lo"] * 100, x["mean_unc"]["ci_hi"] * 100, 2),
                  cell(x["err_auroc"]["estimate"], x["err_auroc"]["ci_lo"], x["err_auroc"]["ci_hi"], 3, desc=bool(x["err_auroc"]["descriptive_only"])),
                  cell(x["aurc"]["estimate"] * 100, x["aurc"]["ci_lo"] * 100, x["aurc"]["ci_hi"] * 100, 2, desc=bool(x["aurc"]["descriptive_only"])))
        d = {s: dd[(dd["method"] == c[0]) & (dd["score"] == c[1]) & (dd["stat"] == s)].iloc[0] for s in ("err_rate", "mean_unc", "err_auroc")}
        t.add("Nikon minus Canon", "",
              cell(d["err_rate"]["delta"] * 100, d["err_rate"]["ci_lo"] * 100, d["err_rate"]["ci_hi"] * 100, 2),
              cell(d["mean_unc"]["delta"] * 100, d["mean_unc"]["ci_lo"] * 100, d["mean_unc"]["ci_hi"] * 100, 2),
              cell(d["err_auroc"]["delta"], d["err_auroc"]["ci_lo"], d["err_auroc"]["ci_hi"], 3, desc=bool(d["err_auroc"]["descriptive_only"])), "")
    write(t, out / "paper")

    print("\nBy camera (error rate %, mean uncertainty, error-detection AUROC, AURC x100)")
    for c in COMBOS:
        for gr in GROUPS:
            x = {s: g(c, gr, s) for s in ("n_err", "err_rate", "mean_unc", "err_auroc", "aurc")}
            print(f"  {name(c):52s} {gr:6s} errors {x['n_err']['estimate']:5.1f}  rate {x['err_rate']['estimate'] * 100:5.2f} ({x['err_rate']['ci_lo'] * 100:5.2f}, {x['err_rate']['ci_hi'] * 100:5.2f})  "
                  f"unc {x['mean_unc']['estimate'] * 100:6.3f}  AUROC {x['err_auroc']['estimate']:.3f} ({x['err_auroc']['ci_lo']:.3f}, {x['err_auroc']['ci_hi']:.3f})  AURC {x['aurc']['estimate'] * 100:.2f}")
        for s in ("err_rate", "mean_unc", "err_auroc"):
            r = dd[(dd["method"] == c[0]) & (dd["score"] == c[1]) & (dd["stat"] == s)].iloc[0]
            sc = 100 if s != "err_auroc" else 1
            print(f"  {'':52s} Nikon - Canon {s:9s} {r['delta'] * sc:+8.3f} ({r['ci_lo'] * sc:+8.3f}, {r['ci_hi'] * sc:+8.3f})")
    print("\nsaved Table S5 files in", out)


if __name__ == "__main__":
    main()
