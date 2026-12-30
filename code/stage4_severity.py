"""stage4_severity.py - Stage 4, E4.3: uncertainty as a quality detector, and its relationship with synthetic severity (Supplementary Table S8, figure).

Design (fixed before running)
  Models   : the Stage 3 winner (stage3_winner.json), 5 seeds, deterministic float32 forward pass; logits stored as float64.
             Uncertainty measures as in Stage 4: single-model predictive entropy (mean over the 5 seeds), ensemble predictive entropy and ensemble
             mutual information. MC dropout is NOT run here (it showed no advantage in Stage 4 and would multiply the GPU time by 30).
  Images   : the high-quality TEST images (the same 2,139 images and the same degradations as Table 11 / stage2_degrade.py: blur, illumination, noise,
             severities 1 to 5, parameters imported from stage2_degrade.py). Degradation is applied to the cached 384 px RGB image, then the winner's
             input transform (green channel replicated to 3 channels) and the usual normalisation, exactly as the models were trained.
  Native   : the native test split, from unc_test.npz (all 2,442 images, 303 low quality).
  Outputs  :
    (a) native detector: AUROC of each uncertainty score for separating low-quality from high-quality images (test), 95% patient-level CI;
        mean uncertainty in high-quality and low-quality images and their difference.
    (b) synthetic dose-response: mean uncertainty at severity 0 (clean) to 5 per degradation type, change from clean with 95% CI, and the least-squares
        slope of mean uncertainty against severity (0 to 5), per replicate.
    (c) synthetic detector: AUROC of each score for separating degraded (severity k) from the clean versions of the same images.
    (d) native comparison: the native low-minus-high gap in mean uncertainty next to the synthetic changes from clean (descriptive; the native and
        synthetic gaps come from different images and are not strictly comparable).
  Bootstrap: patient-level cluster bootstrap (2,000 replicates, seed 0), the same resample for every row.
  Image alignment is checked by image_id against unc_test.npz. The clean logits are checked against the saved deterministic logits with a tolerance (median |diff| < 0.01, max < 0.1):
  the first run gave median about 0.005 and max 0.059 (GPU-side normalisation vs data-loader normalisation); the inputs were verified identical (0 of 2,139 images differ).

Steps (resumable):
    !"{sys.executable}" stage4_severity.py --runs C:/brset_runs --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4/severity            (GPU inference + analysis)
    !"{sys.executable}" stage4_severity.py --stage4 C:/brset_runs/stage4 --out C:/brset_runs/stage4/severity --analysis_only            (analysis only)
Needs the BRSET_* environment variables for inference (BRSET_CACHE gives the cache folder). Writes sev_logits/*.npy, stage4_tableS8_*.csv, paper/tableS8_paper.*, paper/tableS9_paper.* (referable-DR AUROC by severity), stage4_severity_figure.png/pdf.
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd

from paper_tables import DAG, T, cell, write
from stage2_degrade import CONDS, GRID, TYPES, clabel, cname, degrade
from stage4_lib import auc, decompose_logits, load_split, pct, pval, patient_groups

SCORES = [("single", "Single model, predictive entropy"), ("ens_total", "Ensemble, predictive entropy"), ("ens_epi", "Ensemble, mutual information")]
SEV = np.arange(6)


def scores(L):
    """L [S, N] logits -> dict of [N] uncertainty arrays (single = mean over seeds of per-seed entropy)."""
    S = L.shape[0]
    single = np.mean([decompose_logits(L[s][None])[1] for s in range(S)], 0)
    _, tot, epi = decompose_logits(L)
    return {"single": single, "ens_total": tot, "ens_epi": epi}


def inference(a, ids_hq):
    import timm, torch
    from data import TRANSFORMS, Cfg, attach_split, load_labels
    from train import build_model
    runs, out = Path(a.runs), Path(a.out) / "sev_logits"; out.mkdir(parents=True, exist_ok=True)
    win = json.load(open(a.winner or runs / "stage2" / "stage3_winner.json"))
    tag, prep = win["winner_tag"], win["winner_transform"]
    assert prep in TRANSFORMS, prep
    tf = TRANSFORMS[prep]; base = f"dr_{tag}_{prep}"
    cfgs = {s: json.load(open(runs / f"{base}_s{s}" / "config.json")) for s in range(5)}
    c0 = cfgs[0]
    cfg = Cfg(root=a.root, size=c0["size"], dr_threshold=c0["dr_threshold"]) if a.root else Cfg(size=c0["size"], dr_threshold=c0["dr_threshold"])
    df = attach_split(load_labels(cfg), cfg)
    pos = pd.Series(np.arange(len(df)), index=df["image_id"].values)
    rows = pos.loc[ids_hq].values
    cache = os.path.join(os.environ.get("BRSET_CACHE", "brset_cache"), f"rgb_{cfg.size}.npy")
    x = np.load(cache, mmap_mode="r")
    basearr = np.stack([np.asarray(x[r]) for r in rows])
    print(f"{len(rows)} high-quality test images, winner {win['winner_architecture']} ({prep}); RGB array {basearr.nbytes / 1e9:.2f} GB")
    dev = "cuda"; models = []
    for s in range(5):
        m = build_model(c0["arch"], 1, cfg.size, c0["drop"], c0["drop_path"], pretrained=False).to(dev)
        m.load_state_dict(torch.load(runs / f"{base}_s{s}" / "best.pt", map_location=dev)); m.eval()
        dc = timm.data.resolve_data_config({}, model=m)
        models.append((m, torch.tensor(dc["mean"], device=dev).view(1, 3, 1, 1), torch.tensor(dc["std"], device=dev).view(1, 3, 1, 1)))

    @torch.no_grad()
    def infer(model, mean, std, arr):
        res = []
        for i in range(0, len(arr), a.bs):
            xb = torch.from_numpy(arr[i:i + a.bs]).to(dev).permute(0, 3, 1, 2).float() / 255.0
            res.append(model((xb - mean) / std).float().cpu())
        return torch.cat(res).numpy()[:, 0].astype(np.float64)

    t0 = time.time()
    for c in CONDS:
        f = out / f"{cname(c)}.npy"
        if f.exists():
            continue
        arr = basearr if c[0] == "clean" else np.stack([degrade(basearr[i], c[0], c[1], rows[i]) for i in range(len(basearr))])
        arr = np.stack([tf(arr[i]) for i in range(len(arr))])
        L = np.stack([infer(m, mu, sd, arr) for m, mu, sd in models]); np.save(f, L)
        print(f"  {clabel(c)} done ({time.time() - t0:.0f}s)", flush=True)


def wmean(v, w, m):
    return float((w * v * m).sum() / (w * m).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--stage4", default="stage4"); ap.add_argument("--out", default="stage4_severity")
    ap.add_argument("--winner", default=None); ap.add_argument("--root", default=None)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--analysis_only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); (out / "paper").mkdir(parents=True, exist_ok=True)
    test = load_split(a.stage4, "test")
    N = len(test["y"]); lq = test["low_quality"].astype(int); hq = np.where(lq == 0)[0]
    ids = np.asarray(test["image_id"]); pid = np.asarray(test["patient_id"])
    if not a.analysis_only:
        inference(a, ids[hq])
    # ---- load logits, align to the full test array
    LG = {}
    for c in CONDS:
        f = out / "sev_logits" / f"{cname(c)}.npy"
        assert f.exists(), f"missing {f}; run without --analysis_only on the GPU machine"
        LG[c] = np.load(f)
    dd = np.abs(LG[CONDS[0]] - test["det_logit"][:, hq])
    print(f"check: clean logits vs saved deterministic logits over 5 seeds x {len(hq)} images: median |diff| {np.median(dd):.5f}, 99th percentile {np.percentile(dd, 99):.4f}, max {dd.max():.4f}")
    # tolerance: this script normalises on the GPU, Stage 4 in the data loader; inputs were verified identical (green cache = green channel of the RGB cache)
    assert np.median(dd) < 0.01 and dd.max() < 0.1, "clean logits do not reproduce the saved ones: image order or transform differs"
    nat = scores(test["det_logit"])
    syn = {c: scores(LG[c]) for c in CONDS}
    pens = {c: decompose_logits(LG[c])[0] for c in CONDS}
    yhq = test["y"][hq].astype(int)
    w_all = lambda idx: np.bincount(idx, minlength=N).astype(float)
    ishq = np.zeros(N, float); ishq[hq] = 1
    lqm = lq.astype(float); hqm = 1 - lqm
    pos_in_hq = {int(g): i for i, g in enumerate(hq)}
    def point_and_rep(w):
        """-> dict of named statistics for weights w (length N)"""
        r = {}
        for sk, _ in SCORES:
            r[f"nat_hq|{sk}"] = wmean(nat[sk], w, hqm); r[f"nat_lq|{sk}"] = wmean(nat[sk], w, lqm)
            r[f"nat_gap|{sk}"] = r[f"nat_lq|{sk}"] - r[f"nat_hq|{sk}"]
            r[f"nat_auroc|{sk}"] = wauc(lq, nat[sk], w)
            wh = w[hq]
            means = {}
            for c in CONDS:
                means[c] = float((wh * syn[c][sk]).sum() / wh.sum())
                if c[0] != "clean":
                    r[f"mean|{sk}|{c[0]}|{c[1]}"] = means[c]
                    r[f"change|{sk}|{c[0]}|{c[1]}"] = means[c] - means[CONDS[0]]
                    r[f"auroc|{sk}|{c[0]}|{c[1]}"] = wauc_pair(syn[c][sk], syn[CONDS[0]][sk], wh)
            r[f"mean|{sk}|clean|0"] = means[CONDS[0]]
            for t in TYPES:
                ys = np.array([means[CONDS[0]]] + [means[(t, k)] for k in range(1, 6)])
                r[f"slope|{sk}|{t}"] = float(np.polyfit(SEV, ys, 1)[0])
        wh = w[hq]
        a0 = wauc(yhq, pens[CONDS[0]], wh); r["dr_auroc|clean|0"] = a0
        for c in CONDS[1:]:
            ac = wauc(yhq, pens[c], wh)
            r[f"dr_auroc|{c[0]}|{c[1]}"] = ac; r[f"dr_change|{c[0]}|{c[1]}"] = ac - a0
        return r
    def wauc(y, s, w):
        # weighted (resample-count) AUROC via sorting; weights are integer counts
        m = w > 0; y, s, w = y[m], s[m], w[m]
        o = np.argsort(s, kind="stable"); y, s, w = y[o], s[o], w[o]
        P = (w * (y == 1)).sum(); Nn = (w * (y == 0)).sum()
        if P == 0 or Nn == 0:
            return np.nan
        # midrank handling of ties
        uniq, inv = np.unique(s, return_inverse=True)
        wp = np.bincount(inv, weights=w * (y == 1)); wn = np.bincount(inv, weights=w * (y == 0))
        cumn = np.cumsum(wn) - wn
        return float((wp * (cumn + 0.5 * wn)).sum() / (P * Nn))
    def wauc_pair(deg, clean, wh):
        y = np.r_[np.ones(len(deg)), np.zeros(len(clean))]; s = np.r_[deg, clean]; w = np.r_[wh, wh]
        return wauc(y, s, w)
    t0 = time.time()
    point = point_and_rep(np.ones(N))
    keys = list(point)
    rep = np.full((a.n_boot, len(keys)), np.nan)
    from stage4_lib import resamples
    for b, idx in enumerate(resamples(pid, a.n_boot, a.seed)):
        r = point_and_rep(w_all(idx)); rep[b] = [r[k] for k in keys]
        if (b + 1) % 250 == 0:
            print(f"  bootstrap {b + 1}/{a.n_boot} ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for j, k in enumerate(keys):
        lo, hi = pct(rep[:, j]); rows.append(dict(stat=k, estimate=point[k], ci_lo=lo, ci_hi=hi, p_raw=pval(rep[:, j]) if k.split("|")[0] in ("change", "slope", "nat_gap", "dr_change") else np.nan))
    cd = pd.DataFrame(rows); cd.to_csv(out / "stage4_tableS8_cells.csv", index=False)
    g = lambda k: cd[cd["stat"] == k].iloc[0]
    n_hq, n_lq, npos_lq = len(hq), int(lq.sum()), int(test["y"][lq == 1].sum())
    nats = "nats x 100"

    notes = [f"Stage 3 winner (5 seeds, deterministic float32 logits), test split. Native: all {N:,} test images ({n_lq} low quality, {npos_lq} positives among them). "
             f"Synthetic: the {n_hq:,} high-quality test images degraded as in Table 11 (severity 0 = clean, 1 to 5 = mild to severe). Uncertainty in {nats}. "
             "95% patient-level cluster-bootstrap CIs (2,000 replicates, same resample for every row). Slope = least-squares slope of mean uncertainty on severity 0 to 5, "
             "per replicate; change = mean uncertainty at severity k minus clean (paired, same images).",
             f"{DAG} Exploratory: no multiplicity adjustment, and no registered threshold. The native and synthetic gaps come from different images and are not strictly comparable. "
             "Detector AUROC: probability that a randomly chosen degraded (or low-quality) image has higher uncertainty than a randomly chosen clean (or high-quality) one; "
             "synthetic AUROC compares each image with its own clean version, pooled over images."]
    t = T("tableS8_paper", "Table S8. Uncertainty as a quality detector and its relationship with synthetic severity.",
          ["Condition", "Mean uncertainty (nats x 100)", "Change from clean", "Detector AUROC"], [4.0, 3.6, 3.6, 3.4], notes)
    t.nlabel = 1; t.portrait = True
    for letter, (sk, sl) in zip("ABC", SCORES):
        t.panel(f"{letter}. {sl}")
        h, l, gp, au = g(f"nat_hq|{sk}"), g(f"nat_lq|{sk}"), g(f"nat_gap|{sk}"), g(f"nat_auroc|{sk}")
        t.add(f"Native high quality ({n_hq:,} images)", cell(h.estimate * 100, h.ci_lo * 100, h.ci_hi * 100, 2), "", "")
        t.add(f"Native low quality ({n_lq} images)", cell(l.estimate * 100, l.ci_lo * 100, l.ci_hi * 100, 2),
              cell(gp.estimate * 100, gp.ci_lo * 100, gp.ci_hi * 100, 2), cell(au.estimate, au.ci_lo, au.ci_hi, 3))
        c0 = g(f"mean|{sk}|clean|0")
        t.add("Synthetic, clean (severity 0)", cell(c0.estimate * 100, c0.ci_lo * 100, c0.ci_hi * 100, 2), "", "")
        for ty in TYPES:
            t.sub(GRID[ty]["title"])
            for k in range(1, 6):
                m, ch, au = g(f"mean|{sk}|{ty}|{k}"), g(f"change|{sk}|{ty}|{k}"), g(f"auroc|{sk}|{ty}|{k}")
                t.add(f"Severity {k}", cell(m.estimate * 100, m.ci_lo * 100, m.ci_hi * 100, 2),
                      cell(ch.estimate * 100, ch.ci_lo * 100, ch.ci_hi * 100, 2), cell(au.estimate, au.ci_lo, au.ci_hi, 3))
            s = g(f"slope|{sk}|{ty}")
            t.add("Slope per severity step", "", cell(s.estimate * 100, s.ci_lo * 100, s.ci_hi * 100, 2), "")
    write(t, out / "paper")

    n_pos_hq = int(yhq.sum())
    t9 = T("tableS9_paper", "Table S9. Referable-DR discrimination of the winner ensemble under synthetic degradation.",
           ["Condition", "AUROC", "Change from clean"], [4.5, 4.0, 4.0],
           [f"Stage 3 winner, 5-seed ensemble, {n_hq:,} high-quality test images ({n_pos_hq} positives), same degradations as Table S8 (severity 0 = clean). "
            "Change = AUROC at severity k minus clean AUROC (paired, same images; 95% patient-level cluster-bootstrap CIs, 2,000 replicates). No multiplicity adjustment (exploratory). "
            "Unlike Table 11, which used the four RGB models, this table uses the winner with green-channel input."])
    t9.nlabel = 1; t9.portrait = True
    c0 = g("dr_auroc|clean|0"); t9.add("Clean (severity 0)", cell(c0.estimate, c0.ci_lo, c0.ci_hi, 3), "")
    for ty in TYPES:
        t9.sub(GRID[ty]["title"])
        for k in range(1, 6):
            x, d = g(f"dr_auroc|{ty}|{k}"), g(f"dr_change|{ty}|{k}")
            t9.add(f"Severity {k}", cell(x.estimate, x.ci_lo, x.ci_hi, 3), cell(d.estimate, d.ci_lo, d.ci_hi, 3))
    write(t9, out / "paper")
    print("\nReferable-DR AUROC (95% CI) and change from clean, ensemble, high-quality test images")
    c0 = g("dr_auroc|clean|0"); print(f"  clean         {c0.estimate:.3f} ({c0.ci_lo:.3f}, {c0.ci_hi:.3f})")
    for ty in TYPES:
        for k in range(1, 6):
            x, d = g(f"dr_auroc|{ty}|{k}"), g(f"dr_change|{ty}|{k}")
            print(f"  {ty:13s} {k}  {x.estimate:.3f} ({x.ci_lo:.3f}, {x.ci_hi:.3f})   change {d.estimate:+.3f} ({d.ci_lo:+.3f}, {d.ci_hi:+.3f})  p {d.p_raw:.4f}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    sk = "ens_total"
    for ax, ty in zip(axes, TYPES):
        ys = [g(f"mean|{sk}|clean|0")] + [g(f"mean|{sk}|{ty}|{k}") for k in range(1, 6)]
        ax.errorbar(SEV, [y.estimate * 100 for y in ys], yerr=[[(y.estimate - y.ci_lo) * 100 for y in ys], [(y.ci_hi - y.estimate) * 100 for y in ys]], fmt="o-", ms=3, lw=1, capsize=2)
        for nm, ls in (("nat_hq", ":"), ("nat_lq", "--")):
            ax.axhline(g(f"{nm}|{sk}").estimate * 100, color="grey", ls=ls, lw=1)
        ax.set_title(GRID[ty]["title"]); ax.set_xlabel("Severity (0 = clean)")
    axes[0].set_ylabel("Mean ensemble entropy (nats x 100)")
    axes[0].text(0.02, 0.97, "dotted: native high quality\ndashed: native low quality", transform=axes[0].transAxes, va="top", fontsize=6)
    fig.tight_layout(); fig.savefig(out / "stage4_severity_figure.png", dpi=250); fig.savefig(out / "stage4_severity_figure.pdf"); plt.close(fig)

    print("\nNative detector (test): mean uncertainty x100 high / low, gap, AUROC for low quality")
    for sk, sl in SCORES:
        h, l, gp, au = g(f"nat_hq|{sk}"), g(f"nat_lq|{sk}"), g(f"nat_gap|{sk}"), g(f"nat_auroc|{sk}")
        print(f"  {sl:36s} {h.estimate * 100:6.3f} / {l.estimate * 100:6.3f}  gap {gp.estimate * 100:+6.3f} ({gp.ci_lo * 100:+6.3f}, {gp.ci_hi * 100:+6.3f})  AUROC {au.estimate:.3f} ({au.ci_lo:.3f}, {au.ci_hi:.3f})")
    print("\nSynthetic (ensemble entropy x100): clean, severities 1..5, slope per step, AUROC at severity 5")
    for ty in TYPES:
        sk = "ens_total"
        m = [g(f"mean|{sk}|clean|0").estimate * 100] + [g(f"mean|{sk}|{ty}|{k}").estimate * 100 for k in range(1, 6)]
        s = g(f"slope|{sk}|{ty}"); au = g(f"auroc|{sk}|{ty}|5")
        print(f"  {ty:13s} " + " ".join(f"{v:6.3f}" for v in m) + f"  slope {s.estimate * 100:+.3f} ({s.ci_lo * 100:+.3f}, {s.ci_hi * 100:+.3f})  AUROC sev5 {au.estimate:.3f}")
    print("\nsaved Table S8 files and figure in", out)


if __name__ == "__main__":
    main()
