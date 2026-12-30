"""stage4_uncertainty.py - Stage 4, step 1: float32 predictions of the Stage 3 winner for every uncertainty method (GPU).

Model: the Stage 3 winner (stage3_winner.json), 5 seeds (0 to 4). For the validation and test splits it saves, per seed,
  det_logit [S, N]      deterministic float32 forward pass (model.eval()), stored as float64
  mc_logit  [S, T, N]   T = 30 Monte Carlo passes with Dropout 0.3 and stochastic depth ON and BatchNorm in eval mode
LOGITS are stored, not probabilities: probabilities of confident images saturate (sigmoid rounds to exactly 1.0 above about 17 in
float32) and create artificial ties in every uncertainty ranking. All uncertainty measures are computed from these arrays in float64.

Why not the older uncertainty.py: it used bf16 autocast (about 3 significant digits, many artificial ties) and switched on only
nn.Dropout and DropPath modules, so the functional dropout of timm's EfficientNet head (F.dropout, active only when the model is in
training mode) stayed OFF. Here the model is put in train() mode and every BatchNorm layer is put back to eval(), which switches on
all dropout paths and stochastic depth and nothing else.

Safeguards, printed and saved to <out>/unc_check.csv:
  * rows/image ids of every split equal those of the saved preds_<split>.csv of seed 0 (and of each seed);
  * the deterministic logits reproduce the logits saved at the end of training (max absolute difference per seed; expected about 1e-3
    or less from GPU non-determinism);
  * dropout is really active: the standard deviation of the logit over the MC passes must be above 0 for a positive share of images.
Files: <out>/unc_val.npz and <out>/unc_test.npz (arrays above plus image_id, patient_id, y, low_quality, camera_name, lq_* flags).

    !"{sys.executable}" stage4_uncertainty.py --runs C:/brset_runs --out C:/brset_runs/stage4
Quick test first (one seed, 3 passes, separate folder):
    !"{sys.executable}" stage4_uncertainty.py --runs C:/brset_runs --out C:/brset_runs/stage4_test --seeds 0 --T 3
Needs the BRSET_* environment variables and the GPU. Full run: 5 seeds x 31 forward passes x (2,440 + 2,442) images in float32.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd


def mc_mode(model):
    """Dropout and stochastic depth ON, BatchNorm in eval mode."""
    from torch.nn.modules.batchnorm import _BatchNorm
    model.train()
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            m.eval()
    n_drop = sum(m.__class__.__name__ in ("Dropout", "DropPath") for m in model.modules())
    return n_drop


def main():
    import timm, torch
    from torch.utils.data import DataLoader
    from data import Cfg, attach_split, load_labels, make_ds
    from train import build_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="stage4")
    ap.add_argument("--winner", default=None, help="stage3_winner.json (default <runs>/stage2/stage3_winner.json)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--T", type=int, default=30); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--root", default=None)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    win = json.load(open(a.winner or runs / "stage2" / "stage3_winner.json"))
    tag, prep = win["winner_tag"], win["winner_transform"]
    base = f"dr_{tag}_{prep}"
    print(f"Stage 3 winner: {win['winner_architecture']} with {prep} input (selected {win['date']}); runs {base}_s{a.seeds}; T = {a.T}")
    dev = "cuda"
    cfgs = {s: json.load(open(runs / f"{base}_s{s}" / "config.json")) for s in a.seeds}
    c0 = cfgs[a.seeds[0]]
    for s, c in cfgs.items():
        diff = {k: (c0.get(k), c.get(k)) for k in ("arch", "lr", "wd", "bs", "epochs", "drop", "drop_path", "size", "prep") if c0.get(k) != c.get(k)}
        assert not diff, f"seed {s} configuration differs from seed {a.seeds[0]}: {diff}"
        assert (runs / f"{base}_s{s}" / "best.pt").exists(), f"missing checkpoint {base}_s{s}"
    cfg = Cfg(root=a.root, size=c0["size"], dr_threshold=c0["dr_threshold"]) if a.root else Cfg(size=c0["size"], dr_threshold=c0["dr_threshold"])
    df = attach_split(load_labels(cfg), cfg)
    labels = c0["label_cols"]; assert len(labels) == 1, "Stage 4 is defined for the primary binary task"
    check = []
    for split in ("val", "test"):
        det, mc = [], []
        ref = None
        for s in a.seeds:
            saved = pd.read_csv(runs / f"{base}_s{s}" / f"preds_{split}.csv")
            model = build_model(c0["arch"], 1, cfg.size, c0["drop"], c0["drop_path"], pretrained=False).to(dev)
            model.load_state_dict(torch.load(runs / f"{base}_s{s}" / "best.pt", map_location=dev))
            dc = timm.data.resolve_data_config({}, model=model)
            ds = make_ds(df, cfg, split, labels, prep, dc["mean"], dc["std"])
            dl = DataLoader(ds, a.bs, shuffle=False, num_workers=a.workers)
            rows = np.asarray(ds.rows)
            ids = df.loc[rows, "image_id"].values
            assert (ids == saved["image_id"].values).all(), f"image order differs from preds_{split}.csv of seed {s}"
            if ref is None:
                ref = rows
            assert (rows == ref).all()
            t0 = time.time()
            model.eval(); L, Y = [], []
            with torch.no_grad():
                for x, y, _ in dl:
                    L.append(model(x.to(dev, non_blocking=True)).float().cpu()); Y.append(y)
            d = torch.cat(L).numpy()[:, 0].astype(np.float64); y = torch.cat(Y).numpy()[:, 0]
            diff = float(np.abs(d - saved["logit_0"].values).max())
            n_drop = mc_mode(model)
            torch.manual_seed(12345 + s)
            P = np.zeros((a.T, len(rows)), np.float64)
            with torch.no_grad():
                i = 0
                for x, _, _ in dl:
                    x = x.to(dev, non_blocking=True)
                    for t in range(a.T):
                        P[t, i:i + len(x)] = model(x).float().cpu().numpy()[:, 0]
                    i += len(x)
            sd = P.std(0)
            check.append(dict(split=split, seed=s, n=len(rows), max_abs_logit_diff_vs_saved=diff, n_dropout_modules=n_drop,
                              mc_logit_sd_mean=float(sd.mean()), share_images_mc_sd_positive=float((sd > 0).mean()),
                              distinct_det_logits=int(len(np.unique(d))), seconds=round(time.time() - t0)))
            print(f"{split} seed {s}: det vs saved max |diff| {diff:.2e}; MC logit SD mean {sd.mean():.4f} "
                  f"({(sd > 0).mean():.0%} of images vary); {n_drop} Dropout/DropPath modules; {time.time() - t0:.0f} s", flush=True)
            det.append(d); mc.append(P)
            del model; torch.cuda.empty_cache()
        meta = df.loc[ref, ["image_id", "patient_id", "camera_name", "low_quality", "lq_focus", "lq_illum", "lq_field", "lq_artifact"]]
        np.savez(out / f"unc_{split}.npz", rows=ref, y=y.astype(int), det_logit=np.stack(det), mc_logit=np.stack(mc), seeds=np.array(a.seeds),
                 T=a.T, **{k: meta[k].values for k in meta.columns})
    ck = pd.DataFrame(check); ck.to_csv(out / "unc_check.csv", index=False)
    print("\n" + ck.round(5).to_string(index=False))
    bad = ck[(ck.max_abs_logit_diff_vs_saved > 0.05) | (ck.share_images_mc_sd_positive < 0.5)]
    print("\nChecks:", "OK" if bad.empty else "PROBLEM, see rows below\n" + bad.to_string(index=False))
    print(f"saved unc_val.npz, unc_test.npz and unc_check.csv in {out}")


if __name__ == "__main__":
    main()
