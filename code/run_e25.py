"""run_e25.py - launcher for the E2.5 single-camera runs (4 architectures x {Canon, Nikon} x 5 seeds = 40 runs).

Each run copies architecture, learning rate, weight decay, batch size, epochs, dropout, drop-path, pos_weight and image size
from the Stage 1 seed-0 run of the same architecture (C:/brset_runs/dr_<arch>_rgb_s0/config.json), so the only
difference from Stage 1 is the training camera. Finished runs (preds_test.csv exists) are skipped, so the script can be
stopped and restarted. Order: seed 0 for every architecture and camera first, then seed 1, ... so partial results are usable.

    !"{sys.executable}" run_e25.py --runs C:/brset_runs --dry            # list the commands only
    !"{sys.executable}" run_e25.py --runs C:/brset_runs                  # run everything
    (--archs resnet50 densenet121 ... / --seeds 0 1 / --cams Canon Nikon to run a subset)

Size-matched control (E2.5): --control trains Canon-only models on a patient-level subsample of Canon with the same number of
images and positives as the Nikon training set (4 architectures x 5 seeds = 20 runs; run names ..._trainCanonMatchNikon_s<seed>):
    !"{sys.executable}" run_e25.py --runs C:/brset_runs --control --dry
    !"{sys.executable}" run_e25.py --runs C:/brset_runs --control
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path

TAGS = ["resnet50", "densenet121", "efficientnet_b3", "vit_base_patch16_224"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--archs", nargs="+", default=TAGS, choices=TAGS)
    ap.add_argument("--cams", nargs="+", default=["Canon", "Nikon"], choices=["Canon", "Nikon"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--control", action="store_true", help="size-matched control: Canon subsampled to the size of the Nikon training set")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    jobs = []
    for s in a.seeds:
        for tag in a.archs:
            cfg = json.load(open(runs / f"dr_{tag}_rgb_s0" / "config.json"))
            for cam in (["Canon"] if a.control else a.cams):
                done = runs / f"dr_{tag}_rgb_train{cam}{'MatchNikon' if a.control else ''}_s{s}" / "preds_test.csv"
                cmd = [sys.executable, "-u", "train.py", "--arch", cfg["arch"], "--prep", "rgb", "--seed", str(s), "--train_cam", cam,
                       "--lr", str(cfg["lr"]), "--wd", str(cfg["wd"]), "--bs", str(cfg["bs"]), "--epochs", str(cfg["epochs"]),
                       "--drop", str(cfg["drop"]), "--drop_path", str(cfg["drop_path"]), "--size", str(cfg["size"]),
                       "--out", str(runs)] + (["--pos_weight"] if cfg.get("pos_weight") else []) + (["--match_to", "Nikon"] if a.control else [])
                jobs.append((done, cmd))
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already finished, {len(todo)} to run", flush=True)
    t0 = time.time()
    for n, (done, cmd) in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {' '.join(cmd[3:])}", flush=True)
        if a.dry:
            continue
        r = subprocess.run(cmd)
        print(f"  finished with code {r.returncode}; elapsed {(time.time() - t0) / 60:.0f} min", flush=True)
        if r.returncode != 0:
            print("  STOPPED: fix the error above, then run the same command again (finished runs are skipped)")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
