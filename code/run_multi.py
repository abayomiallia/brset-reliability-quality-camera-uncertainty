"""run_multi.py - launcher for the multi-label benchmark (E1.2, Table 4): findings with >= 100 training positives.

ResNet-50 multi-label runs (5 seeds) already exist. This launches the other three architectures (3 x 5 = 15 runs).
Each run copies weight decay, batch size, epochs, dropout, drop-path and image size from the existing multi-label ResNet-50
seed-0 run (multi_resnet50_rgb_s0/config.json), and the learning rate from the Stage 1 seed-0 run of the same architecture
(dr_<arch>_rgb_s0/config.json, the frozen rate). No separate learning-rate search is done for the multi-label task.
Finished runs (preds_test.csv exists) are skipped; order is seed-major so partial results are usable.

    !"{sys.executable}" run_multi.py --runs C:/brset_runs --dry
    !"{sys.executable}" run_multi.py --runs C:/brset_runs
    (--archs densenet121 ... / --seeds 0 1 to run a subset)
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path

TAGS = ["resnet50", "densenet121", "efficientnet_b3", "vit_base_patch16_224"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--archs", nargs="+", default=TAGS[1:], choices=TAGS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    base = json.load(open(runs / "multi_resnet50_rgb_s0" / "config.json"))
    jobs = []
    for s in a.seeds:
        for tag in a.archs:
            dr = json.load(open(runs / f"dr_{tag}_rgb_s0" / "config.json"))
            done = runs / f"multi_{tag}_rgb_s{s}" / "preds_test.csv"
            cmd = [sys.executable, "-u", "train.py", "--task", "multi", "--arch", dr["arch"], "--prep", "rgb", "--seed", str(s),
                   "--lr", str(dr["lr"]), "--wd", str(base["wd"]), "--bs", str(base["bs"]), "--epochs", str(base["epochs"]),
                   "--drop", str(base["drop"]), "--drop_path", str(base["drop_path"]), "--size", str(base["size"]),
                   "--out", str(runs)] + (["--pos_weight"] if base.get("pos_weight") else [])
            jobs.append((done, cmd))
    todo = [j for j in jobs if not j[0].exists()]
    print(f"reference multi-label config: lr(resnet50)={base['lr']} wd={base['wd']} bs={base['bs']} epochs={base['epochs']} "
          f"drop={base['drop']} drop_path={base['drop_path']} size={base['size']} pos_weight={base.get('pos_weight', False)}")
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
