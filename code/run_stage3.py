"""run_stage3.py - launcher for Stage 3 (E3.1, and E3.5 if the multi-label design is confirmed).

Architectures: the CNN chosen by stage3_select.py (stage3_selection.json) and ViT-B/16.
Transforms: clahe, green, vessel (RGB is NOT retrained: Stage 1 seeds 0 to 2 are the RGB cells).
Seeds 0, 1, 2. Every run uses the frozen learning rate of its architecture (from the Stage 1 seed-0 config) and the same
weight decay, batch size, epochs, dropout, drop-path and image size as the Stage 1 runs of the same task.
Finished runs (preds_test.csv exists) are skipped. Order is seed-major, so after seed 0 every (architecture, transform)
cell has one run and partial results are usable.

    !"{sys.executable}" run_stage3.py --runs C:/brset_runs --dry                 # DR task, list only
    !"{sys.executable}" run_stage3.py --runs C:/brset_runs                       # DR task, train
    !"{sys.executable}" run_stage3.py --runs C:/brset_runs --task multi --dry    # multi-label task (E3.5), list only

Needs the same environment variables as the Stage 1 runs (BRSET_ROOT, BRSET_LABELS, BRSET_IMGDIR, BRSET_CACHE).
Do not edit train.py, data.py or this file while the queue is running.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

PREPS = ["clahe", "green", "vessel"]
SAME = ["wd", "bs", "epochs", "drop", "drop_path", "size", "pos_weight", "dr_threshold", "split_seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--sel", default=None, help="stage3_selection.json (default: <runs>/stage2/stage3_selection.json)")
    ap.add_argument("--task", default="dr", choices=["dr", "multi"])
    ap.add_argument("--preps", nargs="+", default=PREPS, choices=PREPS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--archs", nargs="+", default=None, help="tags; default = selected CNN and ViT-B/16")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    sel = json.load(open(a.sel or runs / "stage2" / "stage3_selection.json"))
    tags = a.archs or [sel["selected_cnn"], sel["vit"]]

    problems = []
    for v in ("BRSET_ROOT", "BRSET_CACHE"):
        if not os.environ.get(v):
            problems.append(f"environment variable {v} is not set")
    for p in a.preps:
        f = Path(os.environ.get("BRSET_CACHE", "brset_cache")) / f"{p}_384.npy"
        if not f.exists():
            problems.append(f"cache missing: {f}")
    if not Path("splits/split_seed42.csv").exists():
        problems.append("splits/split_seed42.csv not found: run from the folder that contains splits/")

    # reference configuration: the RGB runs of the same task
    ref_name = (lambda t: f"dr_{t}_rgb_s0") if a.task == "dr" else (lambda t: "multi_resnet50_rgb_s0")
    cfgs = {t: json.load(open(runs / f"dr_{t}_rgb_s0" / "config.json")) for t in tags}     # frozen learning rates
    refs = {t: json.load(open(runs / ref_name(t) / "config.json")) for t in tags}
    base = refs[tags[0]]
    for t in tags[1:]:
        diff = {k: (base.get(k), refs[t].get(k)) for k in SAME if base.get(k) != refs[t].get(k)}
        if diff:
            problems.append(f"reference configurations of {tags[0]} and {t} differ: {diff}")
    # RGB reference cells must exist for the seeds that are compared
    for t in tags:
        for s in a.seeds:
            rgb = runs / (f"dr_{t}_rgb_s{s}" if a.task == "dr" else f"multi_{t}_rgb_s{s}") / "preds_test.csv"
            if not rgb.exists():
                problems.append(f"RGB reference run missing: {rgb.parent.name}")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)

    jobs = []
    for s in a.seeds:
        for p in a.preps:
            for t in tags:
                d, r = cfgs[t], base
                name = f"{a.task}_{t}_{p}_s{s}"
                cmd = [sys.executable, "-u", "train.py", "--task", a.task, "--arch", d["arch"], "--prep", p, "--seed", str(s),
                       "--lr", str(d["lr"]), "--wd", str(r["wd"]), "--bs", str(r["bs"]), "--epochs", str(r["epochs"]),
                       "--drop", str(r["drop"]), "--drop_path", str(r["drop_path"]), "--size", str(r["size"]),
                       "--out", str(runs)] + (["--pos_weight"] if r.get("pos_weight") else [])
                jobs.append((runs / name / "preds_test.csv", name, cmd))
    todo = [j for j in jobs if not j[0].exists()]
    print(f"task {a.task}; architectures {tags}; transforms {a.preps}; seeds {a.seeds}")
    for t in tags:
        print(f"  {t}: arch {cfgs[t]['arch']}  lr {cfgs[t]['lr']}")
    print(f"  shared: wd {base['wd']} bs {base['bs']} epochs {base['epochs']} drop {base['drop']} drop_path {base['drop_path']} "
          f"size {base['size']} pos_weight {base.get('pos_weight', False)}  (from {ref_name(tags[0])})")
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already finished, {len(todo)} to run", flush=True)
    t0 = time.time()
    for n, (done, name, cmd) in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] {name}: {' '.join(cmd[3:])}", flush=True)
        if a.dry:
            continue
        r = subprocess.run(cmd)
        print(f"  finished with code {r.returncode}; elapsed {(time.time() - t0) / 60:.0f} min; "
              f"mean {(time.time() - t0) / 60 / n:.0f} min per run", flush=True)
        if r.returncode != 0:
            print("  STOPPED: fix the error above, then run the same command again (finished runs are skipped)")
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
