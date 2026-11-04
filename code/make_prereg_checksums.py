"""make_prereg_checksums.py - writes CHECKSUMS.txt: SHA-256 of the split file and of the analysis code (run once, just before the deposit).

    !"{sys.executable}" make_prereg_checksums.py --split splits/split_seed42.csv --code . --out CHECKSUMS.txt
"""
import argparse, hashlib, datetime
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--split", default="splits/split_seed42.csv"); ap.add_argument("--code", default="."); ap.add_argument("--out", default="CHECKSUMS.txt")
a = ap.parse_args()
lines = [f"# SHA-256 checksums written {datetime.datetime.now().isoformat(timespec='seconds')}", f"{sha(a.split)}  {a.split}"]
lines += [f"{sha(p)}  {p.name}" for p in sorted(Path(a.code).glob("*.py"))]
Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines)); print("written", a.out)
