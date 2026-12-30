"""Table 13 (compact): conformal coverage and set size at the 90% target, from stage4_table20_cells.csv.
Usage: python table13_conformal.py stage4_table20_cells.csv outdir
Run from the pipeline folder (needs paper_tables.py)."""
import sys, pandas as pd
from pathlib import Path
from paper_tables import T, write, DAG
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(src)
def row(m, a):
    s = d[(d.method == m) & (d.alpha == a)]
    g = lambda st, gr: s[(s.stat == st) & (s.group == gr)].iloc[0]
    c, p, l, z, e = g('coverage','all'), g('coverage','positives'), g('coverage','low_pos'), g('size','all'), g('empty','all')
    ci = lambda r, k=100, nd=1: f"{r.estimate*k:.{nd}f} ({r.ci_lo*k:.{nd}f}, {r.ci_hi*k:.{nd}f})"
    k = round(l.estimate * l.n_img)
    return [ci(c), ci(p), f"{l.estimate*100:.1f}{DAG} ({k}/{int(l.n_img)})", f"{z.estimate:.2f}", ci(e)], (c, p, l, z, e)
names = {"marginal": "Marginal", "class_conditional": "Class-conditional", "mondrian": "Mondrian (quality \u00d7 class)"}
cap = ("Table 13. Conformal prediction at the 90% coverage target (\u03b1 = 0.10): coverage, mean set size and empty-set share "
       "on the BRSET test split (2,442 images, 145 referable-DR positives, 13 of them low quality).")
head = ["Calibration strategy", "Overall coverage, % (95% CI)", "Coverage among referable DR, % (95% CI)",
        "Coverage among low-quality referable DR, %", "Mean set size", "Empty sets, % (95% CI)"]
t = T("table13_conformal_paper", cap, head, [3.8, 3.4, 3.6, 3.4, 2.0, 3.0]); t.nlabel = 1
for m in names: t.add(names[m], *row(m, 0.1)[0])
a = {m: row(m, 0.05)[0] for m in names}
n95 = "; ".join(f"{names[m].split(' (')[0].lower()} {a[m][0].split(' (')[0]} / {a[m][1].split(' (')[0]} / {a[m][3]} / {a[m][4].split(' (')[0]}" for m in names)
t.notes = [
 "Coverage is the share of test images whose prediction set contains the reference label. Calibration set: BRSET validation split. "
 "Intervals are patient-level cluster bootstrap 95% CIs (2,000 replicates). Mean set size is the mean number of labels per set; "
 "no set contained both classes, so mean set size equals 1 minus the empty-set share. Coverage by quality group and class is shown in Figure 18.",
 f"{DAG} Descriptive only (13 positives, no CI). In the Mondrian strategy the low-quality positive stratum has 13 calibration images, fewer than 30, so it uses the marginal quantile and its coverage equals the marginal value.",
 f"At the 95% target (\u03b1 = 0.05; overall coverage % / coverage among referable DR % / mean set size / empty sets %): {n95}.",
]
write(t, out)
print("\n".join(open(out/"table13_conformal_paper.md").read().splitlines()))
