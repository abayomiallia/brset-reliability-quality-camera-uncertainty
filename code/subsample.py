"""subsample.py - patient-level subsampling of one camera so that its number of images and positives match another camera
(E2.5 size-matched control). numpy/pandas only."""
from __future__ import annotations
import numpy as np


def match_subsample(df, src, ref, split, rng, label="y_dr"):
    """Boolean mask over the rows of df: a random set of whole patients from the source camera (src, boolean over rows) in the
    given split, chosen so that the number of positive images is about the number in the reference camera (ref, boolean over rows)
    and the number of images is about the reference's. Patients with a positive image are drawn first until the positives are
    reached, then patients without positives until the image count is reached (overshoot is at most one patient)."""
    in_split = (df.split.values == split)
    n_img = int((in_split & ref).sum())
    n_pos = int(df[label].values[in_split & ref].sum())
    d = df[in_split & src]
    g = d.groupby("patient_id")
    cnt, pos = g.size(), g[label].sum()
    pp = rng.permutation(pos.index[pos > 0].values)
    nn = rng.permutation(pos.index[pos == 0].values)
    chosen, ni, npos = [], 0, 0
    for p in pp:
        if npos >= n_pos:
            break
        chosen.append(p); ni += int(cnt[p]); npos += int(pos[p])
    for p in nn:
        if ni >= n_img:
            break
        chosen.append(p); ni += int(cnt[p])
    mask = in_split & src & df.patient_id.isin(chosen).values
    return mask, dict(split=split, target_images=n_img, target_positives=n_pos, images=int(mask.sum()),
                      positives=int(df[label].values[mask].sum()), patients=len(chosen))
