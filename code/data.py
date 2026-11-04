"""data.py - labels, patient-level split, preprocessing transforms, cached datasets.

Usage (once):  python data.py --root /data/brset --build
Creates splits/split_seed42.csv and one uint8 .npy cache per preprocessing (rgb/clahe/green/vessel).
"""
from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import Dataset
from torchvision.transforms import v2

FINDINGS = ["diabetic_retinopathy", "macular_edema", "scar", "nevus", "amd", "vascular_occlusion",
            "hypertensive_retinopathy", "drusen", "hemorrhage", "retinal_detachment",
            "myopic_fundus", "increased_cup_disc", "other"]
PREPS = ["rgb", "clahe", "green", "vessel"]


@dataclass
class Cfg:
    root: str = os.environ.get("BRSET_ROOT", "data/brset")   # folder with labels.csv and images/
    img_dir: str = os.environ.get("BRSET_IMGDIR", "images")
    labels_file: str = os.environ.get("BRSET_LABELS", "labels.csv")
    size: int = 384
    dr_threshold: int = 2               # 1 = any DR; 2 = referable DR (ICDR >= 2). Decide after counting!
    sat_value: int = 1                  # value meaning "satisfactory" in quality columns -- VERIFY in labels.csv
    cache_dir: str = os.environ.get("BRSET_CACHE", "brset_cache")
    split_seed: int = 42
    min_pos_multilabel: int = 100       # keep a finding only if >= this many positives in TRAIN

    @property
    def split_file(self) -> str:
        return f"splits/split_seed{self.split_seed}.csv"


# ----------------------------------------------------------------------------- labels
def find_col(df, *needles):
    for n in needles:
        for c in df.columns:
            if n in c:
                return c
    raise KeyError(f"no column containing any of {needles}; columns are {list(df.columns)}")


def load_labels(cfg: Cfg) -> pd.DataFrame:
    df = pd.read_csv(Path(cfg.root) / cfg.labels_file)
    df.columns = [c.strip().lower() for c in df.columns]
    qmap = {"focus": find_col(df, "focus"), "illum": find_col(df, "ilum", "illum"),
            "field": find_col(df, "image_field"), "artifact": find_col(df, "artifact")}
    print("Quality columns:", qmap)
    for k, c in qmap.items():
        print(f"  {c}: {df[c].value_counts(dropna=False).to_dict()}   <- confirm which value = satisfactory")
        assert df[c].notna().all(), f"missing values in {c}: decide how to handle before continuing"
        df[f"lq_{k}"] = (df[c] != cfg.sat_value).astype(int)
    df["low_quality"] = df[[f"lq_{k}" for k in qmap]].max(axis=1)
    df["y_dr"] = (df[find_col(df, "icdr")] >= cfg.dr_threshold).astype(int)
    cam = df[find_col(df, "camera")].astype(str)
    df["camera_name"] = cam
    df["camera_id"] = pd.factorize(cam, sort=True)[0]
    idc = find_col(df, "image_id")
    df["image_id"] = df[idc]
    df["path"] = [_path(cfg, i) for i in df[idc]]
    return df


def _path(cfg, iid):
    p = Path(cfg.root) / cfg.img_dir / str(iid)
    return p if p.suffix.lower() in {".jpg", ".jpeg", ".png"} else p.with_suffix(".jpg")


def select_findings(df, cfg: Cfg):
    """Findings with enough TRAIN positives (needs df['split'])."""
    tr = df[df.split == "train"]
    keep = [c for c in FINDINGS if c in df.columns and tr[c].sum() >= cfg.min_pos_multilabel]
    print("Multi-label findings kept:", keep)
    return keep


# ----------------------------------------------------------------------------- split
def make_split(df, cfg: Cfg):
    """One fixed patient-level 70/15/15 split, iteratively stratified on findings + DR + quality + camera."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit as MSSS
    fcols = [c for c in FINDINGS if c in df.columns]
    cols = fcols + ["y_dr", "low_quality", "camera_id"]
    pat = df.groupby("patient_id")[cols].max().fillna(0).astype(int)
    ids, Y = pat.index.values, pat.values
    tr, tmp = next(MSSS(n_splits=1, test_size=0.30, random_state=cfg.split_seed).split(ids, Y))
    va, te = next(MSSS(n_splits=1, test_size=0.50, random_state=cfg.split_seed).split(ids[tmp], Y[tmp]))
    s = pd.Series("train", index=ids)
    s.loc[ids[tmp[va]]] = "val"
    s.loc[ids[tmp[te]]] = "test"
    out = s.rename("split").rename_axis("patient_id").reset_index()
    Path(cfg.split_file).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg.split_file, index=False)
    return out


def attach_split(df, cfg: Cfg):
    sp = pd.read_csv(cfg.split_file) if Path(cfg.split_file).exists() else make_split(df, cfg)
    df = df.merge(sp, on="patient_id", how="left")
    assert df.split.notna().all()
    chk = df.groupby("patient_id").split.nunique()
    assert (chk == 1).all(), "patient leakage across splits!"
    return df


def split_report(df):
    cols = [c for c in ["y_dr", "low_quality"] + FINDINGS if c in df.columns]
    print(df.groupby("split")[cols].sum().T)
    print(df.groupby("split")[["image_id", "patient_id"]].nunique())
    print(pd.crosstab(df.split, df.camera_name))


# ----------------------------------------------------------------------------- preprocessing
def crop_fundus(img, thr=10):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(g > thr)
    if len(ys) == 0:
        return img
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), np.uint8)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return out


def t_rgb(img):
    return img


def t_clahe(img, clip=2.0, tile=8):
    """CLAHE on the LAB lightness channel only (no per-RGB-channel colour distortion)."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def t_green(img):
    return np.repeat(img[..., 1:2], 3, axis=2)


def t_vessel(img, sigmas=(1, 2, 3)):
    """Frangi vesselness on CLAHE-enhanced green channel, FOV border masked, replicated to 3 channels."""
    from skimage.filters import frangi
    g = cv2.createCLAHE(2.0, (8, 8)).apply(img[..., 1]).astype(np.float32) / 255.0
    v = frangi(g, sigmas=sigmas, black_ridges=True)
    fov = cv2.erode((img.sum(2) > 30).astype(np.uint8), np.ones((15, 15), np.uint8))
    v = v * fov
    v = np.clip(v / (np.percentile(v[fov > 0], 99.5) + 1e-8), 0, 1) if fov.any() else v
    return np.repeat((v * 255).astype(np.uint8)[..., None], 3, axis=2)


TRANSFORMS = {"rgb": t_rgb, "clahe": t_clahe, "green": t_green, "vessel": t_vessel}


def _proc(path, name, size):
    img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    img = cv2.resize(crop_fundus(img), (size, size), interpolation=cv2.INTER_AREA)
    return TRANSFORMS[name](img)


def build_cache(df, cfg: Cfg, name: str):
    """Deterministic preprocessing is done once, offline. Row i of the cache == row i of labels.csv."""
    out = Path(cfg.cache_dir) / f"{name}_{cfg.size}.npy"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(df), cfg.size, cfg.size, 3))
    for s in range(0, len(df), 256):
        res = Parallel(n_jobs=-1)(delayed(_proc)(p, name, cfg.size) for p in df.path.iloc[s:s + 256])
        mm[s:s + 256] = np.stack(res)
    mm.flush()
    return out


# ----------------------------------------------------------------------------- dataset
class FundusDS(Dataset):
    """Geometric augmentation only (identical for every preprocessing arm; no colour jitter, so that
    the camera / colour-shift question is not contaminated)."""

    def __init__(self, cache_path, rows, y, train, mean, std):
        self.path = str(cache_path)
        _probe = np.load(self.path, mmap_mode="r")
        size = _probe.shape[1]
        del _probe
        self.x = None                      # opened lazily inside each worker (never pickled: see __getstate__)
        self.rows = np.asarray(rows)
        self.y = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.aug = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomRotation(15),
                               v2.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05),
                                                    antialias=True)]) if train else None
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["x"] = None                      # a pickled memmap would copy the whole cache to every worker
        return s

    def __getitem__(self, i):
        if self.x is None:
            self.x = np.load(self.path, mmap_mode="r")
        img = torch.from_numpy(np.ascontiguousarray(self.x[self.rows[i]])).permute(2, 0, 1)
        if self.aug is not None:
            img = self.aug(img)
        img = (img.float() / 255.0 - self.mean) / self.std
        return img, self.y[i], self.rows[i]


def make_ds(df, cfg, split, label_cols, prep, mean, std, mask=None):
    """mask: optional boolean array over df rows (e.g. one camera only); None keeps the whole split."""
    sel = df.split.values == split
    if mask is not None:
        sel = sel & np.asarray(mask)
    rows = np.where(sel)[0]
    y = df.loc[rows, label_cols].values
    return FundusDS(Path(cfg.cache_dir) / f"{prep}_{cfg.size}.npy", rows, y, split == "train", mean, std)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=Cfg.root)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--dr_threshold", type=int, default=2)
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    cfg = Cfg(root=a.root, size=a.size, dr_threshold=a.dr_threshold)
    df = attach_split(load_labels(cfg), cfg)
    split_report(df)          # LOOK at this before building caches / training
    if a.build:
        for p in PREPS:
            print("building", p, build_cache(df, cfg, p))
