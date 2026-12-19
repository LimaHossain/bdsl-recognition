"""Cache building, signer-independent splits, augmentation and the PyTorch dataset."""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import FeatureCfg, T_STORE, assemble, preprocess_clip, resample_clip
from .layout import HANDS, MIRROR_PERM


# --------------------------------------------------------------------------- cache
def build_cache(manifest, lm_dir, out, norm="body", t_store=T_STORE):
    """manifest.csv (video,label,signer[,landmarks]) + landmark .npy files -> one compact .npz file."""
    df = pd.read_csv(manifest)
    Xs, Ms, ys, sg, kept, skipped, rates = [], [], [], [], [], [], []
    classes = sorted(df.label.astype(str).unique())
    cid = {c: i for i, c in enumerate(classes)}
    for r in df.itertuples():
        path = getattr(r, "landmarks", None)
        if not isinstance(path, str):
            path = os.path.join(lm_dir, os.path.splitext(os.path.basename(r.video))[0] + ".npy")
        if not os.path.exists(path):
            skipped.append(r.video)
            continue
        raw = np.load(path)
        if len(raw) < 5 or np.isnan(raw).all():
            skipped.append(r.video)
            continue
        X, M, info = preprocess_clip(raw, norm=norm, t_store=t_store)
        Xs.append(X), Ms.append(M), ys.append(cid[str(r.label)]), sg.append(str(r.signer)), kept.append(r.video)
        rates.append(info["hand_rate"])
    if not Xs:
        raise SystemExit("No landmark files found. Did you run the extract step? (see README, step 3)")
    signers = sorted(set(sg))
    np.savez_compressed(out, X=np.stack(Xs), M=np.stack(Ms), y=np.array(ys), signer=np.array([signers.index(s) for s in sg]),
                        classes=json.dumps(classes), signers=json.dumps(signers), files=json.dumps(kept), norm=norm)
    print(f"cache: {len(Xs)} clips, {len(classes)} classes, {len(signers)} signers, skipped {len(skipped)}")
    print(f"       hands detected in {100 * np.mean(rates):.1f}% of frames on average  ->  {out}")


@dataclass
class SignData:
    X: np.ndarray
    M: np.ndarray
    y: np.ndarray
    signer: np.ndarray
    classes: list
    signers: list
    norm: str = "body"

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["X"], z["M"], z["y"], z["signer"], json.loads(str(z["classes"])), json.loads(str(z["signers"])), str(z["norm"]))

    def subset(self, idx):
        return SignData(self.X[idx], self.M[idx], self.y[idx], self.signer[idx], self.classes, self.signers, self.norm)


# --------------------------------------------------------------------------- splits
def signer_folds(signers, n_folds=6, seed=0):
    """Group signers into folds. A signer is ONLY ever in one of train / val / test."""
    ids = np.unique(signers)
    n_folds = min(n_folds, len(ids))
    if len(ids) < 3:
        raise SystemExit("Need at least 3 signers for a signer-independent split.")
    chunks = np.array_split(np.random.default_rng(seed).permutation(ids), n_folds)
    folds = []
    for k in range(n_folds):
        test, val = chunks[k], chunks[(k + 1) % n_folds]
        train = np.concatenate([c for j, c in enumerate(chunks) if j not in (k, (k + 1) % n_folds)])
        folds.append(dict(train=train, val=val, test=test))
    return folds


def split_indices(data, protocol="signer", fold=0, n_folds=6, seed=0):
    """Return (train_idx, val_idx, test_idx).
    protocol='signer' -> test signers never seen in training (the honest one).
    protocol='random' -> clips of the SAME signers appear in train and test (the 'leaky' one, only for comparison)."""
    if protocol == "signer":
        f = signer_folds(data.signer, n_folds, seed)[fold]
        pick = lambda who: np.flatnonzero(np.isin(data.signer, who))
        return pick(f["train"]), pick(f["val"]), pick(f["test"])
    rng = np.random.default_rng(seed + fold)
    tr, va, te = [], [], []
    for c in np.unique(data.y):
        idx = rng.permutation(np.flatnonzero(data.y == c))
        a, b = int(0.7 * len(idx)), int(0.85 * len(idx))
        tr += list(idx[:a])
        va += list(idx[a:b])
        te += list(idx[b:])
    return np.array(tr), np.array(va), np.array(te)


# --------------------------------------------------------------------------- augmentation
@dataclass
class AugCfg:
    crop: float = 0.15       # randomly cut up to 15% from each end (imperfect start/stop)
    scale: float = 0.10      # +-10% size change
    rot: float = 10.0        # +-10 degrees camera tilt
    shift: float = 0.05      # small position shift (in shoulder widths)
    noise: float = 0.01      # landmark jitter
    hand_drop: float = 0.30  # chance of a short "hand not detected" gap
    mirror: float = 0.0      # left<->right flip (off by default; tested in the ablation)


def augment(x, m, rng, a, t_out):
    T = len(x)
    s, e = int(rng.uniform(0, a.crop) * T), T - int(rng.uniform(0, a.crop) * T)
    if e - s < 8:
        s, e = 0, T
    x, m = resample_clip(x[s:e], m[s:e], t_out)
    if rng.random() < a.mirror:
        x = x[:, MIRROR_PERM].copy()
        x[..., 0] *= -1
        m = m[:, ::-1].copy()
    th = np.deg2rad(rng.uniform(-a.rot, a.rot))
    sc = 1 + rng.uniform(-a.scale, a.scale)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32) * sc
    x[..., :2] = x[..., :2] @ R.T + rng.normal(0, a.shift, 2) + rng.normal(0, a.noise, x[..., :2].shape)
    x[..., 2] *= sc
    if rng.random() < a.hand_drop:
        h, L = rng.integers(2), rng.integers(1, 6)
        s0 = rng.integers(0, max(t_out - L, 1))
        m[s0:s0 + L, h] = 0
    for h, sl in enumerate(HANDS):
        x[:, sl] *= m[:, h][:, None, None]
    return x.astype(np.float32), m


# --------------------------------------------------------------------------- torch datasets
def eval_features(X, M, cfg):
    """Deterministic features (no augmentation) for a whole array of clips -> (N, T, D)."""
    out = []
    for x, m in zip(X, M):
        x, m = resample_clip(x, m, cfg.t_out)
        out.append(assemble(x, m, cfg))
    return np.stack(out)


class SeqDataset(Dataset):
    def __init__(self, X, M, y, cfg, mu, sd, aug=None, seed=0):
        self.X, self.M, self.y, self.cfg, self.mu, self.sd, self.aug = X, M, y, cfg, mu, sd, aug
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, m = augment(self.X[i], self.M[i], self.rng, self.aug, self.cfg.t_out)
        f = (assemble(x, m, self.cfg) - self.mu) / self.sd
        return torch.from_numpy(f.astype(np.float32)), int(self.y[i])
