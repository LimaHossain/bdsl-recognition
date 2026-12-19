"""Turn raw MediaPipe landmarks into clean, fixed-size features.

Pipeline for one clip (this is what you explain in Step 3 of the presentation):

  raw (T, 49, 3), NaN = not detected
    1. fill_gaps        short detection gaps are filled by straight-line interpolation
    2. body-normalize   subtract mid-shoulder point, divide by shoulder width
                        -> same numbers whether you stand near/far or left/right of the camera
    3. trim             cut the resting frames before/after the sign (hands low = resting)
    4. resample         stretch/squeeze to a fixed number of frames (T_STORE) so every clip has equal length
    5. assemble         build the per-frame feature vector the models read (positions, hand shape, motion, flags)
"""
from dataclasses import dataclass

import numpy as np

from .layout import HANDS, LH, N_PTS, POSE, P_LSH, P_RSH, RH

ACTIVE_Y = 1.6   # a wrist higher than 1.6 shoulder-widths below the mid-shoulder counts as "signing"
MAX_GAP = 5      # fill hand-detection gaps up to 5 frames
PAD = 4          # keep a few frames of context around the sign when trimming
T_STORE = 64     # frames kept per clip in the cache


# --------------------------------------------------------------------------- 1. gaps
def _fill(arr, valid, max_gap, edge_fill):
    """Linear interpolation across runs of invalid frames. Returns (filled array, new valid mask)."""
    T = len(arr)
    out = arr.copy()
    if not valid.any():
        return out, valid
    flat = arr.reshape(T, -1)
    idx, vi = np.arange(T), np.flatnonzero(valid)
    filled = np.stack([np.interp(idx, vi, flat[vi, j]) for j in range(flat.shape[1])], 1)
    out2, new_valid = out.reshape(T, -1), valid.copy()
    i = 0
    while i < T:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < T and not valid[j]:
            j += 1
        interior = i > 0 and j < T
        if (interior and (max_gap is None or j - i <= max_gap)) or (edge_fill and not interior):
            out2[i:j] = filled[i:j]
            new_valid[i:j] = True
        i = j
    return out, new_valid


# --------------------------------------------------------------------------- 4. resampling
def resample_clip(X, M, n):
    """Resample a clip to n frames. X (T,49,3) coordinates, M (T,2) hand-present flags.
    A hand is never blended with a frame where it was missing (that would shrink it toward zero)."""
    T = len(X)
    idx = np.linspace(0, T - 1, n)
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (idx - i0).astype(np.float32)
    near = np.where(w < 0.5, i0, i1)
    Xo = X[i0] * (1 - w)[:, None, None] + X[i1] * w[:, None, None]
    Mo = M[near].copy()
    for h, sl in enumerate(HANDS):
        bad = (M[i0, h] == 0) | (M[i1, h] == 0)
        Xo[bad, sl] = X[near[bad], sl]
        Xo[Mo[:, h] == 0, sl] = 0
    return Xo.astype(np.float32), Mo.astype(np.float32)


# --------------------------------------------------------------------------- 1-4 together
def preprocess_clip(raw, norm="body", t_store=T_STORE, trim=True, return_steps=False):
    """raw (T,49,3) with NaN -> (X (t_store,49,3), M (t_store,2), info).
    norm='body' is the real method; norm='none' keeps image coordinates (used only for the ablation)."""
    raw = np.asarray(raw, np.float32)
    T = len(raw)
    pose, pose_valid = _fill(raw[:, POSE], ~np.isnan(raw[:, 0, 0]), None, True)
    hands, masks = [], []
    for sl in HANDS:
        h, v = _fill(raw[:, sl], ~np.isnan(raw[:, sl.start, 0]), MAX_GAP, False)
        hands.append(h)
        masks.append(v)
    X = np.concatenate([pose, hands[0], hands[1]], 1)
    M = np.stack(masks, 1).astype(np.float32)

    # 2. body normalisation
    pose_ok = bool(pose_valid.any())
    if pose_ok:
        sh = pose[:, [P_LSH, P_RSH], :2]
        center = np.median(sh.mean(1), 0)
        scale = max(float(np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=1))), 1e-3)
    else:  # no body found: fall back to something harmless
        center, scale = np.zeros(2, np.float32), 1.0
    Xb = X.copy()
    Xb[..., :2] = (X[..., :2] - center) / scale
    Xb[..., 2] = X[..., 2] / scale
    Xb = np.nan_to_num(Xb)
    Xr = np.nan_to_num(X)

    # 3. trim resting frames (judged on the body-normalised copy)
    wrist_y = Xb[:, [LH.start, RH.start], 1]
    active = ((M > 0) & (wrist_y < ACTIVE_Y)).any(1)
    s, e = 0, T
    if trim and active.sum() >= 3:
        ids = np.flatnonzero(active)
        s, e = max(ids[0] - PAD, 0), min(ids[-1] + PAD + 1, T)
        if e - s < 8:
            s, e = 0, T
    Xo = Xb if norm == "body" else Xr
    Xo, Mo = resample_clip(Xo[s:e], M[s:e], t_store)
    info = dict(n_frames=T, kept=(int(s), int(e)), pose_ok=pose_ok, hand_rate=M.mean(0).tolist())
    if return_steps:  # for the "what is happening" plots
        info["steps"] = dict(raw=raw, filled=X, body=Xb, M=M, active=active)
    return Xo, Mo, info


# --------------------------------------------------------------------------- 5. features
@dataclass
class FeatureCfg:
    use_pose: bool = True        # include arm/head points (False = hands only)
    use_z: bool = False          # include MediaPipe's depth estimate (noisy, off by default)
    use_hand_local: bool = True  # hand SHAPE: each hand relative to its own wrist and size
    use_velocity: bool = True    # MOTION: frame-to-frame change of positions
    t_out: int = 32              # frames fed to the model


def assemble(X, M, cfg):
    """X (T,49,3) body-normalised, M (T,2) -> (T, D) features for the models."""
    T = len(X)
    xy = X[..., :2]
    pts = xy if cfg.use_pose else xy[:, LH.start:]
    parts = [pts.reshape(T, -1)]                       # where everything is (relative to the body)
    if cfg.use_z:
        z = X[..., 2] if cfg.use_pose else X[:, LH.start:, 2]
        parts.append(z)
    if cfg.use_hand_local:                             # what shape the hand makes
        for h, sl in enumerate(HANDS):
            hp = xy[:, sl]
            c = hp.mean(1, keepdims=True)
            size = np.sqrt(((hp - c) ** 2).sum(-1).mean(1))[:, None, None] + 1e-4
            loc = (hp - hp[:, :1]) / size * M[:, h][:, None, None]
            parts.append(loc.reshape(T, -1))
    if cfg.use_velocity:                               # how it moves
        v = np.diff(pts, axis=0, prepend=pts[:1])
        parts.append(v.reshape(T, -1))
    parts.append(M)                                    # which hands were seen
    return np.concatenate(parts, 1).astype(np.float32)


def feature_dim(cfg):
    return assemble(np.zeros((2, N_PTS, 3), np.float32), np.zeros((2, 2), np.float32), cfg).shape[1]
