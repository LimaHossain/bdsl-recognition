"""The 'beyond accuracy' tools: robustness, which-body-part-matters, attention, embeddings, confusion, pipeline picture."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .dataset import eval_features
from .features import FeatureCfg, preprocess_clip, resample_clip, assemble
from .layout import GROUPS, HANDS, HAND_EDGES, LH, POSE, POSE_EDGES, RH
from .metrics import confusion, softmax
from .models import build_model

RES_DEFAULT = "results"


def load_ckpt(path, dev="cpu"):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = build_model(ck["name"], ck["in_dim"], ck["n_classes"], **ck.get("model_kw", {}))
    m.load_state_dict(ck["state"])
    return m.to(dev).eval(), ck


def logits_of(model, ck, X, M, bs=256):
    F = (eval_features(X, M, FeatureCfg(**ck["cfg"])) - ck["mu"]) / ck["sd"]
    out = []
    with torch.no_grad():
        for i in range(0, len(F), bs):
            out.append(model(torch.from_numpy(F[i:i + bs].astype(np.float32))).numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- robustness
def _noise(x, m, s, rng):
    x = x.copy()
    x[..., :2] += rng.normal(0, s, x[..., :2].shape)
    for h, sl in enumerate(HANDS):
        x[:, sl] *= m[:, h][:, None, None]
    return x, m


def _hand_drop(x, m, p, rng):
    m = m * (rng.random(m.shape) >= p)
    x = x.copy()
    for h, sl in enumerate(HANDS):
        x[:, sl] *= m[:, h][:, None, None]
    return x, m


def _truncate(x, m, f, rng):
    T = len(x)
    s, e = int(f * T), T - int(f * T)
    return resample_clip(x[s:e], m[s:e], T)


def _rotate(x, m, deg, rng):
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32)
    x = x.copy()
    x[..., :2] = x[..., :2] @ R.T
    for h, sl in enumerate(HANDS):
        x[:, sl] *= m[:, h][:, None, None]
    return x, m


TESTS = {  # name: (function, severities, x-axis label)
    "landmark noise": (_noise, [0, 0.02, 0.05, 0.1, 0.2], "noise std (shoulder widths)"),
    "hand not detected": (_hand_drop, [0, 0.1, 0.2, 0.35, 0.5], "chance a hand is missing in a frame"),
    "clip cut short": (_truncate, [0, 0.05, 0.1, 0.2, 0.3], "fraction cut from each end"),
    "camera tilt": (_rotate, [0, 10, 20, 30, 45], "degrees"),
}


def robustness(models, data, out_png, seed=0):
    """models: {label: (model_path, test_idx)}. Accuracy of each model when the test input is damaged."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(TESTS), figsize=(4.2 * len(TESTS), 3.6))
    table = {}
    for ax, (tname, (fn, sevs, xl)) in zip(axes, TESTS.items()):
        for label, (path, idx) in models.items():
            model, ck = load_ckpt(path)
            accs = []
            for s in sevs:
                Xp, Mp = zip(*[fn(x, m, s, rng) for x, m in zip(data.X[idx], data.M[idx])])
                accs.append(float((logits_of(model, ck, np.stack(Xp), np.stack(Mp)).argmax(1) == data.y[idx]).mean()))
            table[f"{tname} | {label}"] = dict(zip(map(str, sevs), accs))
            ax.plot(sevs, accs, marker="o", label=label)
        ax.set_title(tname)
        ax.set_xlabel(xl)
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    json.dump(table, open(out_png.replace(".png", ".json"), "w"), indent=1)
    return table


# --------------------------------------------------------------------------- which body part matters
def group_importance(path, data, idx, out_png):
    """Switch off one body part at a time at test time and see how much accuracy drops."""
    model, ck = load_ckpt(path)
    X, M, y = data.X[idx].copy(), data.M[idx].copy(), data.y[idx]
    base = (logits_of(model, ck, X, M).argmax(1) == y)
    rows = {}
    for g, sl in GROUPS.items():
        Xg, Mg = X.copy(), M.copy()
        Xg[:, :, sl] = 0
        if g == "left_hand":
            Mg[..., 0] = 0
        if g == "right_hand":
            Mg[..., 1] = 0
        ok = logits_of(model, ck, Xg, Mg).argmax(1) == y
        rows[g] = dict(acc=float(ok.mean()), per_class_drop=[float(base[y == c].mean() - ok[y == c].mean()) for c in range(len(data.classes))])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1, 2]))
    names = ["all (normal)"] + list(rows)
    vals = [float(base.mean())] + [rows[g]["acc"] for g in rows]
    ax[0].barh(names, vals, color=["#4c78a8"] + ["#e45756"] * len(rows))
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("accuracy when that part is removed")
    mat = np.array([rows[g]["per_class_drop"] for g in rows])
    im = ax[1].imshow(mat, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax[1].set_yticks(range(len(rows)), list(rows))
    ax[1].set_xticks(range(len(data.classes)), data.classes, rotation=90, fontsize=6)
    ax[1].set_title("accuracy drop per sign (dark = that sign depends on this part)")
    plt.colorbar(im, ax=ax[1])
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    return rows


# --------------------------------------------------------------------------- attention
def attention_figure(path, data, idx, out_png, n=4, seed=0):
    """Where in time does the model look? (Transformer: CLS->frame attention of the last layer; LSTM: pooling weights.)"""
    model, ck = load_ckpt(path)
    cfg = FeatureCfg(**ck["cfg"])
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, min(n, len(idx)), replace=False)
    fig, axes = plt.subplots(1, len(pick), figsize=(4 * len(pick), 3.2), squeeze=False)
    for ax, i in zip(axes[0], pick):
        x, m = resample_clip(data.X[i], data.M[i], cfg.t_out)
        F = ((assemble(x, m, cfg) - ck["mu"]) / ck["sd"]).astype(np.float32)
        with torch.no_grad():
            z, att = model.embed(torch.from_numpy(F)[None], return_attn=True)
            pred = int(model.fc(z).argmax())
        w = att[-1][0, :, 0, 1:].mean(0).numpy() if ck["name"] == "transformer" else att[0][0].numpy()
        speed = np.linalg.norm(np.diff(x[:, [LH.start, RH.start], :2], axis=0, prepend=x[:1, [LH.start, RH.start], :2]), axis=2).sum(1)
        ax.bar(range(len(w)), w / w.max(), color="#4c78a8", alpha=.8, label="model attention")
        ax.plot(speed / (speed.max() + 1e-9), color="#e45756", label="hand speed")
        ax.set_title(f"true: {data.classes[data.y[i]]}\npred: {data.classes[pred]}", fontsize=8)
        ax.set_xlabel("frame")
    axes[0][0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


# --------------------------------------------------------------------------- embeddings
def embedding_figure(path, data, idx, out_png, max_n=1500, seed=0):
    """t-SNE of the model's internal clip vectors. Good: coloured by sign = clusters; coloured by signer = mixed."""
    from sklearn.manifold import TSNE
    model, ck = load_ckpt(path)
    idx = np.random.default_rng(seed).permutation(idx)[:max_n]
    F = ((eval_features(data.X[idx], data.M[idx], FeatureCfg(**ck["cfg"])) - ck["mu"]) / ck["sd"]).astype(np.float32)
    with torch.no_grad():
        Z = model.embed(torch.from_numpy(F)).numpy()
    P = TSNE(2, init="pca", perplexity=min(30, len(idx) - 1), random_state=seed).fit_transform(Z)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].scatter(*P.T, c=data.y[idx], cmap="tab20", s=8)
    ax[0].set_title("coloured by SIGN  (we want clusters)")
    ax[1].scatter(*P.T, c=data.signer[idx], cmap="tab20", s=8)
    ax[1].set_title("coloured by SIGNER  (we want them mixed)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


# --------------------------------------------------------------------------- confusion
def confusion_figure(logits, y, classes, out_png, out_csv=None, top=10):
    C = confusion(logits, y, len(classes))
    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if len(classes) <= 40:
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
        ax.set_yticks(range(len(classes)), classes, fontsize=6)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    pairs = sorted([(C[i, j], classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes)) if i != j], reverse=True)[:top]
    if out_csv:
        with open(out_csv, "w") as f:
            f.write("count,true,predicted\n" + "\n".join(f"{c},{a},{b}" for c, a, b in pairs))
    return pairs


# --------------------------------------------------------------------------- "what is happening" picture
def draw_frame(ax, x, m=None, title=""):
    """x (49,3) in any consistent units. y axis is flipped like an image."""
    ax.plot(*x[POSE, :2][[1, 2], :].T, "k-")
    for a, b in POSE_EDGES:
        ax.plot(*x[[a, b], :2].T, "k-", lw=1.2)
    for sl, col in ((LH, "#e45756"), (RH, "#4c78a8")):
        h = x[sl, :2]
        if np.isnan(h).any() or not np.abs(h).sum():
            continue
        for a, b in HAND_EDGES:
            ax.plot(*h[[a, b]].T, color=col, lw=1)
        ax.scatter(*h.T, s=6, color=col)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title, fontsize=9)


def pipeline_figure(raw, out_png, norm="body"):
    """Four rows: raw frames / after normalisation / activity + trimming / final feature heatmap."""
    X, M, info = preprocess_clip(raw, norm=norm, return_steps=True)
    st = info["steps"]
    T = len(raw)
    sel = np.linspace(0, T - 1, 5).astype(int)
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.3, 1.3, 1.2])
    for k, t in enumerate(sel):
        ax = fig.add_subplot(gs[0, k])
        r = raw[t].copy()
        draw_frame(ax, r, title=f"1. raw landmarks, frame {t}")
    for k, t in enumerate(sel):
        ax = fig.add_subplot(gs[1, k])
        draw_frame(ax, st["body"][t], title=f"2. body-normalised, frame {t}")
        ax.set_xlim(-3, 3)
        ax.set_ylim(4, -2)
    ax = fig.add_subplot(gs[2, :2])
    wy = st["body"][:, [LH.start, RH.start], 1]
    ax.plot(wy[:, 0], color="#e45756", label="left wrist height")
    ax.plot(wy[:, 1], color="#4c78a8", label="right wrist height")
    ax.axhline(1.6, ls="--", color="gray")
    s, e = info["kept"]
    ax.axvspan(s, e, color="green", alpha=.15, label="kept after trim")
    ax.invert_yaxis()
    ax.set_title("3. resting frames (hands low) are trimmed", fontsize=9)
    ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[2, 2:])
    F = assemble(*resample_clip(X, M, 32), FeatureCfg())
    ax.imshow(((F - F.mean(0)) / (F.std(0) + 1e-6)).T, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    ax.set_title(f"4. features the model reads: {F.shape[1]} numbers x {F.shape[0]} frames", fontsize=9)
    ax.set_xlabel("time (frames)")
    ax.set_ylabel("feature")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close()
    return info
