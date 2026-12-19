"""Higher-level steps: manifest, cross-validated runs, ablations, the report and the 'analyze' bundle."""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import analysis as A
from .dataset import AugCfg, SignData
from .experiments import run_one
from .features import FeatureCfg
from .metrics import risk_coverage, softmax

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


# --------------------------------------------------------------------------- manifest
def make_manifest(root, out, signer_regex=r"[Ss](?:igner)?[_\- ]?(\d+)", label_regex=None):
    """Scan a dataset folder. label = the regex group on the file name, or the name of the parent folder.
    signer = the first regex group found in the file path. CHECK the printed examples: the layout of your copy may differ."""
    rows = []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            if f.lower().endswith(VIDEO_EXT):
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root)
                m = re.search(signer_regex, rel)
                lab = re.search(label_regex, f).group(1) if label_regex and re.search(label_regex, f) else os.path.basename(dp)
                rows.append(dict(video=p, label=lab, signer=("S" + m.group(1)) if m else ""))
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No video files found under {root}")
    df.to_csv(out, index=False)
    print(f"{len(df)} videos, {df.label.nunique()} labels, {df.signer.replace('', np.nan).nunique()} signers  ->  {out}")
    print(df.sample(min(5, len(df)), random_state=0).to_string(index=False))
    if (df.signer == "").mean() > 0.05:
        print("\nWARNING: signer id not found for many files. Open the manifest, look at the paths, and rerun with --signer-regex.")
        print("Signer-independent evaluation REQUIRES a signer column.")


# --------------------------------------------------------------------------- cross-validated runs
def run_cv(cache, out, models, protocol="signer", folds=6, n_folds=6, seeds=1, epochs=60, quiet=False, mirror=0.0):
    data = SignData.load(cache)
    print(f"{len(data.y)} clips | {len(data.classes)} signs | {len(data.signers)} signers | protocol: {protocol}")
    aug = AugCfg(mirror=mirror) if mirror > 0 else None
    for m in models:
        for fold in range(folds):
            for s in range(seeds):
                d = os.path.join(out, f"{m}_f{fold}_s{s}")
                if os.path.exists(os.path.join(d, "metrics.json")):
                    print(f"[{m}] fold {fold} seed {s}: already done, skipping")
                    continue
                run_one(data, m, d, protocol, fold, n_folds, seed=s, aug=aug, epochs=epochs, quiet=quiet)


# --------------------------------------------------------------------------- ablations
def ablate(cache, out, model="transformer", folds=3, n_folds=6, epochs=40, cache_none=None):
    data = SignData.load(cache)
    none = SignData.load(cache_none) if cache_none else None
    off = AugCfg(crop=0, scale=0, rot=0, shift=0, noise=0, hand_drop=0, mirror=0)
    variants = {
        "full (default)": dict(),
        "no motion (velocity off)": dict(cfg=FeatureCfg(use_velocity=False)),
        "no hand shape": dict(cfg=FeatureCfg(use_hand_local=False)),
        "hands only (no arms/head)": dict(cfg=FeatureCfg(use_pose=False)),
        "+ depth (z)": dict(cfg=FeatureCfg(use_z=True)),
        "16 frames instead of 32": dict(cfg=FeatureCfg(t_out=16)),
        "no augmentation": dict(aug=off),
        "+ mirror augmentation": dict(aug=AugCfg(mirror=0.5)),
    }
    if none is not None:
        variants["no body normalisation"] = dict(data=none)
    rows = []
    for name, v in variants.items():
        for fold in range(folds):
            r = run_one(v.get("data", data), model, os.path.join(out, re.sub(r"\W+", "_", name) + f"_f{fold}"), "signer", fold, n_folds,
                        cfg=v.get("cfg"), aug=v.get("aug"), epochs=epochs, quiet=True)
            rows.append(dict(variant=name, fold=fold, top1=r["top1"], macro_f1=r["macro_f1"]))
            print(f"{name:32s} fold {fold}: top-1 {r['top1']:.3f}")
    df = pd.DataFrame(rows)
    g = df.groupby("variant", sort=False).top1.agg(["mean", "std"]).reset_index()
    g.to_csv(os.path.join(out, "ablation.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(g) + 1.5))
    ax.barh(g.variant[::-1], g["mean"][::-1], xerr=g["std"].fillna(0)[::-1], color="#4c78a8")
    ax.axvline(g["mean"].iloc[0], color="gray", ls="--")
    ax.set_xlabel(f"signer-independent top-1 accuracy ({model}, mean +- std over {folds} folds)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "ablation.png"), dpi=150)
    print(g.to_string(index=False))


# --------------------------------------------------------------------------- report
def _load(exp_dir):
    rows = []
    for p in glob.glob(os.path.join(exp_dir, "*", "metrics.json")):
        r = json.load(open(p))
        r.pop("history", None)
        r["dir"] = os.path.dirname(p)
        rows.append(r)
    return pd.DataFrame(rows)


def report(exp_dir, cache, out):
    os.makedirs(out, exist_ok=True)
    df = _load(exp_dir)
    if df.empty:
        raise SystemExit("no results found")
    data = SignData.load(cache)
    order = [m for m in ["svm", "lstm_uni", "lstm", "transformer"] if m in set(df.model)] + sorted(set(df.model) - {"svm", "lstm_uni", "lstm", "transformer"})
    agg = lambda c: df.groupby("model")[c].agg(["mean", "std"]).reindex(order)
    lines = ["| model | top-1 | top-5 | macro-F1 | params | CPU ms / clip | ECE (calibrated) |", "|---|---|---|---|---|---|---|"]
    for m in order:
        s = df[df.model == m]
        f = lambda c, pct=True: "-" if s[c].isna().all() else (f"{100 * s[c].mean():.1f} +- {100 * s[c].std(ddof=0):.1f}" if pct else f"{s[c].mean():.2f}")
        lines.append(f"| {m} | {f('top1')} | {f('top5')} | {f('macro_f1')} | {'-' if s.params.isna().all() else f'{int(s.params.mean()):,}'} | "
                     f"{f('latency_ms', False)} | {'-' if 'ece_calibrated' not in s or s.ece_calibrated.isna().all() else f'{s.ece_calibrated.mean():.3f}'} |")
    md = f"Results over {df.fold.nunique()} signer-independent fold(s), {df.seed.nunique()} seed(s). Mean +- std (percent).\n\n" + "\n".join(lines)
    open(os.path.join(out, "summary.md"), "w").write(md)
    df.drop(columns=["per_signer"], errors="ignore").to_csv(os.path.join(out, "all_runs.csv"), index=False)
    print(md)

    # accuracy bar + efficiency scatter + per-signer
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    mm, ss = agg("top1")["mean"], agg("top1")["std"].fillna(0)
    ax[0].bar(order, mm, yerr=ss, color="#4c78a8")
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("top-1 accuracy on UNSEEN signers")
    ax[0].set_title("accuracy (mean +- std over folds)")
    for m in order:
        s = df[df.model == m]
        if not s.latency_ms.isna().all():
            ax[1].scatter(s.latency_ms.mean(), s.top1.mean(), s=80)
            ax[1].annotate(m, (s.latency_ms.mean(), s.top1.mean()))
    ax[1].set_xlabel("CPU latency per clip (ms)")
    ax[1].set_ylabel("top-1")
    ax[1].set_title("accuracy vs speed")
    ps = {m: [v for r in df[df.model == m].per_signer for v in r.values()] for m in order}
    ax[2].boxplot([ps[m] for m in order], tick_labels=order)
    ax[2].set_title("accuracy per signer (each point = one person in one fold)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "overview.png"), dpi=150)
    plt.close()

    # best torch model: pooled confusion + risk-coverage
    nn_models = [m for m in order if m != "svm"]
    if nn_models:
        best = df[df.model.isin(nn_models)].groupby("model").top1.mean().idxmax()
        lg, ys = [], []
        for d in df[df.model == best].dir:
            lg.append(np.load(os.path.join(d, "test_logits.npy")))
            ys.append(np.load(os.path.join(d, "test_labels.npy")))
        lg, ys = np.concatenate(lg), np.concatenate(ys)
        pairs = A.confusion_figure(lg, ys, data.classes, os.path.join(out, f"confusion_{best}.png"), os.path.join(out, f"confused_pairs_{best}.csv"))
        T = float(df[df.model == best].temperature.mean())
        rc = risk_coverage(softmax(lg / T), ys)
        plt.figure(figsize=(5, 4))
        plt.plot(rc[:, 0], rc[:, 1], marker=".")
        plt.xlabel("coverage (fraction of clips we answer)")
        plt.ylabel("accuracy on answered clips")
        plt.title(f"{best}: answer only when sure")
        plt.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"risk_coverage_{best}.png"), dpi=150)
        plt.close()
        print(f"\nmost confused sign pairs ({best}):", [(a, b, int(c)) for c, a, b in pairs[:5]])
    print("figures written to", out)


# --------------------------------------------------------------------------- analyze bundle
def analyze(cache, exp_dir, out, fold=0, model="transformer"):
    os.makedirs(out, exist_ok=True)
    data = SignData.load(cache)
    ms = {}
    for m in ["lstm", "transformer"]:
        d = os.path.join(exp_dir, f"{m}_f{fold}_s0")
        if os.path.exists(os.path.join(d, "model.pt")):
            ms[m] = (os.path.join(d, "model.pt"), np.load(os.path.join(d, "test_idx.npy")))
    if not ms:
        raise SystemExit("no trained LSTM/Transformer found in " + exp_dir)
    print("1/4 robustness ...")
    A.robustness(ms, data, os.path.join(out, "robustness.png"))
    mm = model if model in ms else next(iter(ms))
    path, idx = ms[mm]
    print(f"2/4 which body part matters ({mm}) ...")
    A.group_importance(path, data, idx, os.path.join(out, f"body_part_importance_{mm}.png"))
    print("3/4 attention ...")
    A.attention_figure(path, data, idx, os.path.join(out, f"attention_{mm}.png"))
    print("4/4 embeddings (t-SNE) ...")
    A.embedding_figure(path, data, idx, os.path.join(out, f"tsne_{mm}.png"))
    print("done ->", out)
