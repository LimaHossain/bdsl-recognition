"""Train and evaluate one model on one split. Used by `run`, `ablate` and everything else."""
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .dataset import AugCfg, SeqDataset, eval_features, split_indices
from .features import FeatureCfg
from .metrics import fit_temperature, latency_ms, softmax, summarize
from .models import build_model, count_params


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pooled(F):
    """Summary vector for the SVM: mean over 4 time segments + overall std. (Only a rough idea of ORDER survives.)"""
    segs = np.array_split(np.arange(F.shape[1]), 4)
    return np.concatenate([F[:, s].mean(1) for s in segs] + [F.std(1)], 1)


def predict(model, F, dev, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(F), bs):
            out.append(model(torch.from_numpy(F[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def fit_torch(model, tr_ds, Fva, yva, epochs, lr, bs, dev, patience, log):
    """AdamW + cosine schedule + label smoothing + early stopping on validation accuracy."""
    loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=len(tr_ds) > bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
        va = float((predict(model, Fva, dev).argmax(1) == yva).mean())
        hist.append(dict(epoch=ep, train_loss=tot / len(tr_ds), val_acc=va))
        log(f"    epoch {ep + 1:3d}/{epochs}  train loss {tot / len(tr_ds):.3f}  val acc {va:.3f}")
        if va > best:
            best, bad, best_state = va, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"    early stop (no improvement for {patience} epochs)")
                break
    model.load_state_dict(best_state)
    return hist


def run_one(data, name, out_dir, protocol="signer", fold=0, n_folds=6, seed=0, cfg=None, aug=None,
            epochs=60, lr=1e-3, bs=64, patience=12, quiet=False, model_kw=None):
    """Returns the metrics dict; saves model + logits in out_dir."""
    log = (lambda *a: None) if quiet else print
    cfg, aug = cfg or FeatureCfg(), aug if aug is not None else AugCfg()
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, te = split_indices(data, protocol, fold, n_folds, seed)
    log(f"[{name}] fold {fold}  train {len(tr)} / val {len(va)} / test {len(te)} clips   "
        f"test signers: {sorted(set(data.signer[te].tolist()))}")
    Ftr = eval_features(data.X[tr], data.M[tr], cfg)
    Fva, Fte = eval_features(data.X[va], data.M[va], cfg), eval_features(data.X[te], data.M[te], cfg)
    mu, sd = Ftr.mean((0, 1)), Ftr.std((0, 1)) + 1e-6          # standardise every feature using TRAIN data only
    Ftr, Fva, Fte = [(f - mu) / sd for f in (Ftr, Fva, Fte)]
    ytr, yva, yte = data.y[tr], data.y[va], data.y[te]
    nC, D = len(data.classes), Ftr.shape[2]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    if name == "svm":
        sc = StandardScaler().fit(pooled(Ftr))
        svm = SVC(kernel="rbf", C=10, gamma="scale", decision_function_shape="ovr").fit(sc.transform(pooled(Ftr)), ytr)
        lte = svm.decision_function(sc.transform(pooled(Fte)))
        res = summarize(lte, yte, data.signer[te], probs=softmax(lte * 5))
        res.update(params=None, latency_ms=None, temperature=None)
        np.save(os.path.join(out_dir, "test_logits.npy"), lte)
        hist = []
    else:
        dev = device()
        model = build_model(name, D, nC, **(model_kw or {})).to(dev)
        tr_ds = SeqDataset(data.X[tr], data.M[tr], ytr, cfg, mu, sd, aug, seed)
        hist = fit_torch(model, tr_ds, Fva, yva, epochs, lr, bs, dev, patience, log)
        lva, lte = predict(model, Fva, dev), predict(model, Fte, dev)
        T = fit_temperature(lva, yva)                            # make the confidence honest
        res = summarize(lte, yte, data.signer[te])
        res_cal = summarize(lte, yte, probs=softmax(lte / T))
        res.update(ece_calibrated=res_cal["ece"], temperature=T, params=count_params(model))
        res["latency_ms"], res["latency_p95_ms"] = latency_ms(model, cfg.t_out, D)
        np.save(os.path.join(out_dir, "test_logits.npy"), lte)
        np.save(os.path.join(out_dir, "val_logits.npy"), lva)
        np.save(os.path.join(out_dir, "val_labels.npy"), yva)
        torch.save(dict(state=model.state_dict(), name=name, in_dim=D, n_classes=nC, cfg=asdict(cfg), mu=mu, sd=sd,
                        classes=data.classes, temperature=T, norm=data.norm, model_kw=model_kw or {}),
                   os.path.join(out_dir, "model.pt"))
    res.update(model=name, fold=fold, seed=seed, protocol=protocol, train_seconds=time.time() - t0, n_test=int(len(te)))
    np.save(os.path.join(out_dir, "test_labels.npy"), yte)
    np.save(os.path.join(out_dir, "test_idx.npy"), te)
    np.save(os.path.join(out_dir, "test_signers.npy"), data.signer[te])
    json.dump(dict(res, history=hist), open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    log(f"[{name}] fold {fold}: top-1 {res['top1']:.3f}  top-5 {res['top5']:.3f}  macro-F1 {res['macro_f1']:.3f}"
        + (f"  params {res['params']:,}  latency {res['latency_ms']:.2f} ms" if res["params"] else ""))
    return res
