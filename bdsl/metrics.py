"""Everything we report, in one place."""
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def topk(logits, y, k):
    k = min(k, logits.shape[1])
    return float((np.argsort(-logits, 1)[:, :k] == y[:, None]).any(1).mean())


def ece(probs, y, bins=15):
    """Expected calibration error: do '80% confident' predictions turn out right 80% of the time?"""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def fit_temperature(logits, y):
    """Temperature scaling: one number T so that softmax(logits / T) is honest. Fit on the validation set."""
    z, t = torch.tensor(logits, dtype=torch.float32), torch.tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / logT.exp(), t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp().detach())


def risk_coverage(probs, y, n=50):
    """If we only answer when confidence >= threshold: (coverage, accuracy on the answered ones)."""
    conf, ok = probs.max(1), probs.argmax(1) == y
    ths = np.quantile(conf, np.linspace(0, 0.95, n))
    return np.array([[(conf >= t).mean(), ok[conf >= t].mean()] for t in ths])


def summarize(logits, y, signer=None, probs=None):
    probs = softmax(logits) if probs is None else probs
    pred = logits.argmax(1)
    out = dict(top1=float((pred == y).mean()), top5=topk(logits, y, 5),
               macro_f1=float(f1_score(y, pred, average="macro")), ece=ece(probs, y))
    if signer is not None:
        out["per_signer"] = {int(s): float((pred[signer == s] == y[signer == s]).mean()) for s in np.unique(signer)}
    return out


def confusion(logits, y, n_classes):
    return confusion_matrix(y, logits.argmax(1), labels=np.arange(n_classes))


def latency_ms(model, t, d, runs=200, threads=1):
    """Median and 95th-percentile time to classify ONE clip on the CPU."""
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    x = torch.randn(1, t, d)
    ts = []
    with torch.no_grad():
        for i in range(runs + 20):
            t0 = time.perf_counter()
            model(x)
            if i >= 20:
                ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))
