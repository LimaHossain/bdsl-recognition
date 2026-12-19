"""The live-recognition logic, kept separate from the camera so it can be tested without one.

Feed it one landmark frame at a time. It decides:   idle  ->  signing  ->  (sign finished)  ->  prediction.
  * A sign starts when a raised hand is seen for a few frames.
  * It ends when hands have been down for ~8 frames (or the clip gets too long).
  * While signing, a live guess is shown (smoothed over time). When the sign ends, the final answer is made on the whole clip.
  * If the confidence is below the threshold the answer is "not sure" instead of a random word.
"""
import time
from collections import deque

import numpy as np
import torch

from .analysis import load_ckpt
from .features import ACTIVE_Y, FeatureCfg, assemble, preprocess_clip, resample_clip
from .layout import LH, P_LSH, P_RSH, RH
from .metrics import softmax


class SignRecognizer:
    def __init__(self, ckpt, conf_thr=0.5, min_active=3, end_gap=8, max_len=150, live_stride=6, ema=0.6):
        self.model, self.ck = load_ckpt(ckpt)
        self.cfg = FeatureCfg(**self.ck["cfg"])
        self.classes, self.T = self.ck["classes"], self.ck.get("temperature") or 1.0
        self.conf_thr, self.min_active, self.end_gap, self.max_len = conf_thr, min_active, end_gap, max_len
        self.live_stride, self.ema = live_stride, ema
        self.cls_times = []                  # milliseconds of every classification (for the benchmark)
        self.reset()

    def reset(self):
        self.state, self.seg, self.gap, self.n_active = "idle", [], 0, 0
        self.recent = deque(maxlen=6)
        self.ref = None                      # running estimate of (shoulder centre, shoulder width)
        self.live_p = None
        self.last_ms = 0.0

    # --- is a hand raised in this frame? -------------------------------------------------------
    def _active(self, f):
        sh = f[[P_LSH, P_RSH], :2]
        if not np.isnan(sh).any():
            c, s = sh.mean(0), max(float(np.linalg.norm(sh[0] - sh[1])), 1e-3)
            self.ref = (c, s) if self.ref is None else (0.9 * self.ref[0] + 0.1 * c, 0.9 * self.ref[1] + 0.1 * s)
        if self.ref is None:
            return False
        for sl in (LH, RH):
            w = f[sl.start]
            if not np.isnan(w[1]) and (w[1] - self.ref[0][1]) / self.ref[1] < ACTIVE_Y:
                return True
        return False

    # --- classify a list of frames -----------------------------------------------------------------
    def classify(self, frames):
        t0 = time.perf_counter()
        X, M, _ = preprocess_clip(np.stack(frames), norm=self.ck["norm"])
        x, m = resample_clip(X, M, self.cfg.t_out)
        F = ((assemble(x, m, self.cfg) - self.ck["mu"]) / self.ck["sd"]).astype(np.float32)
        with torch.no_grad():
            lg = self.model(torch.from_numpy(F)[None]).numpy()
        self.last_ms = (time.perf_counter() - t0) * 1000
        self.cls_times.append(self.last_ms)
        return softmax(lg / self.T)[0]

    def _top(self, p, k=3):
        o = np.argsort(-p)[:k]
        return [(self.classes[i], float(p[i])) for i in o]

    # --- main entry: one frame in, one status dict out ------------------------------------------
    def push(self, frame):
        act = self._active(frame)
        out = dict(state=self.state, live=None, final=None)
        if self.state == "idle":
            self.recent.append(frame)
            self.n_active = self.n_active + 1 if act else 0
            if self.n_active >= self.min_active:
                self.state, self.seg, self.gap, self.live_p = "signing", list(self.recent), 0, None
        else:
            self.seg.append(frame)
            self.gap = 0 if act else self.gap + 1
            if len(self.seg) >= 12 and len(self.seg) % self.live_stride == 0:
                p = self.classify(self.seg)
                self.live_p = p if self.live_p is None else self.ema * self.live_p + (1 - self.ema) * p
            if self.live_p is not None:
                out["live"] = self._top(self.live_p, 1)[0]
            if self.gap >= self.end_gap or len(self.seg) >= self.max_len:
                seg = self.seg[:len(self.seg) - max(self.gap - 3, 0)]
                self.state, self.n_active, self.live_p = "idle", 0, None
                self.recent.clear()
                self.seg = []
                if len(seg) >= 10:
                    p = self.classify(seg)
                    top = self._top(p)
                    out["final"] = dict(label=top[0][0], conf=top[0][1], top3=top, accepted=top[0][1] >= self.conf_thr, ms=self.last_ms)
            out["state"] = self.state
        return out
