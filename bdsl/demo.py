"""Live webcam demo (or run it on a video file). Press q to quit, r to clear the history."""
import csv
import os
import time
from collections import deque

import cv2
import numpy as np

from .landmarks import LandmarkExtractor
from .layout import HAND_EDGES, LH, POSE_EDGES, RH
from .realtime import SignRecognizer

FONTS = [  # first one that exists is used for Bangla text
    "C:/Windows/Fonts/Nirmala.ttf", "C:/Windows/Fonts/vrinda.ttf",
    "/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc", "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf", "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]


def load_names(path):
    """labels.csv with columns: label,bangla,english  (optional but makes the demo much nicer)."""
    names = {}
    if path and os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            names[r["label"]] = (r.get("bangla") or r["label"], r.get("english") or "")
    return names


class TextDrawer:
    """cv2.putText cannot draw Bangla. PIL can, if the font and the 'raqm' shaping engine are available."""

    def __init__(self, font_path=None):
        from PIL import ImageFont, features
        self.ok, self.fonts = False, {}
        self.path = next((p for p in ([font_path] if font_path else []) + FONTS if os.path.exists(p)), None)
        self.raqm = features.check("raqm")
        if self.path:
            self.ImageFont = ImageFont
            self.ok = True
        if not self.ok or not self.raqm:
            print("NOTE: Bangla font or text-shaping not available, so Bangla letters may look broken. "
                  "Pass --font <path to a Bangla .ttf> or rely on the English names.")

    def draw(self, img, text, xy, size=40, color=(255, 255, 255)):
        from PIL import Image, ImageDraw
        if not self.ok:
            cv2.putText(img, text.encode("ascii", "replace").decode(), (xy[0], xy[1] + size), cv2.FONT_HERSHEY_SIMPLEX, size / 40, color[::-1], 2)
            return img
        f = self.fonts.setdefault(size, self.ImageFont.truetype(self.path, size))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil).text(xy, text, font=f, fill=color)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_skeleton(img, lm, mirror):
    H, W = img.shape[:2]
    px = lambda p: (int(W - p[0] * H) if mirror else int(p[0] * H), int(p[1] * H))   # stored units are "height units"
    for sl, col, edges in ((slice(0, 7), (200, 200, 200), POSE_EDGES), (LH, (90, 90, 255), HAND_EDGES), (RH, (255, 150, 60), HAND_EDGES)):
        p = lm[sl]
        for a, b in edges:
            if not (np.isnan(p[a]).any() or np.isnan(p[b]).any()):
                cv2.line(img, px(p[a]), px(p[b]), col, 2)
        for q in p:
            if not np.isnan(q).any():
                cv2.circle(img, px(q), 3, col, -1)


def run_demo(ckpt, source=0, labels=None, font=None, conf=0.5, backend="auto", mirror=True, save=None):
    rec = SignRecognizer(ckpt, conf_thr=conf)
    ex = LandmarkExtractor(backend)
    names, td = load_names(labels), TextDrawer(font)
    name = lambda l: names.get(l, (l, ""))
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {source!r}")
    is_cam = str(source).isdigit()
    hist, final, t_final, fps, t_prev, writer = deque(maxlen=5), None, 0, 0.0, time.time(), None
    print("Running. Raise a hand to sign, lower it when you finish. Press q to quit.")
    while True:
        ok, frame = cap.read()                       # NOTE: the model gets the NORMAL (un-mirrored) frame
        if not ok:
            break
        t0 = time.perf_counter()
        lm = ex.process(frame)
        t_mp = (time.perf_counter() - t0) * 1000
        out = rec.push(lm)
        if out["final"]:
            final, t_final = out["final"], time.time()
            if final["accepted"]:
                hist.appendleft(name(final["label"])[1] or name(final["label"])[0])
        disp = cv2.flip(frame, 1) if (mirror and is_cam) else frame.copy()
        draw_skeleton(disp, lm, mirror and is_cam)
        H, W = disp.shape[:2]
        bar = disp.copy()
        cv2.rectangle(bar, (0, H - 150), (W, H), (25, 25, 25), -1)
        disp = cv2.addWeighted(bar, 0.65, disp, 0.35, 0)
        status = {"idle": "ready - raise a hand to sign", "signing": "signing ..."}[out["state"]]
        cv2.putText(disp, status, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255) if out["state"] == "signing" else (200, 200, 200), 2)
        if out["live"]:
            l, p = out["live"]
            cv2.putText(disp, f"guess: {name(l)[1] or l} ({p:.0%})", (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
        if final and time.time() - t_final < 4:
            bn, en = name(final["label"])
            if final["accepted"]:
                disp = td.draw(disp, bn, (20, H - 145), 56, (255, 255, 255))
                cv2.putText(disp, f"{en}  {final['conf']:.0%}", (20, H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 255, 120), 2)
            else:
                disp = td.draw(disp, "?", (20, H - 145), 56, (255, 200, 120))
                cv2.putText(disp, f"not sure (best: {en or final['label']} {final['conf']:.0%})", (20, H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 200, 255), 2)
            cv2.rectangle(disp, (20, H - 45), (20 + int(300 * final["conf"]), H - 30), (120, 255, 120) if final["accepted"] else (120, 200, 255), -1)
        cv2.putText(disp, "history: " + "  |  ".join(hist), (14, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.putText(disp, f"{fps:4.1f} fps | MediaPipe {t_mp:.0f} ms | model {rec.last_ms:.1f} ms", (W - 360, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if save:
            if writer is None:
                writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
            writer.write(disp)
        cv2.imshow("Bangla Sign Language - live demo", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            hist.clear()
            rec.reset()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
