"""Speed report for the live pipeline: frames per second and delay per prediction, on THIS computer.
Run it on the laptop you will present with:   python -m bdsl bench --ckpt <model.pt> --source 0
(use a webcam and sign a few times, or give a video file)."""
import json
import os
import platform
import time

import numpy as np

from .realtime import SignRecognizer


def measure(rec, frames, extract, max_frames=None, cam_fps=30.0):
    """frames: iterable of images. extract(frame) -> (49,3) landmarks. Returns a dict of timings."""
    t_extract, t_frame, lms = [], [], []
    w0 = time.perf_counter()
    for i, fr in enumerate(frames):
        a = time.perf_counter()
        lm = extract(fr)
        b = time.perf_counter()
        rec.push(lm)
        c = time.perf_counter()
        t_extract.append((b - a) * 1000)
        t_frame.append((c - a) * 1000)
        lms.append(lm)
        if max_frames and i + 1 >= max_frames:
            break
    wall = time.perf_counter() - w0
    if len(lms) < 12:
        raise SystemExit("Too few frames were read. Check the source.")
    seg = lms[-40:]                                   # time the classifier on a realistic 40-frame clip
    cls = []
    for _ in range(60):
        rec.classify(seg)
        cls.append(rec.last_ms)
    pct = lambda v, q: float(np.percentile(v, q))
    t_frame = np.array(t_frame)
    out = dict(
        frames=len(lms), seconds=wall,
        mediapipe_ms_median=pct(t_extract, 50), mediapipe_ms_p95=pct(t_extract, 95),
        per_frame_ms_median=pct(t_frame, 50), per_frame_ms_p95=pct(t_frame, 95),
        share_of_frames_over_budget=float((t_frame > 1000 / cam_fps).mean()),
        sustained_fps=1000 / pct(t_frame, 50),
        classify_ms_median=pct(cls, 50), classify_ms_p95=pct(cls, 95),
        end_gap_frames=rec.end_gap, cam_fps=cam_fps,
    )
    # time from "hands lowered" to the answer: wait for end_gap quiet frames, then one frame step + classification
    out["delay_after_sign_ms"] = rec.end_gap * 1000 / cam_fps + out["per_frame_ms_median"] + out["classify_ms_median"]
    out["system"] = dict(machine=platform.platform(), cpu=platform.processor(), cores=os.cpu_count())
    return out


def report(r):
    lines = [
        f"System: {r['system']['machine']} | {r['system']['cores']} cores",
        f"Frames measured: {r['frames']} in {r['seconds']:.1f} s",
        "",
        "| Quantity | Value |", "| --- | --- |",
        f"| MediaPipe per frame (median / 95th pct) | {r['mediapipe_ms_median']:.1f} / {r['mediapipe_ms_p95']:.1f} ms |",
        f"| Whole pipeline per frame (median / 95th pct) | {r['per_frame_ms_median']:.1f} / {r['per_frame_ms_p95']:.1f} ms |",
        f"| Sustained frame rate the pipeline can keep up with | {r['sustained_fps']:.1f} FPS |",
        f"| Frames slower than one camera frame ({1000 / r['cam_fps']:.0f} ms) | {100 * r['share_of_frames_over_budget']:.1f}% |",
        f"| Classifier time per prediction (median / 95th pct) | {r['classify_ms_median']:.1f} / {r['classify_ms_p95']:.1f} ms |",
        f"| Delay from lowering hands to the answer (estimate) | {r['delay_after_sign_ms']:.0f} ms |",
    ]
    print("\n".join(lines))
    return "\n".join(lines)


def run_bench(ckpt, source="0", seconds=20, backend="auto", out="work/bench.json"):
    import cv2
    from .landmarks import LandmarkExtractor
    rec = SignRecognizer(ckpt)
    ex = LandmarkExtractor(backend)
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {source!r}")
    cam_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if cam_fps < 5 or cam_fps > 120:
        cam_fps = 30.0
    t_end = time.time() + seconds

    def frames():
        while time.time() < t_end:
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
    for _ in range(10):                      # warm-up: first frames are slower
        ok, fr = cap.read()
        if ok:
            ex.process(fr)
    print(f"Measuring for up to {seconds} s. Sign a few words in front of the camera ...")
    r = measure(rec, frames(), ex.process, cam_fps=cam_fps)
    cap.release()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(r, open(out, "w"), indent=1)
    report(r)
    print("saved:", out)
