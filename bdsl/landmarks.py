"""MediaPipe wrapper: one video frame -> (49, 3) landmark array (NaN where nothing was detected).

Two MediaPipe generations are supported, chosen automatically:
  * 'legacy' : mediapipe.solutions.holistic   (pip install mediapipe==0.10.14 ; models are bundled, works offline)
  * 'tasks'  : HandLandmarker + PoseLandmarker (newer mediapipe ; downloads two small .task model files once)
The SAME extractor must be used for training videos and for the live demo, otherwise the numbers differ.
"""
import os
import urllib.request

import cv2
import numpy as np

from .layout import N_HAND, N_PTS, POSE_IDS

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
}


def assign_hands(pose_wrists, hands):
    """Decide which detected hand is the person's LEFT and which is the RIGHT.
    pose_wrists: (2,2) xy of [left wrist, right wrist] from the pose model, or None.
    hands: list of (points (21,3), fallback_side) where fallback_side is 0=left, 1=right (used only if no pose).
    Matching hands to the pose wrists is more reliable than MediaPipe's own left/right label, which assumes a mirrored image."""
    out = [None, None]
    if not hands:
        return out
    if pose_wrists is None:
        for pts, side in hands:
            if out[side] is None:
                out[side] = pts
        return out
    d = lambda pts, k: float(np.linalg.norm(pts[0, :2] - pose_wrists[k]))
    if len(hands) == 1:
        out[int(d(hands[0][0], 1) < d(hands[0][0], 0))] = hands[0][0]
    else:
        (a, _), (b, _) = hands[:2]
        if d(a, 0) + d(b, 1) <= d(a, 1) + d(b, 0):
            out[0], out[1] = a, b
        else:
            out[0], out[1] = b, a
    return out


def ensure_models(model_dir):
    os.makedirs(model_dir, exist_ok=True)
    paths = {}
    for name, url in MODEL_URLS.items():
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            print(f"downloading {name} (one time) ...")
            urllib.request.urlretrieve(url, p)
        paths[name] = p
    return paths


class LandmarkExtractor:
    def __init__(self, backend="auto", model_dir="models"):
        import mediapipe as mp
        self.mp = mp
        self.backend = backend
        if backend == "auto":
            self.backend = "legacy" if hasattr(mp, "solutions") else "tasks"
        self.model_dir = model_dir
        self._ts = 0
        self._base = 0
        self._last = 0
        self._open()

    def _open(self):
        mp = self.mp
        if self.backend == "legacy":
            self.h = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision
            p = ensure_models(self.model_dir)
            self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=p["hand_landmarker.task"]), running_mode=vision.RunningMode.VIDEO,
                num_hands=2, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4, min_tracking_confidence=0.4))
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=p["pose_landmarker_full.task"]), running_mode=vision.RunningMode.VIDEO))

    def reset(self):
        """Start of a new video: MediaPipe tracks between frames, so forget the previous video."""
        if self.backend == "tasks":
            # re-opening the models costs seconds; instead jump the video clock forward (timestamps must only increase)
            self._base = self._last + 1000
            self._ts = 0
            return
        self.close()
        self._ts = 0
        self._open()

    def close(self):
        for o in ("h", "hand", "pose"):
            if hasattr(self, o):
                try:
                    getattr(self, o).close()
                except Exception:
                    pass
                delattr(self, o)

    def process(self, frame_bgr, ts_ms=None):
        H, W = frame_bgr.shape[:2]
        aspect = W / H
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        arr = lambda lms: np.array([[l.x * aspect, l.y, l.z * aspect] for l in lms], np.float32)
        pose_pts, hands = None, []
        if self.backend == "legacy":
            r = self.h.process(rgb)
            if r.pose_landmarks:
                pose_pts = arr(r.pose_landmarks.landmark)
            for side, lm in ((0, r.left_hand_landmarks), (1, r.right_hand_landmarks)):
                if lm:
                    hands.append((arr(lm.landmark), side))
        else:
            self._ts = int(ts_ms) if ts_ms is not None else self._ts + 33
            ts = self._base + self._ts
            self._last = ts
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            pr, hr = self.pose.detect_for_video(img, ts), self.hand.detect_for_video(img, ts)
            if pr.pose_landmarks:
                pose_pts = arr(pr.pose_landmarks[0])
            for lms, hd in zip(hr.hand_landmarks, hr.handedness):
                # MediaPipe assumes a mirrored image, so for normal frames its 'Left' label is the person's right hand
                hands.append((arr(lms), 1 if hd[0].category_name == "Left" else 0))
        out = np.full((N_PTS, 3), np.nan, np.float32)
        if pose_pts is not None:
            out[:7] = pose_pts[POSE_IDS]
        wr = pose_pts[[15, 16], :2] if pose_pts is not None else None
        left, right = assign_hands(wr, hands)
        if left is not None:
            out[7:7 + N_HAND] = left
        if right is not None:
            out[7 + N_HAND:] = right
        return out


def extract_video(path, ex, stride=1):
    """All frames of a video file -> (T, 49, 3). stride=2 uses every 2nd frame (twice as fast)."""
    ex.reset()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            out.append(ex.process(frame, ts_ms=i * 1000.0 / fps))
        i += 1
    cap.release()
    return np.stack(out) if out else np.zeros((0, N_PTS, 3), np.float32)


# ---- multiprocessing helpers (each worker owns one extractor) ---------------------------------------
_EX = None


def _init(backend, model_dir):
    global _EX
    _EX = LandmarkExtractor(backend, model_dir)


def _work(args):
    path, out, stride = args
    try:
        arr = extract_video(path, _EX, stride)
        np.save(out, arr)
        return path, len(arr), None
    except Exception as e:  # keep going; report at the end
        return path, 0, str(e)


def extract_all(manifest, out_dir, backend="auto", model_dir="models", stride=1, workers=1, limit_per_class=None):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm
    df = pd.read_csv(manifest)
    if limit_per_class:
        # take a few clips from EVERY signer (not the first N files, which would be only 3-4 signers)
        k = max(1, int(round(limit_per_class / max(df.signer.nunique(), 1))))
        df = df.groupby(["label", "signer"], group_keys=False).head(k)
        print(f"subset: {k} clip(s) per sign per signer -> {len(df)} videos from {df.signer.nunique()} signers")
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for v in df.video:
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(v))[0] + ".npy")
        if not os.path.exists(out):                        # resume: skip what is already done
            jobs.append((v, out, stride))
    print(f"{len(df)} videos in manifest, {len(jobs)} still to extract")
    if backend == "auto":
        import mediapipe as mp
        backend = "legacy" if hasattr(mp, "solutions") else "tasks"
        print("MediaPipe backend:", backend)
    if backend == "tasks":
        ensure_models(model_dir)
    errors = []
    if workers <= 1:
        _init(backend, model_dir)
        results = (_work(j) for j in jobs)
        for r in tqdm(results, total=len(jobs)):
            if r[2]:
                errors.append(r)
    else:
        import multiprocessing as mpc
        with ProcessPoolExecutor(workers, mp_context=mpc.get_context("spawn"), initializer=_init, initargs=(backend, model_dir)) as pool:
            for r in tqdm(pool.map(_work, jobs), total=len(jobs)):
                if r[2]:
                    errors.append(r)
    print(f"done. {len(errors)} failures")
    for p, _, e in errors[:10]:
        print("  failed:", p, e)
