"""python -m bdsl <step> ...   (see README for the order)"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(prog="bdsl", description="Bangla Sign Language recognition - step by step")
    sp = ap.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("manifest", help="STEP 1: list the dataset videos -> manifest.csv")
    s.add_argument("--root", required=True)
    s.add_argument("--out", default="work/manifest.csv")
    s.add_argument("--signer-regex", default=r"[Ss](?:igner)?[_\- ]?(\d+)")
    s.add_argument("--label-regex", default=None)

    s = sp.add_parser("check", help="STEP 2: test MediaPipe on ONE video and show what it detects")
    s.add_argument("--video", required=True)
    s.add_argument("--out", default="work/check")
    s.add_argument("--backend", default="auto")

    s = sp.add_parser("extract", help="STEP 3: videos -> landmark files (slow, resumable)")
    s.add_argument("--manifest", default="work/manifest.csv")
    s.add_argument("--out", default="work/landmarks")
    s.add_argument("--backend", default="auto")
    s.add_argument("--stride", type=int, default=1, help="2 = use every 2nd frame (2x faster)")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--limit-per-class", type=int, default=None, help="quick subset for early tests")

    s = sp.add_parser("cache", help="STEP 4: landmarks -> clean features file")
    s.add_argument("--manifest", default="work/manifest.csv")
    s.add_argument("--landmarks", default="work/landmarks")
    s.add_argument("--out", default="work/cache_body.npz")
    s.add_argument("--norm", default="body", choices=["body", "none"])

    s = sp.add_parser("show", help="draw what the preprocessing does to one clip")
    s.add_argument("--npy", required=True)
    s.add_argument("--out", default="work/pipeline.png")

    s = sp.add_parser("run", help="STEP 5: train + test models (signer-independent)")
    s.add_argument("--cache", default="work/cache_body.npz")
    s.add_argument("--out", default="work/results/main")
    s.add_argument("--models", nargs="+", default=["svm", "lstm", "transformer"])
    s.add_argument("--protocol", default="signer", choices=["signer", "random"])
    s.add_argument("--folds", type=int, default=1, help="how many folds to run (6 = full cross-validation)")
    s.add_argument("--n-folds", type=int, default=6)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--epochs", type=int, default=60)
    s.add_argument("--mirror", type=float, default=0.0)

    s = sp.add_parser("report", help="STEP 6: tables and figures from the results")
    s.add_argument("--cache", default="work/cache_body.npz")
    s.add_argument("--results", default="work/results/main")
    s.add_argument("--out", default="work/report")

    s = sp.add_parser("analyze", help="STEP 7: robustness, body-part importance, attention, t-SNE")
    s.add_argument("--cache", default="work/cache_body.npz")
    s.add_argument("--results", default="work/results/main")
    s.add_argument("--out", default="work/analysis")
    s.add_argument("--fold", type=int, default=0)
    s.add_argument("--model", default="transformer")

    s = sp.add_parser("ablate", help="STEP 8: remove one idea at a time and measure the damage")
    s.add_argument("--cache", default="work/cache_body.npz")
    s.add_argument("--cache-none", default=None, help="cache built with --norm none, to test body normalisation")
    s.add_argument("--out", default="work/results/ablation")
    s.add_argument("--model", default="transformer")
    s.add_argument("--folds", type=int, default=3)
    s.add_argument("--n-folds", type=int, default=6)
    s.add_argument("--epochs", type=int, default=40)

    s = sp.add_parser("export", help="STEP 9: ONNX export + speed test")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", default="work/model.onnx")

    s = sp.add_parser("demo", help="STEP 10: live webcam demo (or --source video.mp4)")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--source", default="0")
    s.add_argument("--labels", default=None, help="labels.csv: label,bangla,english")
    s.add_argument("--font", default=None)
    s.add_argument("--conf", type=float, default=0.5)
    s.add_argument("--backend", default="auto")
    s.add_argument("--save", default=None, help="record the demo to this .mp4 (a safe backup for your presentation)")

    s = sp.add_parser("bench", help="speed report: FPS and delay per prediction on this computer")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--source", default="0", help="camera index or a video file")
    s.add_argument("--seconds", type=int, default=20)
    s.add_argument("--backend", default="auto")
    s.add_argument("--out", default="work/bench.json")

    a = ap.parse_args()

    if a.cmd == "manifest":
        from .pipeline import make_manifest
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        make_manifest(a.root, a.out, a.signer_regex, a.label_regex)
    elif a.cmd == "check":
        import cv2
        from .analysis import pipeline_figure
        from .demo import draw_skeleton
        from .landmarks import LandmarkExtractor, extract_video
        os.makedirs(a.out, exist_ok=True)
        ex = LandmarkExtractor(a.backend)
        print("MediaPipe backend:", ex.backend)
        lm = extract_video(a.video, ex)
        np.save(os.path.join(a.out, "check.npy"), lm)
        print(f"{len(lm)} frames | pose found in {100 * np.mean(~np.isnan(lm[:, 1, 0])):.0f}% | "
              f"left hand in {100 * np.mean(~np.isnan(lm[:, 7, 0])):.0f}% | right hand in {100 * np.mean(~np.isnan(lm[:, 28, 0])):.0f}% of frames")
        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, len(lm) // 2)
        ok, fr = cap.read()
        if ok:
            draw_skeleton(fr, lm[len(lm) // 2], mirror=False)
            cv2.imwrite(os.path.join(a.out, "middle_frame.png"), fr)
        pipeline_figure(lm, os.path.join(a.out, "pipeline.png"))
        print("pictures saved in", a.out, " -> open middle_frame.png: do the dots sit on the hands?")
    elif a.cmd == "extract":
        from .landmarks import extract_all
        extract_all(a.manifest, a.out, a.backend, "models", a.stride, a.workers, a.limit_per_class)
    elif a.cmd == "cache":
        from .dataset import build_cache
        build_cache(a.manifest, a.landmarks, a.out, a.norm)
    elif a.cmd == "show":
        from .analysis import pipeline_figure
        info = pipeline_figure(np.load(a.npy), a.out)
        print({k: v for k, v in info.items() if k != "steps"}, "->", a.out)
    elif a.cmd == "run":
        from .pipeline import run_cv
        run_cv(a.cache, a.out, a.models, a.protocol, a.folds, a.n_folds, a.seeds, a.epochs, mirror=a.mirror)
    elif a.cmd == "report":
        from .pipeline import report
        report(a.results, a.cache, a.out)
    elif a.cmd == "analyze":
        from .pipeline import analyze
        analyze(a.cache, a.results, a.out, a.fold, a.model)
    elif a.cmd == "ablate":
        from .pipeline import ablate
        ablate(a.cache, a.out, a.model, a.folds, a.n_folds, a.epochs, a.cache_none)
    elif a.cmd == "export":
        from .export import export_onnx
        export_onnx(a.ckpt, a.out)
    elif a.cmd == "bench":
        from .bench import run_bench
        run_bench(a.ckpt, a.source, a.seconds, a.backend, a.out)
    elif a.cmd == "demo":
        from .demo import run_demo
        run_demo(a.ckpt, a.source, a.labels, a.font, a.conf, a.backend, save=a.save)


if __name__ == "__main__":
    main()
