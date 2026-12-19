# Real-time Bangla Sign Language (BdSL) recognition

Recognises 60 Bangla signs (BdSLW60 dataset) from a webcam. MediaPipe finds body and hand landmarks, and a small
Transformer (compared with a BiLSTM and an SVM baseline) names the sign. Evaluation is **signer-independent**:
the test signers never appear in training.

Tested on: Windows 11, Python 3.11.9, torch 2.15.0 (CPU), opencv 5.1.0, mediapipe 1.2.3.

## 1. Setup (Windows PowerShell; macOS/Linux: use `python3` and `source venv/bin/activate`)
```
python --version                      # use Python 3.11 (3.12 may work; very new versions often lack wheels)
python -m venv venv
venv\Scripts\Activate.ps1             # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
pip install -r requirements.txt
pip install kagglehub                 # only needed to download the dataset
python -c "import torch, cv2, mediapipe; print(torch.__version__, cv2.__version__, mediapipe.__version__)"
```
The first MediaPipe run downloads two small model files (`hand_landmarker.task`, `pose_landmarker_full.task`) into `models/`. This needs internet once.

## 2. Data: BdSLW60 (Kaggle `hasaniut/bdslw60videoclips`, version 2, 30 FPS, 9,307 clips, 60 signs, 18 signers)
```
python -c "import kagglehub; print(kagglehub.dataset_download('hasaniut/bdslw60videoclips'))"
```
Use the printed folder as `ROOT`. Folder name = sign. File name `U12W8F_trial_8_R.mp4`: `U12` = signer 12.

| Step | Command | What you should see |
|---|---|---|
| 1 | `python -m bdsl manifest --root "ROOT" --out work\manifest.csv --signer-regex "U(\d+)W"` | `9307 videos, 60 labels, 18 signers` |
| 2 | `python -m bdsl check --video "ROOT\dada\U12W8F_trial_8_R.mp4"` | % of frames with pose/hands; `work/check/middle_frame.png` should show dots on the hands |
| 3 | `python -m bdsl extract --limit-per-class 36 --stride 2 --workers 2` | progress bar. Takes about 1.5 h for the subset; resumable. Subset = 2 clips per sign per signer (all 18 signers) |
| 4 | `python -m bdsl cache` | `cache: 1542 clips, 60 classes, 18 signers` |
| 5 | `python -m bdsl run --models lstm transformer --mirror 0.5 --folds 6 --out work\results\mirror` (quick test: `--folds 1`) | per-epoch loss/accuracy, then top-1 / top-5 / macro-F1 per model |
| 6 | `python -m bdsl report` | `work/report/summary.md`, confusion matrix, risk-coverage curve |
| 7 | `python -m bdsl analyze` | robustness, body-part importance, attention and t-SNE pictures |
| 8 | `python -m bdsl ablate` | what each design choice is worth |
| 9 | `python -m bdsl bench --ckpt work\results\mirror\transformer_f0_s0\model.pt --source 0` | FPS and delay per prediction on your laptop -> `work/bench.json` |
| 10 | `python -m bdsl demo --ckpt work\results\mirror\transformer_f0_s0\model.pt --labels labels.csv --save backup_demo.mp4` | live webcam window (press q to quit) |

Use `--limit-per-class 72` (or omit it) to extract more clips; finished files are skipped, so it is resumable.

## 3. Results: mean +- std over 6 signer-independent folds (1,542 clips, 18 signers, 1 seed)
Neural models trained with left-right mirror augmentation (`--mirror 0.5`, chosen after the ablation); the SVM uses no augmentation.

| Model | Top-1 | Top-5 | Macro-F1 | Parameters | CPU ms / clip |
|---|---|---|---|---|---|
| SVM | 73.4 +- 9.0 | 86.3 +- 7.6 | 71.0 +- 11.1 | - | - |
| BiLSTM + mirror | 77.1 +- 4.0 | 94.0 +- 3.6 | 74.2 +- 5.1 | 711,357 | 2.52 |
| Transformer + mirror | 82.8 +- 7.9 | 95.0 +- 2.9 | 81.3 +- 7.0 | 458,300 | 0.89 |

Without mirror augmentation (first run, same folds): BiLSTM 72.7 +- 6.0 top-1, 91.9 +- 5.6 top-5, 69.5 +- 9.4 F1; Transformer 78.0 +- 8.9 top-1, 91.1 +- 6.7 top-5, 75.3 +- 9.5 F1.
(The ms/clip values come from runs on an idle laptop; timings printed while other work is running are higher.)
Accuracy varies with the test signers. Mirror augmentation was selected using a 3-fold ablation that shares folds with this evaluation, so the gain may be slightly optimistic.

Most confused sign pairs (Transformer + mirror): dadi / baba (7), tattha / denadar (6), chips / cream (6), maa / chacha (5), dulavai / debor (5).

Speed (12-core Windows laptop, CPU only, `python -m bdsl bench`): pipeline sustains about 39 FPS (25.6 ms per frame median; camera gives 30 FPS), classifier 1.7 ms median, about 0.29 s from lowering hands to the answer (most of it is the deliberate 8-frame wait that confirms the sign ended). 10.8% of frames take longer than one camera frame.

## 4. How the live demo cuts the stream into signs
Not a fixed sliding window. A hand-activity rule (`bdsl/realtime.py`): raised wrist for 3 frames starts a sign; both hands down for 8 frames
(about 0.27 s) ends it (max 150 frames); the whole clip is classified once; confidence below 0.5 shows "not sure".

## 5. Code map
```
bdsl/layout.py       landmark layout (49 points)       bdsl/landmarks.py   MediaPipe wrapper, video -> landmarks
bdsl/features.py     cleaning, body normalisation, features   bdsl/dataset.py   cache, signer folds, augmentation
bdsl/models.py       LSTM, Transformer                 bdsl/experiments.py training loop, SVM baseline
bdsl/metrics.py      accuracy, F1, calibration, latency   bdsl/analysis.py   robustness, importance, attention
bdsl/realtime.py     live sign segmentation            bdsl/demo.py        webcam window
bdsl/bench.py        FPS / delay measurement           bdsl/export.py      ONNX export
```

## 6. Demo notes
* `labels.csv` (see `labels_template.csv`): columns `label,bangla,english`. Without it the demo shows folder names.
* Bangla text needs a Bangla font. Windows (Nirmala) works automatically; otherwise use `--font path\to\NotoSansBengali.ttf`.
* Webcam failing? `--source some_video.mp4`, and record a backup now with `--save`.

## 7. Limits
Trained on a signer-balanced subset; isolated words only; one camera set-up; similar-looking signs are confused; fast signing without lowering the hands is not split.

## 8. Use of AI tools
Parts of the code were written with the help of an AI assistant (Claude). I ran, tested and can explain each step.
