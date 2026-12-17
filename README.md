# Fire & Smoke Detection with YOLO26 and OpenCV

**[Live demo](https://omair446.github.io/fire-smoke-detection/)**: runs the model in your browser, on a phone too. Nothing is uploaded.

Detects **fire** and **smoke** in photos, video files, webcams and CCTV/RTSP streams. A YOLO26 model,
trained on the D-Fire dataset (21,527 images), finds the regions. On top of it sits an alarm layer that
ignores one-frame false alarms, saves a snapshot of every alarm, writes an event log and can send the
alert to your phone through Telegram.

![Detection examples](docs/examples.jpg)

## What is included

| Part | File | What it does |
|---|---|---|
| Trained model | `weights/fire_smoke_yolo26n.pt`, `.onnx` | YOLO26n fine-tuned on D-Fire (2 classes: smoke, fire) |
| Command-line detector | `detect.py` | Images, folders, videos, URLs, webcam, RTSP streams |
| Temporal alarm | `firesmoke/alarm.py` | Alarm only when fire/smoke persists for ~1.5 s; no flicker |
| Alerts | `firesmoke/notify.py` | Console beep, Telegram photo message, any JSON webhook |
| Web app | `app.py` | Upload a photo (or use the phone camera) or a video in the browser |
| Dataset tool | `scripts/prepare_dfire.py` | Downloads D-Fire and converts it to YOLO format |
| Training | `scripts/train.py`, `notebooks/FireSmoke_Train_Kaggle_Colab.ipynb` | Retrain on a GPU, including from a phone via Kaggle/Colab |
| Evaluation | `scripts/evaluate.py` | mAP per class plus alarm metrics (detection rate, false-alarm rate) |
| Export | `scripts/export.py` | ONNX, OpenVINO, TFLite (Android), NCNN (Raspberry Pi), TensorRT |

## Results

Measured on the D-Fire **test split**: 4,306 images the model never saw in training, 2,005 of
which contain no fire or smoke. Included model: YOLO26n at 416 px, trained for 4 epochs on a
6,000-image sample of the training split on a 2-core CPU (about 75 minutes, no GPU).

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| All | 0.635 | 0.538 | **0.579** | 0.296 |
| Smoke | 0.675 | 0.584 | 0.630 | 0.344 |
| Fire | 0.594 | 0.492 | 0.528 | 0.248 |

What matters for an alarm is whether an image is flagged at all. At the default thresholds
(fire 0.25, smoke 0.35), judging one still image at a time, before the video time filter:

| | Caught | False alarms |
|---|---|---|
| Fire | **84.8%** of images with fire | 1.6% of images without fire |
| Smoke | 60.5% of images with smoke | 4.0% of images without smoke |
| Fire or smoke | 70.8% of images with either | 3.6% of the 2,005 clean images |

Lower thresholds catch more and raise more false alarms:

| Threshold | Fire caught | Fire false alarms | Smoke caught | Smoke false alarms |
|---|---|---|---|---|
| 0.20 | 88.5% | 2.4% | 76.9% | 10.5% |
| 0.25 | 84.8% | 1.6% | 71.3% | 7.4% |
| 0.30 | 80.1% | 1.1% | 65.5% | 5.7% |
| 0.35 | 73.5% | 0.6% | 60.5% | 4.0% |
| 0.50 | 46.9% | 0.1% | 43.4% | 2.0% |

**Fine detail (tiles)** on a random 1,000-image sample of the same test split (259 with fire,
466 clean), default thresholds:

| | Fire caught | Fire false alarms | Clean images with any false alarm |
|---|---|---|---|
| Normal | 82.6% | 1.8% | 3.4% |
| Fine detail | **89.6%** | 3.1% | 4.3% |

Fine detail finds 4 in 10 of the fire images that normal mode misses, for about one extra false
alarm per 100 clean images.

On `samples/demo_clip.mp4` the smoke alarm switched on 0.9 s after smoke appeared, the fire alarm
0.9 s after fire appeared, and both cleared 1.3 s after the scene was clear again.

**This is a starter model.** Fire is caught well; smoke, especially thin or distant smoke, is
weaker, and bright clouds sometimes score close to the smoke threshold. A second CPU round on 6,000
other training images was tried and did not beat it (validation mAP50 0.582 vs 0.580, with more
false alarms), so more CPU time is not the way forward. Training YOLO26s on all
15,544 training images at 640 px for ~80 epochs on a free GPU (the notebook) should be clearly
more accurate. Run `scripts/evaluate.py` on the new model to get the same tables for it.
Full numbers: `docs/test_report.json`; training curves: `docs/training/`.


## Quick start

### On a phone (no laptop needed)

1. **Try it instantly:** open the live demo, https://omair446.github.io/fire-smoke-detection/ .
   The model runs inside your phone's browser; pick a photo or a video.
2. **Run the full app in Google Colab:** upload `fire-smoke-detection.zip` to Colab, then run
   ```
   !unzip -q fire-smoke-detection.zip
   %cd fire-smoke-detection
   !pip install -q -r requirements.txt
   !python app.py --share
   ```
   Open the `https://….gradio.live` link it prints. You can also do this from the notebook (section 8).
3. **Train the high-accuracy model:** import `notebooks/FireSmoke_Train_Kaggle_Colab.ipynb` into
   Kaggle, turn on a GPU, and press **Save & Run All (Commit)**. It runs in the background; download
   `fire_smoke_results.zip` from the Output tab when it is done, then put `fire_smoke_best.pt` into
   `weights/`. Every tool picks that file automatically.
4. **Permanent website:** the notebook's last cell publishes the web app as a free Hugging Face Space.

### On a PC (Windows, Linux, macOS)

```bash
pip install -r requirements.txt
python detect.py --source samples/indoor_fire.jpg
python detect.py --source samples/demo_clip.mp4
python app.py                     # then open http://127.0.0.1:7860
```

Use Python 3.9 or newer. An NVIDIA GPU is used automatically when PyTorch sees it.

## Detecting

```bash
python detect.py --source photo.jpg                      # one image
python detect.py --source my_folder/                     # every image and video in a folder (+ CSV report)
python detect.py --source video.mp4                      # video file
python detect.py --source 0 --show                       # webcam, live window (press q to quit)
python detect.py --source "rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101" --show   # CCTV camera
python detect.py --source video.mp4 --fire-conf 0.40 --smoke-conf 0.45 --window 2 --stride 2
```

Each run creates `runs/detect/<date_time>/` with:

* `*_detected.jpg` / `*_detected.mp4`: annotated outputs (H.264, plays on phones and in browsers)
* `*_events.csv`: every alarm switching on or off, with time, class, confidence and snapshot
* `snapshots/`: the frame at the moment each alarm started
* `*_summary.json` / `results.json`: machine-readable results

| Option | Default | Meaning |
|---|---|---|
| `--weights` | newest model in `weights/` | `.pt`, `.onnx`, OpenVINO folder, … |
| `--fire-conf` | 0.25 | confidence threshold for fire |
| `--smoke-conf` | 0.35 | confidence threshold for smoke (higher: fog and cloud look like smoke) |
| `--conf` | not set | one threshold for both classes |
| `--imgsz` | the size the model was trained at (416 for the included model) | inference size |
| `--stride` | 1 | analyse every Nth video frame (2-3 makes CPUs much faster) |
| `--window` | 1.5 | seconds of evidence the alarm looks at |
| `--trigger` | 0.6 | share of frames in the window that must show the class |
| `--min-area` | 0 | ignore boxes smaller than this share of the frame (e.g. 0.0005) |
| `--tiles` | off | fine detail: also check overlapping tiles (see below), ~5x slower |
| `--device` | auto | `cpu`, `0` (first GPU) |
| `--show` | off | live window (needs a desktop) |
| `--max-frames` | 0 | stop a stream after N frames |

### Fine detail (tiles) for big photos and distant fire

The model sees every frame shrunk to its input size (416 px for the included model). In a large photo a
thin line of burning hillside or a distant smoke plume can shrink to a few pixels and be missed. With
`--tiles` (a checkbox in the web app, the **Fine detail** switch in the browser demo), the frame is also
cut into a 2×2 grid of overlapping tiles (3×3 above 1600 px), each tile is checked for fire at 2-3× more
detail, and the boxes are merged. Tiles look for **fire only**: in testing, zoomed-in fog, haze and
clouds were read as smoke and smoke false alarms quadrupled. A fire box seen in a tile needs 0.05 more
confidence and is kept only where the full frame also shows at least a faint fire (0.10 or more): a
bright sun, zoomed in, can look like flame, but the full view then shows no fire at all. It costs about
5 model passes per frame (10 for big photos), so it is on by default for photos in the apps and off for
video in the web app.

```bash
python detect.py --source wildfire.jpg --tiles
```

### From Python

```python
import cv2
from firesmoke import FireSmokeDetector, VideoProcessor

det = FireSmokeDetector("weights/fire_smoke_yolo26n.pt", fire_conf=0.25, smoke_conf=0.35)
for d in det.detect(cv2.imread("samples/indoor_fire.jpg")):
    print(d.label, round(d.confidence, 2), d.box)          # fire 0.51 (169, 89, 230, 210)

result = VideoProcessor(det, out_dir="runs/api").run("samples/demo_clip.mp4")
print(result.verdict)                                       # FIRE ALARM raised at 00:10.9
print(result.events)                                        # ALARM_ON / ALARM_OFF with times
```

## How the alarm works

A single frame can fool any detector: a red light, the sun, a camera flash. Real fire and smoke last.
For video and live streams, every analysed frame is added to a short time window (1.5 s by default):

1. The model finds fire and smoke boxes in the frame.
2. Boxes under the confidence threshold (and optionally tiny boxes) are dropped.
3. The alarm for a class switches **on** when it is present in at least 60% of the window's frames.
4. It switches **off** only when that share falls to 15% or less, so it does not flicker.

The window is measured in seconds, so the behaviour is the same at 30 fps on a GPU and at 3 fps on
a Raspberry Pi. Live streams are read on a separate thread that always hands the model the newest
frame, so a slow computer never falls behind, and dropped RTSP connections reconnect automatically.

## Alerts on your phone (Telegram)

1. In Telegram, open **@BotFather**, send `/newbot` and copy the token.
2. Send any message to your new bot, then open
   `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy the number after `"chat":{"id":`.
3. Set two environment variables before running `detect.py`:
   ```bash
   # Linux / macOS / Colab (!export does not persist in Colab: use os.environ instead)
   export FIRESMOKE_TELEGRAM_TOKEN="123456:ABC..."
   export FIRESMOKE_TELEGRAM_CHAT_ID="987654321"
   # Windows PowerShell
   $env:FIRESMOKE_TELEGRAM_TOKEN="123456:ABC..."; $env:FIRESMOKE_TELEGRAM_CHAT_ID="987654321"
   ```
Every alarm then sends the snapshot photo with the class, time and confidence. Repeated alerts for
the same class are held back for 60 s (`--cooldown`). For any other service, set
`FIRESMOKE_WEBHOOK_URL` and the alarm is POSTed there as JSON.

## Training your own model

```bash
# 1. dataset (downloads ~3 GB, converts to YOLO format, 90/10 train/val split + official test split)
python scripts/prepare_dfire.py --out datasets/dfire --max-side 640

# 2. train on a GPU (best results)
python scripts/train.py --data datasets/dfire/dfire.yaml --model yolo26s.pt --epochs 100 --imgsz 640

# 3. evaluate on the held-out test split
python scripts/evaluate.py --weights weights/fire_smoke_yolo26s.pt --data datasets/dfire/dfire.yaml

# 4. export
python scripts/export.py --weights weights/fire_smoke_yolo26s.pt --format onnx
```

* No GPU? Use the notebook on Kaggle (free weekly GPU quota) or Colab.
* Bigger models are more accurate and slower: `yolo26n` < `yolo26s` < `yolo26m` < `yolo26l`.
* `train.py` uses fire-specific augmentation: a very small hue shift (fire colour matters) and no
  vertical flips (smoke rises).
* **Best way to cut false alarms at your site:** record frames from your own camera without fire
  (sunsets, headlights, steam, dust, fog), add them to `images/train` with **empty** label files and
  retrain. To add new fire/smoke images, label them in YOLO format (free tools: Roboflow, CVAT,
  Label Studio).

## Tuning for your camera

| Problem | Try |
|---|---|
| False alarms from sun, lights, reflections | raise `--fire-conf` to 0.35-0.5, raise `--window` to 2-3 |
| Fog, clouds or steam read as smoke | raise `--smoke-conf` to 0.45-0.5, add such frames as negatives and retrain |
| Small, thin or distant fires missed | `--tiles` first; lower `--fire-conf`; train `yolo26s/m` at 640-960 px with the notebook |
| Too slow on a CPU | `--stride 2` or `3`, export to OpenVINO (Intel) or ONNX |
| Alarm reacts too late | lower `--window` to 1.0 or `--trigger` to 0.5 |

## Project structure

```
fire-smoke-detection/
├── detect.py                 command-line detector (images, folders, videos, webcam, RTSP)
├── app.py                    Gradio web app (works on phones)
├── firesmoke/
│   ├── detector.py           FireSmokeDetector: YOLO wrapper, per-class thresholds
│   ├── alarm.py              TemporalAlarm: time-window voting with hysteresis
│   ├── video.py              VideoProcessor, live-stream reader, H.264 writer
│   ├── draw.py               boxes, labels, status banner
│   └── notify.py             Telegram and webhook alerts
├── scripts/
│   ├── prepare_dfire.py      download + convert D-Fire
│   ├── train.py              training
│   ├── evaluate.py           test-set metrics + alarm metrics
│   └── export.py             ONNX / OpenVINO / TFLite / NCNN / TensorRT
├── notebooks/FireSmoke_Train_Kaggle_Colab.ipynb
├── weights/                  trained models
├── samples/                  test images and a demo clip (never used in training)
├── docs/                     live demo (GitHub Pages) + result figures
└── requirements.txt
```

## Limitations

* This is a vision model, not a certified fire-safety device. Use it alongside smoke detectors.
* It sees what a camera sees: fire hidden from view, thick darkness or very distant smoke can be missed.
* The included `yolo26n` model was trained briefly on a CPU (see Results). Retrain with the
  notebook for the best accuracy before relying on it. Its weak spots are thin or distant smoke
  and bright white clouds, which can score close to the smoke threshold.
* `samples/demo_clip.mp4` is made from still test photos with a slow pan and zoom, to show the alarm
  switching on and off; it is not real CCTV footage.

## Credits and licence

* Dataset: **D-Fire** by de Venâncio, Lisboa and Barbosa (2022), CC0-1.0:
  https://github.com/gaia-solutions-on-demand/DFireDataset
* Detector: **Ultralytics YOLO** (YOLO26), AGPL-3.0: https://github.com/ultralytics/ultralytics.
  Because this project uses Ultralytics, publish it under AGPL-3.0 too, or get an Ultralytics
  Enterprise licence for closed-source commercial use.
