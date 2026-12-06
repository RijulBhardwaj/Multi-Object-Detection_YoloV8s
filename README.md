# Scene Counter: object detection and counting with YOLOv8s

**Live app:** [https://multi-object-dete-9tgbudhadsor7cdgxeky4m.streamlit.app/](https://multi-object-dete-9tgbudhadsor7cdgxeky4m.streamlit.app/)

[![CI](https://github.com/RijulBhardwaj/multi-object-detection_yolov8s/actions/workflows/ci.yml/badge.svg?branch=ccr-89469e25-qxfhkm)](https://github.com/RijulBhardwaj/multi-object-detection_yolov8s/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/multi-object-detection_yolov8s&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py)

A Streamlit app that detects and **counts** objects in images, webcam snapshots and short video clips,
using the bundled `yolov8s.pt` weights on CPU. It also counts people or vehicles crossing a
horizontal line in a video, a simple footfall / traffic counter.

## Screenshots

<img src="docs/screenshots/image-counts.png" width="48%" alt="Image page with per-class counts">
<img src="docs/screenshots/video-footfall.png" width="48%" alt="Video page with counting line and zone">
<img src="docs/screenshots/video-results.png" width="48%" alt="Footfall tracking results">

**Who it is for:** small shop owners, event or parking-lot staff and students who want quick,
inspectable counts without a GPU or an account.

## Business value
A shop, cafe or parking-lot manager with one fixed camera clip can answer: how many people crossed the door
line, how long they stayed in the counter / queue zone (dwell time), where they stood (heatmap) and when it was
busiest (bucketed report, CSV). No account, GPU or subscription; the clip is processed in memory and not stored.

## Features
- **Image:** confidence and NMS IoU sliders, class filter, per-class count table, optional privacy blur of person boxes, download annotated PNG and detections CSV.
- **Video (footfall):** upload a clip (or generate the built-in demo clip). ByteTrack tracking (ultralytics), then:
  - line-crossing counts (down/up) for people / vehicles / both;
  - up to 3 polygon **zones** (text: `Name: x,y x,y x,y` in percent of the frame) with visits, per-visit **dwell time** and occupancy over time;
  - **heatmap** of foot positions on the median of sampled frames (PNG download);
  - **report export**: counts per 1 min / 5 min / 15 min / 1 hour bucket (unique tracks, crossings, zone entries, average dwell, average/peak occupancy), labelled by wall-clock time if you give the clip start; plus raw events CSV;
  - annotated MP4 with optional blur of person boxes.
- **Model selector:** bundled YOLOv8s, or YOLO11n / YOLO11s (downloaded once from GitHub on first use; falls back to the bundled model if the download fails).
- **Webcam:** `st.camera_input` snapshot with the same detection and count table.
- **About:** model info and the 80 COCO classes.

## How it works
`scene_counter.py` (detection, annotation, `LineCounter`, `process_video`, model loading), `footfall.py` (zones,
dwell, heatmap, blur, bucketed report), `demo_clip.py` (demo clip), `streamlit_app.py` (thin UI).
A track counts "down" when its box centre moves from above the line to below it ("up" for the reverse), once per track
and direction. Zone membership uses the box foot point; a visit ends when the track leaves the polygon or is unseen for
2 s (exit time = last seen). Dwell time is a lower bound for visits still open at the end of the clip.

## Metrics and their source
- **Accuracy was not measured by this project.** mAP50-95 on COCO val as reported in the Ultralytics docs
  (checked 2026-12-05 at docs.ultralytics.com/models/yolov8 and /models/yolo11): YOLOv8s **44.9** (claim verified),
  YOLO11n **39.5**, YOLO11s **47.0**. The docs also list CPU ONNX latency (YOLOv8s 128.4 ms, YOLO11n 56.1 ms, YOLO11s 90.0 ms) on their hardware.
- **CPU latency measured here** (`python scripts/benchmark_models.py`, bus.jpg 810x1080, 4-vCPU shared Xeon 2.3 GHz,
  PyTorch CPU, median of 10-15 runs, noisy because the machine was shared; two runs): YOLOv8s 2.1-2.6 s/img, YOLO11n 0.4-0.7 s/img,
  YOLO11s 0.7-2.0 s/img. All three found the same 4 persons / 5 detections on bus.jpg at conf 0.3 (one image, not an accuracy test).
- **Line crossing on a moving clip:** the demo clip has 3 real people (detected in bus.jpg, cut out) moving across the frame,
  ground truth 2 down / 1 up. With the default settings (process every frame) the app counts 2 down / 1 up, asserted in the test suite via the UI. At stride 3
on this fast 10 fps clip it counted 1 down / 1 up because the tracker switched ids mid-crossing, so raise the stride only for slow scenes. This is one synthetic clip, not real footage.

## Limitations
- Only the 80 COCO classes. Small, distant, dark or crowded objects are missed.
- Counts rely on tracker identity: occlusion or ID switches cause missed or double counts (the demo clip run at
  stride 1 produced extra short-lived track ids). A big frame stride makes tracking worse. Verify against a manual tally.
- Blur hides whole person boxes; it is not a face or licence-plate detector and misses undetected people.
- A clip covers only the time it was recorded: the "hourly" report buckets that clip, it does not infer a full day.
- CPU inference is slow on long clips; the app caps processed frames (default 200).
- The annotated MP4 uses H.264 (`avc1`) if the OpenCV build supports it, else `mp4v`, which some browsers will not preview.
- YOLO11 weights need internet on first use; Ultralytics software and weights are AGPL-3.0, check licensing before commercial use.

## Quick start

```bash
git clone https://github.com/RijulBhardwaj/multi-object-detection_yolov8s && cd multi-object-detection_yolov8s
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/multi-object-detection_yolov8s&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py)
One tap: Python 3.13, main file `streamlit_app.py`, no secrets needed.

## Tests

```bash
pip install ruff pytest
ruff check . && pytest -q -m "not network"
```
25 tests pass locally (network-marked test skipped; CI runs `pytest -q -m "not network"`).

## Run locally (details)
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
pytest -m "not network"   # add no marker to also run the weights-download test
```

## Deploy
share.streamlit.io: repository branch `ccr-89469e25-qxfhkm`, main file `streamlit_app.py`, Python 3.13, no secrets needed.
`packages.txt` installs the OpenCV system libraries. The YOLOv8s weights ship in the repo (22.6 MB); YOLO11 weights download on demand into `~/.cache/scene_counter`.
CI (`.github/workflows/ci.yml`): ruff, bandit, pytest (network tests skipped).

