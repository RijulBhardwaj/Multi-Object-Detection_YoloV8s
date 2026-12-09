# Scene Counter: object detection and counting with YOLOv8s

**Live app:** [https://multi-object-dete-9tgbudhadsor7cdgxeky4m.streamlit.app/](https://multi-object-dete-9tgbudhadsor7cdgxeky4m.streamlit.app/)

[![CI](https://github.com/RijulBhardwaj/multi-object-detection_yolov8s/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/multi-object-detection_yolov8s/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/multi-object-detection_yolov8s&branch=main&mainModule=streamlit_app.py)

A Streamlit app that detects and **counts** objects in images, webcam snapshots and short video clips,
using the bundled `yolov8s.pt` weights on CPU. It also counts people or vehicles crossing a
horizontal line in a video, a simple footfall / traffic counter.

## Screenshots

<img src="docs/screenshots/image-counts.png" width="48%" alt="Image page with per-class counts">
<img src="docs/screenshots/video-footfall.png" width="48%" alt="Video page with counting line and zone">
<img src="docs/screenshots/video-results.png" width="48%" alt="Footfall tracking results">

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

## Use cases

- **Shop, cafe or parking-lot manager** with one fixed camera clip: how many people crossed the door line, how long they stayed in the counter or queue zone (dwell time), where they stood (heatmap) and when it was busiest (bucketed report, CSV).
- **Event staff:** quick people and vehicle counts from a snapshot or short clip, with optional privacy blur of person boxes.
- **Students and tinkerers:** an inspectable detection and tracking pipeline on CPU, with model comparison between YOLOv8s, YOLO11n and YOLO11s.

No account, GPU or subscription is needed; the clip is processed in memory and not stored.

## How it works

```mermaid
flowchart LR
  UI["streamlit_app.py: UI"] --> SC["scene_counter.py: detection, LineCounter, process_video"]
  UI --> FF["footfall.py: zones, dwell, heatmap, blur, report"]
  UI --> DC["demo_clip.py: built-in demo clip"]
  SC --> FF
```

`scene_counter.py` (detection, annotation, `LineCounter`, `process_video`, model loading), `footfall.py` (zones,
dwell, heatmap, blur, bucketed report), `demo_clip.py` (demo clip), `streamlit_app.py` (thin UI).
A track counts "down" when its box centre moves from above the line to below it ("up" for the reverse), once per track
and direction. Zone membership uses the box foot point; a visit ends when the track leaves the polygon or is unseen for
2 s (exit time = last seen). Dwell time is a lower bound for visits still open at the end of the clip.

## Quick start

```bash
git clone https://github.com/RijulBhardwaj/multi-object-detection_yolov8s && cd multi-object-detection_yolov8s
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Tests

```bash
pip install ruff pytest
ruff check . && pytest -q -m "not network"
```

The tests cover the core detection and counting logic, footfall zones and report, and the Streamlit pages (`tests/test_core.py`, `tests/test_footfall.py`, `tests/test_app.py`). Run `pytest` without the marker to also run the weights-download test. CI (`.github/workflows/ci.yml`) runs ruff, bandit and `pytest -q -m "not network"`.

### Deploy

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/multi-object-detection_yolov8s&branch=main&mainModule=streamlit_app.py)

On share.streamlit.io choose branch `main`, main file `streamlit_app.py`, Python 3.13, no secrets. `packages.txt` installs the OpenCV system libraries. The YOLOv8s weights ship in the repo (22.6 MB); YOLO11 weights download on demand into `~/.cache/scene_counter`.

## Metrics and sources

- **Accuracy was not measured by this project.** mAP50-95 on COCO val as reported in the Ultralytics docs
  (checked 2026-12-05 at docs.ultralytics.com/models/yolov8 and /models/yolo11): YOLOv8s **44.9** (claim verified),
  YOLO11n **39.5**, YOLO11s **47.0**. The docs also list CPU ONNX latency (YOLOv8s 128.4 ms, YOLO11n 56.1 ms, YOLO11s 90.0 ms) on their hardware.
- **CPU latency measured here** (`python scripts/benchmark_models.py`, bus.jpg 810x1080, 4-vCPU shared Xeon 2.3 GHz,
  PyTorch CPU, median of 10-15 runs, noisy because the machine was shared; two runs): YOLOv8s 2.1-2.6 s/img, YOLO11n 0.4-0.7 s/img,
  YOLO11s 0.7-2.0 s/img. All three found the same 4 persons / 5 detections on bus.jpg at conf 0.3 (one image, not an accuracy test).
- **Line crossing on a moving clip:** the demo clip has 3 real people (detected in bus.jpg, cut out) moving across the frame,
  ground truth 2 down / 1 up. With the default settings (process every frame) the app counts 2 down / 1 up, asserted in the test suite via the UI. At stride 3on this fast 10 fps clip it counted 1 down / 1 up because the tracker switched ids mid-crossing, so raise the stride only for slow scenes. This is one synthetic clip, not real footage.

## Limitations

- Only the 80 COCO classes. Small, distant, dark or crowded objects are missed.
- Counts rely on tracker identity: occlusion or ID switches cause missed or double counts (the demo clip run at
  stride 1 produced extra short-lived track ids). A big frame stride makes tracking worse. Verify against a manual tally.
- Blur hides whole person boxes; it is not a face or licence-plate detector and misses undetected people.
- A clip covers only the time it was recorded: the "hourly" report buckets that clip, it does not infer a full day.
- CPU inference is slow on long clips; the app caps processed frames (default 200).
- The annotated MP4 uses H.264 (`avc1`) if the OpenCV build supports it, else `mp4v`, which some browsers will not preview.
- YOLO11 weights need internet on first use; Ultralytics software and weights are AGPL-3.0, check licensing before commercial use.

## Project structure

```text
streamlit_app.py     Streamlit UI (Image, Video, Webcam, About)
scene_counter.py     Detection, annotation, LineCounter, process_video, model loading
footfall.py          Zones, dwell time, heatmap, blur, bucketed report
demo_clip.py         Built-in demo clip generator
scripts/             benchmark_models.py (CPU latency benchmark)
tests/               Core, footfall and app tests
docs/                Screenshots and DECISIONS.md
yolov8s.pt           Bundled YOLOv8s weights
```

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
