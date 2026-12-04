# Scene Counter: object detection and counting with YOLOv8s

A Streamlit app that detects and **counts** objects in images, webcam snapshots and short video clips,
using the bundled `yolov8s.pt` weights on CPU. It also counts people or vehicles crossing a
horizontal line in a video, a simple footfall / traffic counter.

**Who it is for:** small shop owners, event or parking-lot staff and students who want quick,
inspectable counts without a GPU or an account.

## Features
- **Image:** confidence and NMS IoU sliders, class filter, per-class count table, download annotated PNG and detections CSV.
- **Video:** upload a clip, process every Nth frame, chart of per-class counts over time, line-crossing counts
  (down/up, for people / vehicles / both) using ultralytics' built-in ByteTrack tracker. Download the annotated MP4 and a counts CSV.
- **Webcam:** `st.camera_input` snapshot with the same detection and count table.
- **About:** model info and the 80 COCO classes.

## How it works
`scene_counter.py` holds all logic (detection, annotation, count tables, `LineCounter`, `process_video`);
`streamlit_app.py` is the thin UI. A track is counted "down" when its box centre moves from above the
line to below it ("up" for the reverse), once per track and direction.

## Metrics and their source
No accuracy was measured by this project. Ultralytics reports **44.9 mAP50-95** for YOLOv8s on the COCO val set
(reported by Ultralytics on COCO val, https://docs.ultralytics.com/models/yolov8/). Tests only check behaviour on the
ultralytics sample image `bus.jpg` and synthetic inputs, not accuracy.

## Limitations
- Only the 80 COCO classes. Small, distant, dark or crowded objects are missed.
- Line counting relies on tracker identity: occlusion or ID switches cause missed or double counts, and a large
  frame stride makes tracking worse. Verify against a manual tally.
- CPU inference is slow on long clips; the app caps processed frames (default 200).
- The annotated MP4 uses H.264 (`avc1`) if the OpenCV build supports it, else `mp4v`, which some browsers will not preview.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
pytest
```

## Deploy
share.streamlit.io, repository branch of your choice, main file `streamlit_app.py` (Python 3.13). The weights ship in the repo (22.6 MB); nothing is downloaded at runtime.
