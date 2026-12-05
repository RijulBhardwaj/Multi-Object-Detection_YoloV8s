# Decisions (v2 upgrade, 2026-12-05)

Research basis (bounded): Ultralytics docs pages for YOLOv8 and YOLO11 (fetched 2026-12-05) for model metrics;
product/library landscape from background knowledge, not re-fetched: Ultralytics Solutions (ObjectCounter, Heatmap,
RegionCounter), Roboflow `supervision` (PolygonZone, TimeInZone, HeatMapAnnotator), and commercial retail people
counters (door-sensor and camera based). Common complaint class: per-camera licensing/hardware cost and
no way to sanity-check counts; common praise: dwell time and heatmaps are what shop owners actually act on.
Persona: owner/manager of a small shop or cafe with one fixed camera clip who wants "how many people came in, how
long did they stay near the counter, and when is it busiest" without a subscription.

Elephant = what we know about the repo and deploy limits (Streamlit Cloud ~1 GB RAM, CPU only, cold starts).
Goldfish = would a first-time user get it in 10 seconds?

| Item | Elephant | Goldfish | Verdict |
|---|---|---|---|
| Image detect + count table | Works, tested on bus.jpg | Obvious | KEEP |
| Webcam snapshot | Works, same code path | Obvious | KEEP |
| Horizontal line crossing | Correct but only one line; misses with big stride | Clear | KEEP (now verified on a moving clip) |
| Counts-over-time chart | Cheap, fine | Clear | KEEP |
| Bundled yolov8s.pt (22.6 MB) | Zero cold-start download, deploys fine | n/a | KEEP |
| 44.9 mAP claim | Was unverified in README | n/a | KEEP, verified against Ultralytics docs |
| Polygon zones + dwell time | Needs track ids (have ByteTrack); stride affects precision | The number a shop owner acts on | ADD |
| Occupancy heatmap | Cheap: accumulate foot points, render once | Instantly readable | ADD |
| Hourly (bucketed) counts report CSV | Pure pandas, no memory cost | Shareable output | ADD |
| YOLO11n/s selector | Downloads 5/19 MB from GitHub on first use; may fail offline -> fall back to bundled | Dropdown, clear | ADD |
| Moving-clip test / demo clip | No footage in repo; bus.jpg ships with ultralytics | "No footage? try the demo" removes the empty-state | ADD |
| Privacy blur (person boxes) | COCO has no face/plate class; box blur is cheap | Understandable if labelled honestly | ADD (people-box blur only) |
| Face / licence-plate blur | Needs extra detectors (Haar is poor, plate models are separate downloads/licences) | Users would assume it works | CUT |
| Multiple counting lines / any-angle line | More UI, more edge cases | Zones cover most uses | CUT (later) |
| Real-footage sample clip from huggingface.co | Licence checking per clip; not needed for logic tests | n/a | CUT (synthetic demo from real detected people used instead) |

Top ADD list shipped: zones+dwell, heatmap, bucketed report, model selector, demo clip + people blur.
