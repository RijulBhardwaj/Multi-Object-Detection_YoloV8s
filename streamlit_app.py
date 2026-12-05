"""Scene Counter: object detection and counting with YOLOv8s (CPU). Entry point."""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import demo_clip
import footfall as ff
import scene_counter as sc

st.set_page_config(page_title="Scene Counter", page_icon="🔢", layout="wide")


@st.cache_resource(show_spinner="Loading model weights (YOLO11 downloads once)...")
def _load(weights):
    return sc.load_model(weights)


def get_model():
    """Selected model; the bundled YOLOv8s if the chosen one cannot be downloaded."""
    label = st.session_state.get("model_label", next(iter(sc.MODELS)))
    try:
        return _load(sc.MODELS[label])
    except ValueError as e:
        st.sidebar.error(str(e))
        return _load(sc.MODELS[next(iter(sc.MODELS))])


def model_picker():
    st.sidebar.selectbox("Model", list(sc.MODELS), key="model_label",
                         help="YOLOv8s is bundled. YOLO11 weights download from GitHub on first use.")


def sample_image_bytes():
    import ultralytics
    p = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    return p.read_bytes() if p.exists() else None


def sidebar_settings(key):
    names = sc.class_names(get_model())
    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, key=f"{key}_conf")
    iou = st.sidebar.slider("NMS IoU threshold", 0.1, 0.95, 0.7, 0.05, key=f"{key}_iou")
    chosen = st.sidebar.multiselect("Class filter (empty = all 80)", list(names.values()), key=f"{key}_cls")
    ids = [i for i, n in names.items() if n in chosen] or None
    return conf, iou, ids


def show_detections(rgb, conf, iou, ids, stem):
    df = sc.detect(get_model(), rgb, conf, iou, ids)
    c1, c2 = st.columns([3, 2])
    base = rgb
    if st.sidebar.checkbox("Privacy: blur detected people", key=f"{stem}_blur",
                           help="Blurs each whole person box in the image shown and downloaded. Not a face detector."):
        base = ff.blur_boxes(rgb, df, ["person"])
    ann = sc.annotate(base, df)
    c1.image(ann, caption=f"{len(df)} detections", width="stretch")
    with c2:
        st.subheader("Count per class")
        st.dataframe(sc.count_table(df), hide_index=True, width="stretch")
        st.download_button("Download annotated image (PNG)", sc.encode_png(ann), f"{stem}_annotated.png", "image/png")
        st.download_button("Download detections (CSV)", df.to_csv(index=False), f"{stem}_detections.csv", "text/csv")
    with st.expander("All detections"):
        st.dataframe(df, hide_index=True, width="stretch")


def page_image():
    st.header("Image")
    conf, iou, ids = sidebar_settings("img")
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    sample = sample_image_bytes()
    use_sample = sample is not None and st.button("Use bundled sample image (bus.jpg from the ultralytics package)")
    if use_sample:
        st.session_state["sample"] = True
    data, stem = (up.getvalue(), Path(up.name).stem) if up else (None, "")
    if data is None and st.session_state.get("sample") and sample:
        data, stem = sample, "sample"
    if data is None:
        st.info("Upload an image or use the sample to start.")
        return
    try:
        show_detections(sc.decode_image(data), conf, iou, ids, stem)
    except ValueError as e:
        st.error(str(e))


def _zone_help():
    return ("One zone per line, up to 3: `Name: x,y x,y x,y ...` with x,y in percent of the frame "
            "(0,0 = top-left, 100,100 = bottom-right). Dwell time is measured at the foot point "
            "(bottom-centre of each box).")


DEFAULT_ZONES = "Lower half: 0,50 100,50 100,100 0,100"


def _video_source():
    """Return (bytes, suffix, label) of the clip to analyse, or None."""
    up = st.file_uploader("Upload a short clip", type=["mp4", "avi", "mov", "mkv"])
    if up is not None:
        st.session_state.pop("demo_bytes", None)
        return up.getvalue(), Path(up.name).suffix, up.name
    if st.button("No footage? Generate a demo clip (3 real people cut from bus.jpg walking across the frame)"):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            pass
        try:
            gt = demo_clip.make_demo_clip(get_model(), f.name)
            st.session_state["demo_bytes"] = Path(f.name).read_bytes()
            st.session_state["demo_gt"] = gt
        except ValueError as e:
            st.error(str(e))
        finally:
            Path(f.name).unlink(missing_ok=True)
    if "demo_bytes" in st.session_state:
        gt = st.session_state["demo_gt"]
        st.caption(f"Demo clip ground truth: {gt['down']} cross down, {gt['up']} cross up. Set 'Process every Nth frame' to 1 for this fast-moving clip.")
        return st.session_state["demo_bytes"], ".mp4", "demo clip"
    return None


def page_video():
    st.header("Video: footfall, zones, dwell time, heatmap")
    conf, iou, ids = sidebar_settings("vid")
    st.sidebar.markdown("---")
    preset = st.sidebar.selectbox("Count", list(sc.COUNT_PRESETS))
    line_pct = st.sidebar.slider("Counting line position (% from top)", 5, 95, 50)
    stride = st.sidebar.slider("Process every Nth frame", 1, 10, 3)
    max_frames = st.sidebar.slider("Max processed frames", 20, 600, 200, 10)
    blur = st.sidebar.checkbox("Privacy: blur detected people in the output video", value=False,
                               help="Blurs each whole person box. Not a face detector; missed detections stay visible.")
    st.caption("Tracking is ByteTrack (built into ultralytics). Line: a track counts 'down' when its box centre moves "
               "from above the line to below it, 'up' for the reverse. Zones: visits and dwell time from the foot point.")
    src = _video_source()
    if src is None:
        st.info("Upload a short clip (a few seconds to a minute works best on CPU), or generate the demo clip.")
        return
    data, suffix, label = src
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
    frame = sc.first_frame(f.name)
    if frame is None:
        Path(f.name).unlink(missing_ok=True)
        st.error("Could not read the video file.")
        return
    zone_text = st.text_area("Zones (optional)", DEFAULT_ZONES, help=_zone_help(), height=90)
    try:
        zones = ff.parse_zones(zone_text, frame.shape[1], frame.shape[0])
    except ValueError as e:
        Path(f.name).unlink(missing_ok=True)
        st.error(str(e))
        return
    prev = ff.draw_zones(frame, zones)
    y = int(frame.shape[0] * line_pct / 100)
    prev[max(y - 1, 0):y + 1, :] = (255, 0, 0)
    st.image(prev, caption="First frame with counting line (red) and zones", width=480)
    if not st.button("Run tracking", type="primary"):
        Path(f.name).unlink(missing_ok=True)
        _show_result(label)
        return
    bar = st.progress(0.0, "Processing...")
    try:
        res = sc.process_video(get_model(), f.name, conf, iou, ids, line_pct / 100,
                               sc.COUNT_PRESETS[preset], stride, max_frames, progress=bar.progress,
                               zones=zones, blur_classes=["person"] if blur else None)
    except ValueError as e:
        st.error(str(e))
        return
    finally:
        Path(f.name).unlink(missing_ok=True)
    bar.empty()
    st.session_state["vid_res"] = res
    _show_result(label)


def _show_result(label):
    res = st.session_state.get("vid_res")
    if res is None:
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Crossed down", res.totals["down"])
    m2.metric("Crossed up", res.totals["up"])
    m3.metric("Unique tracks", len(res.tracks))
    m4.metric("Frames processed", res.frames_processed)
    if res.timeline.empty:
        st.warning("Nothing detected. Try a lower confidence threshold.")
    t_counts, t_zones, t_heat, t_report, t_video = st.tabs(
        ["Counts", "Zones and dwell", "Heatmap", "Report export", "Annotated video"])
    with t_counts:
        if not res.timeline.empty:
            st.subheader("Objects per processed frame, by class")
            st.line_chart(res.timeline.pivot_table(index="time_s", columns="class", values="count",
                                                   aggfunc="sum").fillna(0))
        st.subheader("Line crossings by class")
        st.dataframe(res.crossings, hide_index=True)
        st.download_button("Download counts over time (CSV)", res.timeline.to_csv(index=False),
                           "counts_over_time.csv", "text/csv")
    with t_zones:
        if res.zone_summary.empty:
            st.info("No zones defined. Add lines such as `Entrance: 0,60 100,60 100,100 0,100` and run again.")
        else:
            st.dataframe(res.zone_summary, hide_index=True)
            if not res.occupancy.empty:
                st.subheader("Occupancy over time")
                st.line_chart(res.occupancy.pivot_table(index="time_s", columns="zone", values="occupancy",
                                                        aggfunc="max").fillna(0))
            st.subheader("Visits")
            st.dataframe(res.visits, hide_index=True)
            st.caption("Visits still open at the end of the clip are closed at the last time the track was seen, "
                       "so their dwell time is a lower bound.")
    with t_heat:
        if res.heatmap is None:
            st.info("No tracked objects to plot.")
        else:
            st.image(res.heatmap, caption="Where tracked objects stood (foot points, first frame as background)",
                     width="stretch")
            st.download_button("Download heatmap (PNG)", sc.encode_png(res.heatmap), "heatmap.png", "image/png")
    with t_report:
        c1, c2, c3 = st.columns(3)
        bucket = c1.selectbox("Bucket size", list(ff.BUCKETS), index=0, key="bucket")
        d = c2.date_input("Clip start date (optional)", value=None, key="start_d")
        tm = c3.time_input("Clip start time", value=None, key="start_t")
        start = pd.Timestamp.combine(d, tm) if d is not None and tm is not None else None
        rep = ff.bucket_report(res.events, res.tracks, res.visits, res.occupancy, ff.BUCKETS[bucket], start)
        st.caption("Bucket start is an offset into the clip (mm:ss) unless a start date and time are given. "
                   "Counts come from the sampled frames only; a clip covers only the period it was recorded.")
        st.dataframe(rep, hide_index=True)
        st.download_button("Download report (CSV)", rep.to_csv(index=False), "footfall_report.csv", "text/csv")
        st.download_button("Download raw events (CSV)", res.events.to_csv(index=False), "events.csv", "text/csv")
    with t_video:
        if res.video_path and Path(res.video_path).exists():
            data = Path(res.video_path).read_bytes()
            st.video(data)
            st.download_button("Download annotated MP4", data, "annotated.mp4", "video/mp4")
            st.caption("If the preview does not play, the OpenCV build lacks an H.264 encoder; the file still plays in VLC.")
        else:
            st.info("No annotated video was written.")


def page_webcam():
    st.header("Webcam snapshot")
    conf, iou, ids = sidebar_settings("cam")
    shot = st.camera_input("Take a picture")
    if shot is None:
        st.info("Allow camera access and take a picture to count objects in it.")
        return
    show_detections(sc.decode_image(shot.getvalue()), conf, iou, ids, "webcam")


def page_about():
    st.header("About")
    names = sc.class_names(get_model())
    st.markdown(
        "**Scene Counter** runs the bundled **YOLOv8s** weights (`yolov8s.pt`, ~11M parameters, 22.6 MB) on CPU "
        "to detect and count objects; **YOLO11n/s** can be selected in the sidebar (downloaded on first use). "
        "Models are trained on **COCO** (80 classes) and take 640 px input.\n\n"
        "**Accuracy:** Ultralytics docs report mAP50-95 on COCO val of 44.9 (YOLOv8s), 39.5 (YOLO11n) and 47.0 (YOLO11s) "
        "(docs.ultralytics.com/models/yolov8 and /models/yolo11, checked 2026-12-05). "
        "We did not re-measure it, and results on your footage (night, tiny or crowded objects, odd camera angles) can be much worse.\n\n"
        "**Limits:** only the 80 COCO classes; line counting depends on tracker identity, so occlusions can cause "
        "missed or double counts; always check counts against a manual tally before relying on them.")
    st.subheader("Classes")
    st.dataframe(pd.DataFrame({"id": list(names), "class": list(names.values())}), hide_index=True, height=300)


pages = [st.Page(page_image, title="Image", url_path="image", default=True),
         st.Page(page_video, title="Video", url_path="video"),
         st.Page(page_webcam, title="Webcam", url_path="webcam"),
         st.Page(page_about, title="About", url_path="about")]
st.title("Scene Counter")
model_picker()
st.navigation(pages).run()
