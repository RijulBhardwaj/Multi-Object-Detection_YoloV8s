"""Scene Counter: object detection and counting with YOLOv8s (CPU). Entry point."""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import scene_counter as sc

st.set_page_config(page_title="Scene Counter", page_icon="🔢", layout="wide")


@st.cache_resource(show_spinner="Loading YOLOv8s weights...")
def get_model():
    return sc.load_model()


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
    ann = sc.annotate(rgb, df)
    c1.image(ann, caption=f"{len(df)} detections", use_container_width=True)
    with c2:
        st.subheader("Count per class")
        st.dataframe(sc.count_table(df), hide_index=True, use_container_width=True)
        st.download_button("Download annotated image (PNG)", sc.encode_png(ann), f"{stem}_annotated.png", "image/png")
        st.download_button("Download detections (CSV)", df.to_csv(index=False), f"{stem}_detections.csv", "text/csv")
    with st.expander("All detections"):
        st.dataframe(df, hide_index=True, use_container_width=True)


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


def page_video():
    st.header("Video: counts over time and line crossing")
    conf, iou, ids = sidebar_settings("vid")
    st.sidebar.markdown("---")
    preset = st.sidebar.selectbox("Count crossings of", list(sc.COUNT_PRESETS))
    line_pct = st.sidebar.slider("Counting line position (% from top)", 5, 95, 50)
    stride = st.sidebar.slider("Process every Nth frame", 1, 10, 3)
    max_frames = st.sidebar.slider("Max processed frames", 20, 600, 200, 10)
    st.caption("Tracking is ByteTrack (built into ultralytics). A track is counted 'down' when its box centre "
               "moves from above the line to below it, 'up' for the reverse. Large frame strides make tracks less reliable.")
    up = st.file_uploader("Upload a short clip", type=["mp4", "avi", "mov", "mkv"])
    if up is None:
        st.info("Upload a short clip (a few seconds to a minute works best on CPU).")
        return
    if not st.button("Run tracking", type="primary"):
        return
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
        f.write(up.getvalue())
    bar = st.progress(0.0, "Processing...")
    try:
        res = sc.process_video(get_model(), f.name, conf, iou, ids, line_pct / 100,
                               sc.COUNT_PRESETS[preset], stride, max_frames, progress=bar.progress)
    except ValueError as e:
        st.error(str(e))
        return
    finally:
        Path(f.name).unlink(missing_ok=True)
    bar.empty()
    m1, m2, m3 = st.columns(3)
    m1.metric("Crossed down", res.totals["down"])
    m2.metric("Crossed up", res.totals["up"])
    m3.metric("Frames processed", res.frames_processed)
    if res.timeline.empty:
        st.warning("Nothing detected. Try a lower confidence threshold.")
    else:
        st.subheader("Objects per processed frame, by class")
        st.line_chart(res.timeline.pivot_table(index="time_s", columns="class", values="count", aggfunc="sum").fillna(0))
    st.subheader("Line crossings by class")
    st.dataframe(res.crossings, hide_index=True)
    st.download_button("Download counts over time (CSV)", res.timeline.to_csv(index=False), "counts_over_time.csv", "text/csv")
    if res.video_path:
        data = Path(res.video_path).read_bytes()
        st.video(data)
        st.download_button("Download annotated MP4", data, "annotated.mp4", "video/mp4")
        st.caption("If the preview does not play, the OpenCV build lacks an H.264 encoder; the file still plays in VLC.")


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
        "to detect and count objects. The model is trained on **COCO** (80 classes) and takes 640 px input.\n\n"
        "**Accuracy:** Ultralytics reports 44.9 mAP50-95 for YOLOv8s on the COCO val set "
        "(reported by Ultralytics on COCO val; see docs.ultralytics.com/models/yolov8). "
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
st.navigation(pages).run()
