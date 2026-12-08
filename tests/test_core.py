from pathlib import Path

import cv2
import pytest
import ultralytics

import scene_counter as sc

BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


@pytest.fixture(scope="module")
def model():
    return sc.load_model()


def test_line_counter_directions_and_once():
    lc = sc.LineCounter(100)
    assert lc.update(1, "person", 50) is None
    assert lc.update(1, "person", 120) == "down"
    assert lc.update(1, "person", 130) is None
    assert lc.update(1, "person", 80) == "up"
    assert lc.update(2, "car", 150) is None
    assert lc.update(2, "car", 90) == "up"
    assert lc.down == {"person": 1} and lc.up == {"person": 1, "car": 1}
    assert lc.total_up == 2


def test_count_table_and_empty():
    import pandas as pd
    assert sc.count_table(pd.DataFrame(columns=sc.COLUMNS)).empty
    img = sc.decode_image(BUS.read_bytes())
    df = sc.detect(sc.load_model(), img, conf=0.3)
    t = sc.count_table(df)
    assert int(t.loc[t["class"] == "person", "count"].iloc[0]) >= 3
    assert "bus" in set(t["class"])


def test_class_filter_and_conf(model):
    img = sc.decode_image(BUS.read_bytes())
    df = sc.detect(model, img, conf=0.3, classes=[5])
    assert set(df["class"]) == {"bus"}
    assert len(sc.detect(model, img, conf=0.95)) <= len(sc.detect(model, img, conf=0.1))


def test_blank_image_and_annotate(model):
    img = sc.synthetic_scene()
    df = sc.detect(model, img, conf=0.5)
    out = sc.annotate(img, df)
    assert out.shape == img.shape
    assert sc.encode_png(out)[:4] == b"\x89PNG"


def test_decode_bad_bytes():
    with pytest.raises(ValueError):
        sc.decode_image(b"not an image")


def test_process_video(model, tmp_path):
    img = cv2.imread(str(BUS))  # 810x1080; pan a window down the image
    p = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for i in range(12):
        y = i * 20
        w.write(cv2.resize(img[y:y + 700, 0:810], (640, 480)))
    w.release()
    r = sc.process_video(model, p, conf=0.3, stride=2, max_frames=6, count_classes=["person", "bus"])
    assert r.frames_processed == 6
    assert not r.timeline.empty
    assert r.video_path and Path(r.video_path).stat().st_size > 0
    with pytest.raises(ValueError):
        sc.process_video(model, str(tmp_path / "missing.mp4"))


def test_demo_clip_line_crossing_matches_ground_truth(model, tmp_path):
    """Real detected people (cut from bus.jpg) moving across the frame; compare to known truth."""
    import demo_clip
    import footfall as ff
    p = str(tmp_path / "demo.mp4")
    gt = demo_clip.make_demo_clip(model, p)
    zones = ff.parse_zones("Lower: 0,50 100,50 100,100 0,100", 640, 480)
    r = sc.process_video(model, p, conf=0.3, stride=1, max_frames=60, count_classes=["person"],
                         zones=zones, blur_classes=["person"])
    assert r.totals == {"down": gt["down"], "up": gt["up"]}
    assert set(r.events["event"]) >= {"down", "up", "enter:Lower", "exit:Lower"}
    assert len(r.visits) >= 3 and (r.visits["dwell_s"] > 0).any()
    assert r.heatmap is not None and r.heatmap.shape == (480, 640, 3)
    rep = ff.bucket_report(r.events, r.tracks, r.visits, r.occupancy, 60)
    assert int(rep["crossed_down"].sum()) == gt["down"] and int(rep["crossed_up"].sum()) == gt["up"]
    assert sc.first_frame(p).shape == (480, 640, 3)
    assert sc.first_frame(str(tmp_path / "nope.mp4")) is None


def test_resolve_weights_bundled_unknown_and_download_failure(monkeypatch, tmp_path):
    assert sc.resolve_weights("yolov8s.pt") == sc.WEIGHTS
    with pytest.raises(ValueError):
        sc.resolve_weights("evil.pt")
    monkeypatch.setattr(sc, "MODEL_DIR", tmp_path)
    import urllib.request

    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(ValueError, match="Could not download"):
        sc.resolve_weights("yolo11n.pt")
    assert not list(tmp_path.iterdir())


@pytest.mark.network
def test_yolo11n_downloads_and_detects(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "MODEL_DIR", tmp_path)
    m = sc.load_model("yolo11n.pt")
    img = sc.decode_image(BUS.read_bytes())
    assert "person" in set(sc.detect(m, img, conf=0.3)["class"])
