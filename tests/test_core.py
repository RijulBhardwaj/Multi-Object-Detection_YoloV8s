import cv2
import numpy as np
import pytest
import ultralytics
from pathlib import Path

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
