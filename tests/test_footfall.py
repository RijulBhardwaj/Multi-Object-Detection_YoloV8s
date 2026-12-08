import numpy as np
import pandas as pd
import pytest

import footfall as ff


def test_parse_zones_ok_and_scaling():
    z = ff.parse_zones("A: 0,0 50,0 50,100\n\nB: 10,10 20,10 20,20 10,20", 200, 100)
    assert [x.name for x in z] == ["A", "B"]
    assert z[0].points[1].tolist() == [100.0, 0.0]


@pytest.mark.parametrize("text", ["no colon", "A: 0,0 1,1", "A: 0,0 1,1 x,y", "A: 0,0 101,0 5,5",
                                  "A: 0,0 1,0 1,1\nA: 0,0 1,0 1,1",
                                  "\n".join(f"Z{i}: 0,0 1,0 1,1" for i in range(4))])
def test_parse_zones_errors(text):
    with pytest.raises(ValueError):
        ff.parse_zones(text, 100, 100)


def test_zone_dwell_and_exit_by_gap():
    z = ff.parse_zones("Z: 0,0 100,0 100,100 0,100", 100, 100)[:1]
    z[0].points = np.array([[0, 50], [100, 50], [100, 100], [0, 100]], np.float32)
    zt = ff.ZoneTracker(z, max_gap_s=1.0)
    zt.update(1, "person", 50, 20, 0.0)  # outside
    zt.update(1, "person", 50, 60, 1.0)  # enter
    zt.update(1, "person", 50, 70, 3.0)
    assert zt.occupancy() == {"Z": 1}
    zt.update(1, "person", 50, 10, 4.0)  # exit
    assert zt.visits[0]["dwell_s"] == 3.0
    zt.update(2, "person", 50, 80, 5.0)  # enter, then vanish
    zt.sweep(5.5)
    assert zt.occupancy() == {"Z": 1}
    zt.sweep(7.0)
    assert zt.occupancy() == {"Z": 0}
    assert zt.visits[1]["exit_s"] == 5.0 and zt.visits[1]["dwell_s"] == 0.0
    zt.update(3, "person", 50, 80, 8.0)
    zt.finish(9.0)
    assert len(zt.visits) == 3
    s = zt.summary()
    assert s.loc[0, "visits"] == 3 and s.loc[0, "max_dwell_s"] == 3.0


def test_heatmap_hotspot_location():
    hm = ff.Heatmap(200, 100)
    for _ in range(20):
        hm.add(150, 80)
    base = np.full((100, 200, 3), 128, np.uint8)
    out = hm.render(base)
    assert hm.total == 20 and out.shape == base.shape
    diff = np.abs(out.astype(int) - base).sum(axis=2)
    y, x = np.unravel_index(diff.argmax(), diff.shape)
    assert abs(x - 150) < 20 and abs(y - 80) < 20
    assert (ff.Heatmap(10, 10).render(base[:10, :10]) == base[:10, :10]).all()


def test_blur_boxes_changes_only_selected_class():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    df = pd.DataFrame({"class": ["person", "car"], "x1": [10, 60], "y1": [10, 60], "x2": [40, 90], "y2": [40, 90]})
    out = ff.blur_boxes(img, df, ["person"])
    assert not (out[10:40, 10:40] == img[10:40, 10:40]).all()
    assert (out[60:90, 60:90] == img[60:90, 60:90]).all()
    assert out[10:40, 10:40].std() < img[10:40, 10:40].std()


def test_bucket_report():
    events = pd.DataFrame({"time_s": [10, 70, 75, 20, 130], "track_id": [1, 2, 3, 1, 4],
                           "class": ["person"] * 5,
                           "event": ["down", "down", "up", "enter:Z", "enter:Z"]})
    tracks = pd.DataFrame({"track_id": [1, 2, 3, 4], "class": ["person"] * 4, "first_s": [5, 65, 66, 125],
                           "last_s": [30, 80, 90, 140]})
    visits = pd.DataFrame({"zone": ["Z"], "track_id": [1], "class": ["person"], "enter_s": [20.0],
                           "exit_s": [50.0], "dwell_s": [30.0]})
    occ = pd.DataFrame({"time_s": [10, 20, 70], "zone": ["Z"] * 3, "occupancy": [0, 2, 1]})
    r = ff.bucket_report(events, tracks, visits, occ, 60)
    assert r["bucket_start"].tolist() == ["00:00", "01:00", "02:00"]
    assert r["unique_tracks"].tolist() == [1, 2, 1]
    assert r["crossed_down"].tolist() == [1, 1, 0] and r["crossed_up"].tolist() == [0, 1, 0]
    assert r["zone_entries"].tolist() == [1, 0, 1]
    assert r.loc[0, "avg_dwell_s"] == 30.0 and r.loc[0, "peak_occupancy"] == 2
    r2 = ff.bucket_report(events, tracks, visits, occ, 3600, pd.Timestamp("2026-01-05 09:30"))
    assert r2["bucket_start"].tolist() == ["2026-01-05 09:30"] and r2.loc[0, "unique_tracks"] == 4
    assert ff.bucket_report(*[pd.DataFrame()] * 4, 60).empty
