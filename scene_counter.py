"""Core logic for Scene Counter: YOLOv8s detection, counting and line-crossing."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import footfall as ff

WEIGHTS = str(Path(__file__).with_name("yolov8s.pt"))
MODEL_DIR = Path(os.environ.get("SCENE_COUNTER_MODEL_DIR", Path.home() / ".cache" / "scene_counter"))
# label -> weights file. The first is bundled in the repo; the YOLO11 weights are downloaded on first use.
MODELS = {
    "YOLOv8s (bundled)": "yolov8s.pt",
    "YOLO11n (fastest, 5 MB download)": "yolo11n.pt",
    "YOLO11s (more accurate, 19 MB download)": "yolo11s.pt",
}
COUNT_PRESETS = {
    "People": ["person"],
    "Vehicles": ["bicycle", "car", "motorcycle", "bus", "truck"],
    "People + vehicles": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
}
COLUMNS = ["class_id", "class", "confidence", "x1", "y1", "x2", "y2"]


def resolve_weights(name: str) -> str:
    """Path for a weights file: the bundled one, else downloaded once into MODEL_DIR."""
    if name == "yolov8s.pt":
        return WEIGHTS
    if name not in MODELS.values():
        raise ValueError(f"Unknown model '{name}'.")
    target = MODEL_DIR / name
    if not target.exists():
        import urllib.request  # URL is a fixed https GitHub release path (B310 justified below)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}"
        tmp = target.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:  # nosec B310
                f.write(r.read())
            tmp.replace(target)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Could not download {name} ({e}). Use the bundled YOLOv8s instead.") from e
    return str(target)


def load_model(weights: str = WEIGHTS):
    from ultralytics import YOLO

    if weights != WEIGHTS and os.path.sep not in weights:
        weights = resolve_weights(weights)
    return YOLO(weights)


def class_names(model) -> dict[int, str]:
    return dict(model.names)


def _to_df(result, names) -> pd.DataFrame:
    b = result.boxes
    if b is None or len(b) == 0:
        return pd.DataFrame(columns=COLUMNS)
    xyxy = b.xyxy.cpu().numpy()
    df = pd.DataFrame({
        "class_id": b.cls.cpu().numpy().astype(int),
        "confidence": b.conf.cpu().numpy().round(4),
        "x1": xyxy[:, 0].round(1), "y1": xyxy[:, 1].round(1),
        "x2": xyxy[:, 2].round(1), "y2": xyxy[:, 3].round(1),
    })
    df["class"] = df["class_id"].map(names)
    return df[COLUMNS]


def detect(model, rgb: np.ndarray, conf=0.25, iou=0.7, classes=None) -> pd.DataFrame:
    """Run detection on an RGB array. `classes` is a list of class ids (None = all)."""
    res = model.predict(rgb, conf=conf, iou=iou, classes=classes or None, verbose=False)[0]
    return _to_df(res, class_names(model))


def _color(class_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(class_id + 7)
    return tuple(int(v) for v in rng.integers(40, 230, 3))


def annotate(rgb: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Draw boxes and labels on a copy of an RGB image."""
    out = np.ascontiguousarray(rgb.copy())
    for r in df.itertuples():
        c = _color(int(r.class_id))
        p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        cv2.rectangle(out, p1, p2, c, 2)
        label = f"{r._2} {r.confidence:.2f}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(p1[1], th + bl + 2)
        cv2.rectangle(out, (p1[0], y0 - th - bl - 2), (p1[0] + tw + 2, y0), c, -1)
        cv2.putText(out, label, (p1[0] + 1, y0 - bl), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def count_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["class", "count", "mean_confidence"])
    t = df.groupby("class").agg(count=("class", "size"), mean_confidence=("confidence", "mean")).reset_index()
    t["mean_confidence"] = t["mean_confidence"].round(3)
    return t.sort_values("count", ascending=False, ignore_index=True)


def encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def decode_image(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError("Could not decode the image file.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- line crossing
@dataclass
class LineCounter:
    """Counts tracks whose centre crosses a horizontal line y = line_y.

    'down' = moved from above the line (smaller y) to below; 'up' the reverse.
    Each track id is counted at most once per direction change."""
    line_y: float
    last_side: dict = field(default_factory=dict)  # track id -> -1 above, +1 below
    counted: set = field(default_factory=set)
    down: dict = field(default_factory=dict)  # class -> count
    up: dict = field(default_factory=dict)

    def update(self, track_id: int, cls: str, cy: float) -> str | None:
        side = -1 if cy < self.line_y else 1
        prev = self.last_side.get(track_id)
        self.last_side[track_id] = side
        if prev is None or prev == side:
            return None
        key = (track_id, side)
        if key in self.counted:
            return None
        self.counted.add(key)
        d = self.down if side == 1 else self.up
        d[cls] = d.get(cls, 0) + 1
        return "down" if side == 1 else "up"

    @property
    def total_down(self) -> int:
        return sum(self.down.values())

    @property
    def total_up(self) -> int:
        return sum(self.up.values())


@dataclass
class VideoResult:
    timeline: pd.DataFrame  # time_s, frame, class, count
    crossings: pd.DataFrame  # class, down, up
    totals: dict
    fps: float
    frames_processed: int
    video_path: str | None
    events: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["time_s", "track_id", "class", "event"]))  # line crossings + zone enter/exit
    tracks: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["track_id", "class", "first_s", "last_s"]))
    visits: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["zone", "track_id", "class", "enter_s", "exit_s", "dwell_s"]))
    zone_summary: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["zone", "visits", "unique_tracks", "avg_dwell_s", "max_dwell_s"]))
    occupancy: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=["time_s", "zone", "occupancy"]))
    heatmap: np.ndarray | None = None  # RGB overlay of foot positions on the median background
    duration_s: float = 0.0


def first_frame(path: str) -> np.ndarray | None:
    """First frame of a video as RGB, or None if unreadable."""
    cap = cv2.VideoCapture(path)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def process_video(model, path: str, conf=0.3, iou=0.7, classes=None, line_frac=0.5,
                  count_classes=None, stride=3, max_frames=300, write_video=True,
                  progress=None, zones=None, blur_classes=None, heatmap=True) -> VideoResult:
    """Track objects through a clip: counts over time, line crossings, zone visits/dwell, heatmap.

    Every `stride`-th frame is processed (at most `max_frames` processed frames).
    Tracking uses ultralytics' built-in ByteTrack; a larger stride makes tracks
    jumpier, so keep it small for fast-moving scenes. `zones` is a list of footfall.Zone;
    `blur_classes` blurs those classes' boxes in the output video."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    names = class_names(model)
    count_set = set(count_classes) if count_classes is not None else None
    line_y = h * line_frac
    lc = LineCounter(line_y)
    zt = ff.ZoneTracker(zones or [])
    hm = ff.Heatmap(w, h) if heatmap else None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    rows, events, occ, track_info = [], [], [], {}
    bg_frames, last_t = [], 0.0
    writer, out_path = None, None
    if write_video:
        out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        for fourcc in ("avc1", "mp4v"):
            wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), max(fps / stride, 1.0), (w, h))
            if wr.isOpened():
                writer = wr
                break
        if writer is None:
            out_path = None
    idx = processed = 0
    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride:
                idx += 1
                continue
            if processed % 5 == 0:  # sparse, downscaled samples for the median background
                small = cv2.resize(frame, (min(w, 640), max(int(h * min(w, 640) / w), 1)))
                bg_frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                if len(bg_frames) > 15:
                    bg_frames = bg_frames[::2]
            res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, iou=iou,
                              classes=classes or None, verbose=False)[0]
            df = _to_df(res, names)
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes is not None and res.boxes.id is not None else None
            t = round(idx / fps, 2)
            last_t = t
            for cls, n in df["class"].value_counts().items():
                rows.append({"time_s": t, "frame": idx, "class": cls, "count": int(n)})
            if ids is not None and len(ids) == len(df):
                for tid, r in zip(ids, df.itertuples(), strict=True):
                    cls = r._2
                    if count_set is not None and cls not in count_set:
                        continue
                    tid = int(tid)
                    d = lc.update(tid, cls, (r.y1 + r.y2) / 2)
                    if d:
                        events.append({"time_s": t, "track_id": tid, "class": cls, "event": d})
                    foot = ((r.x1 + r.x2) / 2, r.y2)
                    info = track_info.setdefault(tid, [cls, t, t])
                    info[2] = t
                    zt.update(tid, cls, foot[0], foot[1], t)
                    if hm is not None:
                        hm.add(*foot)
            zt.sweep(t)
            for zname, n in zt.occupancy().items():
                occ.append({"time_s": t, "zone": zname, "occupancy": n})
            if writer is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if blur_classes:
                    rgb = ff.blur_boxes(rgb, df, blur_classes)
                img = annotate(rgb, df)
                if zones:
                    img = ff.draw_zones(img, zones)
                cv2.line(img, (0, int(line_y)), (w, int(line_y)), (255, 0, 0), 2)
                cv2.putText(img, f"down {lc.total_down}  up {lc.total_up}", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
                writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            processed += 1
            idx += 1
            if progress and total_frames:
                progress(min(idx / total_frames, 1.0))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        try:
            model.predictor.trackers[0].reset()
        except Exception:  # nosec B110
            pass
    zt.finish(last_t)
    events += zt.events
    ev = pd.DataFrame(events, columns=["time_s", "track_id", "class", "event"]).sort_values(
        "time_s", kind="stable", ignore_index=True)
    tracks = pd.DataFrame([{"track_id": k, "class": v[0], "first_s": v[1], "last_s": v[2]}
                           for k, v in track_info.items()],
                          columns=["track_id", "class", "first_s", "last_s"])
    timeline = pd.DataFrame(rows, columns=["time_s", "frame", "class", "count"])
    classes_seen = sorted(set(lc.down) | set(lc.up))
    crossings = pd.DataFrame({"class": classes_seen,
                              "down": [lc.down.get(c, 0) for c in classes_seen],
                              "up": [lc.up.get(c, 0) for c in classes_seen]})
    heat = None
    if hm is not None and bg_frames and hm.total:
        bg = np.median(np.stack(bg_frames), axis=0).astype(np.uint8)
        heat = hm.render(cv2.resize(bg, (w, h)))
    return VideoResult(timeline, crossings, {"down": lc.total_down, "up": lc.total_up},
                       fps, processed, out_path, ev, tracks, zt.visits_df(), zt.summary(),
                       pd.DataFrame(occ, columns=["time_s", "zone", "occupancy"]), heat, last_t)


def synthetic_scene(w=640, h=480) -> np.ndarray:
    """Plain RGB test image (no objects the model would reliably detect)."""
    img = np.full((h, w, 3), 200, np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), (30, 90, 160), -1)
    return img
