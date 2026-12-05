"""Footfall analytics: polygon zones with dwell time, occupancy heatmap, bucketed (hourly) report, blur."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

BUCKETS = {"1 minute": 60, "5 minutes": 300, "15 minutes": 900, "1 hour": 3600}
ZONE_COLORS = [(255, 165, 0), (0, 200, 120), (200, 80, 220)]
MAX_ZONES = 3


@dataclass
class Zone:
    name: str
    points: np.ndarray  # (n, 2) float pixel coordinates

    def contains(self, x: float, y: float) -> bool:
        poly = self.points.astype(np.float32).reshape(-1, 1, 2)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def parse_zones(text: str, w: int, h: int) -> list[Zone]:
    """Parse lines like `Entrance: 0,50 100,50 100,100 0,100` (x,y in percent of the frame).

    Raises ValueError with a readable message on bad input."""
    zones: list[Zone] = []
    for n, line in enumerate((ln.strip() for ln in text.splitlines()), 1):
        if not line:
            continue
        name, sep, coords = line.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"Line {n}: expected 'Name: x,y x,y x,y' (percent of frame).")
        pts = []
        for tok in coords.split():
            try:
                xs, ys = tok.split(",")
                x, y = float(xs), float(ys)
            except ValueError:
                raise ValueError(f"Line {n}: bad point '{tok}', use x,y.") from None
            if not (0 <= x <= 100 and 0 <= y <= 100):
                raise ValueError(f"Line {n}: point '{tok}' must be within 0..100 percent.")
            pts.append((x / 100 * w, y / 100 * h))
        if len(pts) < 3:
            raise ValueError(f"Line {n}: a zone needs at least 3 points.")
        zones.append(Zone(name.strip(), np.array(pts, dtype=np.float32)))
    if len(zones) > MAX_ZONES:
        raise ValueError(f"At most {MAX_ZONES} zones.")
    if len({z.name for z in zones}) != len(zones):
        raise ValueError("Zone names must be unique.")
    return zones


def draw_zones(rgb: np.ndarray, zones: list[Zone]) -> np.ndarray:
    out = np.ascontiguousarray(rgb.copy())
    for i, z in enumerate(zones):
        c = ZONE_COLORS[i % len(ZONE_COLORS)]
        pts = z.points.astype(np.int32).reshape(-1, 1, 2)
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], c)
        out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
        cv2.polylines(out, [pts], True, c, 2)
        cv2.putText(out, z.name, (int(pts[0, 0, 0]) + 4, int(pts[0, 0, 1]) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


@dataclass
class ZoneTracker:
    """Tracks per-zone visits (enter/exit) and dwell time from sampled frames.

    A track's visit ends when it leaves the polygon, or when it has not been seen for `max_gap_s`
    (then the exit time is its last-seen time). `finish` closes visits still open at the end."""
    zones: list[Zone]
    max_gap_s: float = 2.0
    active: dict = field(default_factory=dict)  # (zone, tid) -> (enter_t, cls)
    last_seen: dict = field(default_factory=dict)  # tid -> t
    visits: list = field(default_factory=list)  # dict rows
    events: list = field(default_factory=list)

    def update(self, tid: int, cls: str, x: float, y: float, t: float) -> None:
        self.last_seen[tid] = t
        for z in self.zones:
            key = (z.name, tid)
            inside = z.contains(x, y)
            if inside and key not in self.active:
                self.active[key] = (t, cls)
                self.events.append({"time_s": t, "track_id": tid, "class": cls, "event": f"enter:{z.name}"})
            elif not inside and key in self.active:
                self._close(key, t)

    def _close(self, key, t_exit: float) -> None:
        t_in, cls = self.active.pop(key)
        zone, tid = key
        self.visits.append({"zone": zone, "track_id": tid, "class": cls, "enter_s": t_in,
                            "exit_s": t_exit, "dwell_s": round(max(t_exit - t_in, 0.0), 2)})
        self.events.append({"time_s": t_exit, "track_id": tid, "class": cls, "event": f"exit:{zone}"})

    def sweep(self, t: float) -> None:
        for key in list(self.active):
            seen = self.last_seen.get(key[1], t)
            if t - seen > self.max_gap_s:
                self._close(key, seen)

    def occupancy(self) -> dict:
        out = {z.name: 0 for z in self.zones}
        for zone, _ in self.active:
            out[zone] += 1
        return out

    def finish(self, t_end: float) -> None:
        for key in list(self.active):
            self._close(key, min(t_end, self.last_seen.get(key[1], t_end)))

    def visits_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.visits, columns=["zone", "track_id", "class", "enter_s", "exit_s", "dwell_s"])

    def summary(self) -> pd.DataFrame:
        v = self.visits_df()
        rows = []
        for z in self.zones:
            zv = v[v["zone"] == z.name]
            rows.append({"zone": z.name, "visits": len(zv), "unique_tracks": zv["track_id"].nunique(),
                         "avg_dwell_s": round(float(zv["dwell_s"].mean()), 1) if len(zv) else 0.0,
                         "max_dwell_s": round(float(zv["dwell_s"].max()), 1) if len(zv) else 0.0})
        return pd.DataFrame(rows, columns=["zone", "visits", "unique_tracks", "avg_dwell_s", "max_dwell_s"])


class Heatmap:
    """Accumulates foot points (box bottom-centre) at 1/4 resolution and renders an overlay."""

    SCALE = 4

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.acc = np.zeros((max(h // self.SCALE, 1), max(w // self.SCALE, 1)), np.float32)

    def add(self, x: float, y: float) -> None:
        gx = int(min(max(x / self.SCALE, 0), self.acc.shape[1] - 1))
        gy = int(min(max(y / self.SCALE, 0), self.acc.shape[0] - 1))
        self.acc[gy, gx] += 1.0

    @property
    def total(self) -> int:
        return int(self.acc.sum())

    def render(self, rgb: np.ndarray, strength: float = 0.65) -> np.ndarray:
        if self.acc.max() <= 0:
            return np.ascontiguousarray(rgb.copy())
        sigma = max(min(self.acc.shape) / 25, 2.0)
        blur = cv2.GaussianBlur(self.acc, (0, 0), sigma)
        norm = blur / blur.max()
        norm = cv2.resize(norm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        color = cv2.cvtColor(cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        alpha = (norm * strength)[..., None]
        return (rgb * (1 - alpha) + color * alpha).astype(np.uint8)


def blur_boxes(rgb: np.ndarray, df: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Heavily blur the whole box of every detection whose class is in `classes`.

    This hides people/vehicles wholesale; it is not a face or plate detector."""
    out = np.ascontiguousarray(rgb.copy())
    H, W = out.shape[:2]
    for r in df[df["class"].isin(classes)].itertuples():
        x1, y1 = max(int(r.x1), 0), max(int(r.y1), 0)
        x2, y2 = min(int(r.x2), W), min(int(r.y2), H)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        k = max(((x2 - x1) // 3) | 1, 3)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def bucket_report(events: pd.DataFrame, tracks: pd.DataFrame, visits: pd.DataFrame, occupancy: pd.DataFrame,
                  bucket_s: int, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per-time-bucket report: unique tracks first seen, line crossings, zone entries, dwell, occupancy.

    `start` is the wall-clock time of video second 0 (labels become timestamps; else 'mm:ss' offsets)."""
    def b(s):
        return (np.floor(np.asarray(s, dtype=float) / bucket_s) * bucket_s).astype(int)

    parts: dict[str, pd.Series] = {}
    if not tracks.empty:
        t = tracks.assign(bucket=b(tracks["first_s"]))
        parts["unique_tracks"] = t.groupby("bucket").size()
    if not events.empty:
        e = events.assign(bucket=b(events["time_s"]))
        parts["crossed_down"] = e[e["event"] == "down"].groupby("bucket").size()
        parts["crossed_up"] = e[e["event"] == "up"].groupby("bucket").size()
        ent = e[e["event"].str.startswith("enter:")]
        parts["zone_entries"] = ent.groupby("bucket").size()
    if not visits.empty:
        v = visits.assign(bucket=b(visits["exit_s"]))
        parts["avg_dwell_s"] = v.groupby("bucket")["dwell_s"].mean().round(1)
    if not occupancy.empty:
        o = occupancy.assign(bucket=b(occupancy["time_s"]))
        parts["avg_occupancy"] = o.groupby(["bucket", "time_s"])["occupancy"].sum().groupby("bucket").mean().round(2)
        parts["peak_occupancy"] = o.groupby(["bucket", "time_s"])["occupancy"].sum().groupby("bucket").max()
    cols = ["unique_tracks", "crossed_down", "crossed_up", "zone_entries", "avg_dwell_s",
            "avg_occupancy", "peak_occupancy"]
    if not parts:
        return pd.DataFrame(columns=["bucket_start", *cols])
    df = pd.DataFrame(parts).sort_index()
    df = df.reindex(columns=cols).fillna(0)
    for c in ("unique_tracks", "crossed_down", "crossed_up", "zone_entries", "peak_occupancy"):
        df[c] = df[c].astype(int)
    df.insert(0, "bucket_start", [
        (start + pd.Timedelta(seconds=int(i))).strftime("%Y-%m-%d %H:%M") if start is not None
        else f"{int(i) // 60:02d}:{int(i) % 60:02d}" for i in df.index])
    return df.reset_index(drop=True)
