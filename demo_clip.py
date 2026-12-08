"""Build a short moving-object demo clip from the ultralytics sample image (bus.jpg).

Real detected people are cut out of bus.jpg and slid across a plain background, so the
line-crossing and zone logic can be tried (and tested) on genuinely detected, moving objects
without any footage. Ground truth is returned alongside the file."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import scene_counter as sc

W, H, FPS, N_FRAMES = 640, 480, 10, 40


def bus_path() -> Path:
    import ultralytics
    return Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


def make_demo_clip(model, out_path: str) -> dict:
    """Write the clip; return ground truth {'down': n, 'up': n, 'people': n, 'fps': FPS}.

    Two cut-out people walk top to bottom (down) and one walks bottom to top (up), all crossing
    the frame's horizontal midline. People are detected on the source image with `model`."""
    img = cv2.imread(str(bus_path()))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    df = sc.detect(model, rgb, conf=0.5, classes=[0])
    df = df.assign(area=(df.x2 - df.x1) * (df.y2 - df.y1)).sort_values("area", ascending=False).head(3)
    if len(df) < 3:
        raise ValueError("Could not find 3 people in the sample image to build the demo clip.")
    patches = []
    for r in df.itertuples():
        p = img[int(r.y1):int(r.y2), int(r.x1):int(r.x2)]
        scale = 180 / p.shape[0]  # normalise to 180 px tall
        patches.append(cv2.resize(p, (max(int(p.shape[1] * scale), 8), 180)))
    bg = np.full((H, W, 3), 175, np.uint8)
    cv2.rectangle(bg, (0, 0), (W, H), (175, 175, 175), -1)
    # (patch index, x, direction): +1 walks down, -1 walks up
    plan = [(0, 120, +1), (1, 300, +1), (2, 480, -1)]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise ValueError("Could not open a video writer for the demo clip.")
    try:
        for f in range(N_FRAMES):
            frame = bg.copy()
            a = f / (N_FRAMES - 1)
            for k, x, d in plan:
                p = patches[k]
                top = int(-p.shape[0] + a * (H + p.shape[0])) if d > 0 else int(H - a * (H + p.shape[0]))
                y0, y1 = max(top, 0), min(top + p.shape[0], H)
                if y1 > y0:
                    x1 = min(x + p.shape[1], W)
                    frame[y0:y1, x:x1] = p[y0 - top:y1 - top, :x1 - x]
            writer.write(frame)
    finally:
        writer.release()
    return {"down": 2, "up": 1, "people": 3, "fps": FPS, "frames": N_FRAMES}
