"""CPU speed/agreement benchmark of the selectable models on the ultralytics sample image.

Usage: python scripts/benchmark_models.py [repeats]. Measures latency only; accuracy is NOT measured
here (see the Ultralytics docs for COCO mAP)."""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scene_counter as sc  # noqa: E402
from demo_clip import bus_path  # noqa: E402


def main(repeats: int = 10) -> None:
    rgb = sc.decode_image(bus_path().read_bytes())
    print(f"{'model':42} {'ms/img median':>14} {'persons@0.3':>12} {'detections@0.3':>15}")
    for label, name in sc.MODELS.items():
        m = sc.load_model(name)
        sc.detect(m, rgb)  # warm-up
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            df = sc.detect(m, rgb, conf=0.3)
            ts.append((time.perf_counter() - t) * 1000)
        print(f"{label:42} {statistics.median(ts):14.0f} {(df['class'] == 'person').sum():12d} {len(df):15d}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
