"""Writes the samples. The simulated one is rendered here; the real ones come from published sources."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from depthmind import synth
from depthmind.board import Board
from depthmind.camera import Camera, calibrate
from depthmind.images import Photo, save

ROOT = Path(__file__).parent.parent / "samples"
OPENCV = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"


def simulated_desk() -> None:
    out, board, rng = ROOT / "simulated_desk", Board(), np.random.default_rng(42)
    true, scene = synth.laptop_webcam(rng), synth.desk(11, board)
    views = [Photo(p) for p in synth.calibration_photos(true, board, rng, 14)]
    for i, v in enumerate(views, 1):
        save(out / f"calibration/{i:02d}.jpg", v.bgr, 92)
    calibrate(views, board, "simulated_laptop").save(out / "camera.json")
    poses = synth.handheld(rng, 4)
    for i, (R, t) in enumerate(poses, 1):
        save(out / f"photo{i}.jpg", scene.photograph(true, R, t, rng), 95)
    R, t = poses[0]
    points, names = [], []
    for k, q in enumerate(scene.quads[2:-2]):  # the front faces of the boxes: true positions of two corners
        if k % 5 == 0:
            a, b = q.corner + 0.12 * q.u + 0.12 * q.v, q.corner + 0.88 * q.u + 0.12 * q.v
            points.append([(R @ p + t).tolist() for p in (a, b)])
            names.append(f"box {k // 5 + 1}")
    (out / "truth.json").write_text(
        json.dumps({"note": "positions in metres in the frame of photo 1", "names": names, "points": points}, indent=1)
    )
    info = {"name": "simulated_desk", "title": "Desk with boxes (simulated)", "kind": "simulated", "square_m": board.square,
            "photos": [f"photo{i}.jpg" for i in range(1, 5)], "cameras": ["camera.json"]}  # fmt: skip
    (out / "sample.json").write_text(json.dumps(info, indent=2) + "\n")


def motorcycle(source: Path) -> None:
    """Middlebury 2014, as reduced and published by scikit-image. `source` is its folder skimage/data (release 0.16.2)."""
    out = ROOT / "motorcycle"
    out.mkdir(parents=True, exist_ok=True)
    f, cx, cy, shift, base = 994.978, 311.193, 254.877, 31.086, 0.193001
    disparity = np.load(source / "motorcycle_disp.npz")["arr_0"]
    h, w = disparity.shape
    for side, dx in (("left", 0.0), ("right", shift)):
        img = cv2.imread(str(source / f"motorcycle_{side}.png"))
        cv2.imwrite(str(out / f"{side}.png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        Camera((w, h), f, f, cx + dx, cy, name=f"middlebury_{side}").save(out / f"{side}.json")
    z = np.where(np.isfinite(disparity) & (disparity > 0), f * base / (np.nan_to_num(disparity) + shift), 0)
    cv2.imwrite(str(out / "truth_mm.png"), (1000 * z).round().astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    info = {"name": "motorcycle", "title": "Motorcycle (real photos, measured depth)", "kind": "photographed", "baseline_m": [base, 0.0002],
            "photos": ["left.png", "right.png"], "cameras": ["left.json", "right.json"]}  # fmt: skip
    (out / "sample.json").write_text(json.dumps(info, indent=2) + "\n")


def opencv_pairs() -> None:
    out = ROOT / "opencv_stereo"
    out.mkdir(parents=True, exist_ok=True)
    for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14):
        for side in ("left", "right"):
            urllib.request.urlretrieve(f"{OPENCV}{side}{i:02d}.jpg", out / f"{side}{i:02d}.jpg")


if __name__ == "__main__":
    simulated_desk()
    opencv_pairs()
    if len(sys.argv) > 1:
        motorcycle(Path(sys.argv[1]))
