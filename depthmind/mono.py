"""Depth from a single photo with a neural network (Depth Anything V2 Small, metric indoor version).

The network has learned what rooms look like; it does not measure. Its shapes are good, its scale is a guess
that even changes with the size of the input image. `Anchor` replaces that guess with the printed board.

The network cannot know the lens. It was trained on images of one virtual camera (Hypersim, 1024 pixels wide, focal
length 886.8 pixels), so its distances are too short for a longer lens by the ratio of the focal lengths. A calibrated
camera removes this error; it is applied here, so that the network is not made to look worse than it is.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .board import Board

URL = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits_indoor_dynamic.onnx"
SHA256 = "2e25a3f332b34d885a1b3059cab471f7916a36099325810821b2d6e0471f74ad"
TRAINED_FOCAL = 886.81 / 1024  # focal length of the training images as a share of their width
STILL_SIDE, LIVE_SIDE = 518, 280  # shorter side of the network input


def model_path() -> Path:
    if os.environ.get("DEPTHMIND_MODEL"):
        return Path(os.environ["DEPTHMIND_MODEL"])
    return Path(os.environ.get("DEPTHMIND_CACHE", Path.home() / ".cache" / "depthmind")) / URL.rsplit("/", 1)[1]


def download(progress=None) -> Path:
    """Fetch the weights once (95 MB) and check them. Nothing is sent."""
    path = model_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part, digest, done = path.with_suffix(".part"), hashlib.sha256(), 0
    with urllib.request.urlopen(URL, timeout=60) as r, part.open("wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        while block := r.read(1 << 18):
            f.write(block)
            digest.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    if digest.hexdigest() != SHA256:
        part.unlink()
        raise OSError("The downloaded model is damaged or was changed. Please try again.")
    part.replace(path)
    return path


class MonoDepth:
    def __init__(self, path: Path | None = None):
        import onnxruntime as ort

        have = ort.get_available_providers()
        wanted = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in have]
        options = ort.SessionOptions()
        if "DmlExecutionProvider" in wanted:  # DirectML asks for these two settings
            options.enable_mem_pattern, options.execution_mode = False, ort.ExecutionMode.ORT_SEQUENTIAL
        file = str(path or download())
        try:
            self.session = ort.InferenceSession(file, options, providers=wanted)
        except Exception:  # a graphics driver that cannot run the network must not stop the app
            self.session = ort.InferenceSession(file, providers=["CPUExecutionProvider"])
        self.device = self.session.get_providers()[0].replace("ExecutionProvider", "")

    def __call__(self, bgr: np.ndarray, side: int = STILL_SIDE, focal: float | None = None) -> np.ndarray:
        """Depth in metres as the network sees it, same size as the image. `focal` is the focal length in pixels."""
        h, w = bgr.shape[:2]
        k = side / min(h, w)
        size = tuple(round(v * k / 14) * 14 for v in (w, h))
        x = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:, :, ::-1].astype(np.float32) / 255
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        y = self.session.run(None, {self.session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
        lens = focal / w / TRAINED_FOCAL if focal else 1.0
        return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(lens)


@dataclass
class Anchor:
    """Factor between the network's metres and real metres."""

    scale: float
    spread: float  # relative disagreement between the corners of the board
    corners: int


def anchor(depth: np.ndarray, gray: np.ndarray, K: np.ndarray, board: Board) -> Anchor | None:
    """Compare the network with the known position of the board. Expects an image without lens distortion."""
    ids, points = board.detect(gray)
    if len(ids) < 8:
        return None
    ok, r, t = cv2.solvePnP(board.corners[ids], points, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok or not np.isfinite(t).all():
        return None
    true = (board.corners[ids] @ cv2.Rodrigues(r)[0].T + t.ravel())[:, 2]
    h, w = depth.shape
    x, y = np.clip(points.round().astype(int), 0, [w - 1, h - 1]).T
    ratio = true / np.maximum(depth[y, x], 1e-3)
    scale = float(np.median(ratio))
    return Anchor(scale, float(np.median(np.abs(ratio / scale - 1)) * 1.4826), len(ids))
