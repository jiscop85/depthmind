"""Reading photos without surprises: orientation, size, sharpness, and no private metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import CaptureError

WORK_SIDE = 1600  # longest side used for all geometry; larger photos are reduced once


def exif_orientation(data: bytes) -> int:
    """EXIF orientation tag (1 to 8) of a JPEG, 1 if there is none."""
    if data[:2] != b"\xff\xd8":
        return 1
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker, length = data[i + 1], int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xDA:
            break
        body = data[i + 4 : i + 2 + length]
        if marker == 0xE1 and body[:6] == b"Exif\0\0":
            tiff = body[6:]
            order = "little" if tiff[:2] == b"II" else "big"
            at = int.from_bytes(tiff[4:8], order)
            for k in range(int.from_bytes(tiff[at : at + 2], order)):
                entry = tiff[at + 2 + 12 * k : at + 14 + 12 * k]
                if int.from_bytes(entry[:2], order) == 0x0112:
                    value = int.from_bytes(entry[8:10], order)
                    return value if 1 <= value <= 8 else 1
            return 1
        i += 2 + length
    return 1


@dataclass
class Photo:
    bgr: np.ndarray
    orientation: int = 1  # EXIF tag of the original file; the pixels are already upright

    @property
    def size(self) -> tuple[int, int]:
        return self.bgr.shape[1], self.bgr.shape[0]

    @property
    def gray(self) -> np.ndarray:
        return cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY)


def decode(data: bytes, max_side: int = WORK_SIDE) -> Photo:
    """Decode a photo, turn it upright and reduce it to the working size."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)  # applies EXIF rotation
    if bgr is None:
        raise CaptureError("This file is not a readable photo. Use JPEG or PNG (on an iPhone: 'Most Compatible').")
    side = max(bgr.shape[:2])
    if side > max_side:
        s = max_side / side
        size = (round(bgr.shape[1] * s), round(bgr.shape[0] * s))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return Photo(bgr, exif_orientation(data))


def load(path: str | Path, max_side: int = WORK_SIDE) -> Photo:
    return decode(Path(path).read_bytes(), max_side)


def save(path: str | Path, bgr: np.ndarray, quality: int = 95) -> None:
    """Write pixels only. Location, time and device name of the original file are not copied."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"cannot encode {path}")
    path.write_bytes(buf.tobytes())  # not cv2.imwrite, which fails on non-ASCII paths on Windows


def sharpness(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Variance of the Laplacian, divided by the image variance, so that light does not matter."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    if mask is not None:
        lap, gray = lap[mask], gray[mask]
    return float(lap.var() / max(float(gray.astype(np.float32).var()), 1.0))
