"""Camera model and calibration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .board import Board
from .errors import CaptureError

MIN_VIEWS, MIN_CORNERS = 8, 8
FLAGS = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_K3
TERM = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-10)


@dataclass
class Camera:
    size: tuple[int, int]
    fx: float
    fy: float
    cx: float
    cy: float
    dist: list[float] = field(default_factory=lambda: [0.0] * 5)
    sigma_f: float = 0.0  # relative standard deviation of the focal length
    rms: float = 0.0  # reprojection error of the calibration, pixels
    held_out: float | None = None  # the same for photos that were not used
    views: int = 0
    tilted: int | None = None  # photos in which the board leans by more than 15 degrees
    orientation: int = 1
    name: str = "camera"

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def fov(self) -> float:
        """Horizontal field of view in degrees, lens distortion ignored."""
        return float(np.degrees(2 * np.arctan(self.size[0] / 2 / self.fx)))

    def normalise(self, points: np.ndarray) -> np.ndarray:
        """Pixels of the photo -> ideal coordinates x/z, y/z."""
        points = np.asarray(points, np.float64).reshape(-1, 2)
        k1, k2, p1, p2, k3 = self.dist
        seen = (points - [self.cx, self.cy]) / [self.fx, self.fy]
        x = seen.copy()
        for _ in range(30):  # OpenCV renamed its own version of this between releases 4 and 5
            r2 = (x**2).sum(1, keepdims=True)
            radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            xy = x[:, :1] * x[:, 1:]
            tangential = 2 * xy * [p1, p2] + (r2 + 2 * x**2) * [p2, p1]
            x = (seen - tangential) / radial
        return x

    def verdict(self) -> tuple[str, str]:
        """How far this calibration can be trusted, in plain words."""
        error = max(self.rms, self.held_out or 0.0)
        if error > 1.0:
            return "bad", "The corners do not fit one camera. Was the focus locked and the board flat? Start again."
        if self.sigma_f > 0.015 or (self.tilted is not None and self.tilted < 4):
            return "bad", "The focal length is uncertain. Add photos in which the board is tilted by 30 to 45 degrees."
        if error > 0.5 or self.sigma_f > 0.005:
            return "usable", "Good enough to try. More tilted photos, and the board near the image corners, will help."
        return "good", "Good calibration."

    def check(self, size: tuple[int, int], orientation: int | None = None) -> None:
        if tuple(size) != tuple(self.size):
            raise CaptureError(
                f"This photo is {size[0]}x{size[1]}, but the camera was calibrated at {self.size[0]}x{self.size[1]}. "
                "Use the same camera, resolution and way of holding it as in the calibration."
            )
        if orientation is not None and orientation != self.orientation:
            raise CaptureError("The camera was held in another direction than in the calibration. Turn it round.")

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Camera:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["size"] = tuple(data["size"])
        return cls(**data)


View = tuple[np.ndarray, np.ndarray]  # board points (N, 3) and image points (N, 2)


def _fit(views: list[View], size: tuple[int, int]) -> tuple:
    """Error, camera matrix, distortion, relative focal uncertainty, error and tilt (degrees) of every photo."""
    obj = [v[0].astype(np.float32) for v in views]
    img = [v[1].astype(np.float32)[:, None] for v in views]
    guess = np.array([[size[0], 0, size[0] / 2], [0, size[0], size[1] / 2], [0, 0, 1.0]])
    flags = FLAGS | cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, dist, turns, _, std, _, per_view = cv2.calibrateCameraExtended(obj, img, size, guess, np.zeros(5), flags=flags, criteria=TERM)
    tilt = np.array([np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2])))) for r in turns])
    return rms, K, dist.ravel(), float(max(std[0, 0], std[1, 0]) / K[0, 0]), per_view.ravel(), tilt


def _held_out(views: list[View], size: tuple[int, int], folds: int = 4) -> tuple[float, float]:
    """Reprojection error on photos the calibration has not seen, and the jackknife error of the focal length.

    The formal uncertainty of the fit is blind to a wrong solution: from ten photos of an upright board the focal
    length came out 60 % wrong, with a formal uncertainty of 0.01 %. Leaving photos out reveals that.
    """
    total, count, focal = 0.0, 0, []
    for k in range(folds):
        train = [v for i, v in enumerate(views) if i % folds != k]
        _, K, dist, _, _, _ = _fit(train, size)
        focal.append(K[0, 0])
        for obj, img in views[k::folds]:
            ok, r, t = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                e = cv2.projectPoints(obj, r, t, K, dist)[0][:, 0] - img
                total, count = total + float((e**2).sum()), count + len(e)
    f = np.array(focal)
    return float(np.sqrt(total / max(count, 1))), float(np.sqrt((folds - 1) / folds * ((f - f.mean()) ** 2).sum()) / f.mean())


def fit_views(views: list[View], size: tuple[int, int], name: str = "camera", orientation: int = 1) -> Camera:
    """Calibrate from point pairs. Photos that do not fit the others are left out."""
    if len(views) < MIN_VIEWS:
        raise CaptureError(f"{len(views)} usable photos of the board; at least {MIN_VIEWS} are needed.")
    views = list(views)
    while True:
        rms, K, dist, sigma, per_view, tilt = _fit(views, size)
        worst = int(np.argmax(per_view))
        if len(views) <= MIN_VIEWS or per_view[worst] < max(3 * float(np.median(per_view)), 0.3):
            break
        views.pop(worst)
    held_out, jackknife = _held_out(views, size)
    return Camera(
        size=tuple(size), fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
        dist=[float(d) for d in dist], sigma_f=max(sigma, jackknife), rms=float(rms), held_out=held_out,
        views=len(views), tilted=int((tilt > 15).sum()), orientation=orientation, name=name,
    )  # fmt: skip


def calibrate(photos: list, board: Board, name: str = "camera") -> Camera:
    """Calibrate from photos of the board. All must have the same size and orientation."""
    if not photos:
        raise CaptureError("No photos.")
    size, orientation, views = photos[0].size, photos[0].orientation, []
    for p in photos:
        if p.size != size or p.orientation != orientation:
            raise CaptureError("All calibration photos must have the same size, with the camera held the same way.")
        ids, points = board.detect(p.gray)
        if len(ids) >= MIN_CORNERS:
            views.append((board.corners[ids], points))
    return fit_views(views, size, name, orientation)


def tilt_and_place(camera_guess: np.ndarray, obj: np.ndarray, img: np.ndarray, size: tuple[int, int]) -> dict:
    """Tilt and position of the board in one photo, used to guide the user during calibration."""
    ok, r, _ = cv2.solvePnP(obj, img, camera_guess, None, flags=cv2.SOLVEPNP_IPPE)
    normal = cv2.Rodrigues(r)[0][:, 2] if ok else np.array([0, 0, 1.0])
    lo, hi = img.min(0) / size, img.max(0) / size
    return {
        "tilt": float(np.degrees(np.arccos(min(1.0, abs(normal[2]))))),
        "x": float(np.degrees(np.arctan2(normal[0], abs(normal[2])))),
        "y": float(np.degrees(np.arctan2(normal[1], abs(normal[2])))),
        "box": [*map(float, lo), *map(float, hi)],
    }
