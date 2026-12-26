"""Everything the app remembers: cameras, photos of the current scene and all measurements."""

from __future__ import annotations

import csv
import json
import re
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import measure
from .board import Board
from .camera import MIN_VIEWS, Camera, fit_views, tilt_and_place
from .depth import DepthMap, reconstruct, undistort
from .errors import CaptureError
from .images import Photo, load, save, sharpness

GOALS = ("front", "left", "right", "up", "down", "edge_left", "edge_right", "edge_top", "edge_bottom")
TARGET_VIEWS = 14
FOCAL_PRIOR = {"phone": 0.01}  # a phone may focus again between two photos
COLUMNS = (
    "time", "camera", "photos", "kind", "x1", "y1", "x2", "y2", "truth_m",
    "stereo_m", "stereo_sigma_m", "ai_board_m", "ai_raw_m", "note",
)  # fmt: skip


@dataclass
class Calibration:
    size: tuple[int, int] | None = None
    orientation: int = 1
    views: list = field(default_factory=list)
    goals: set = field(default_factory=set)
    last: tuple | None = None  # corners of the previous live frame, to see whether the board is held still

    def add(self, photo: Photo, board: Board, live: bool) -> dict:
        """Look at one photo or live frame and keep it if it teaches the calibration something new."""
        ids, points = board.detect(photo.gray)
        out = {"corners": points.round(1).tolist(), "size": photo.size, "accepted": False}
        if self.views and (photo.size != self.size or photo.orientation != self.orientation):
            return {**out, "hint": "size"}
        if len(ids) < 12:
            self.last = None
            return {**out, "hint": "board"}
        if live:
            before, self.last = self.last, (ids, points)
            if before is None:
                return {**out, "hint": "still"}
            common, a, b = np.intersect1d(before[0], ids, return_indices=True)
            if len(common) < 8 or np.median(np.linalg.norm(before[1][a] - points[b], axis=1)) > 0.002 * photo.size[0]:
                return {**out, "hint": "still"}
        w, h = photo.size
        x0, y0 = np.maximum(points.min(0).astype(int), 0)
        x1, y1 = points.max(0).astype(int) + 1
        if sharpness(photo.gray[y0:y1, x0:x1]) < 0.004:
            return {**out, "hint": "blur"}
        guess = np.array([[0.8 * w, 0, w / 2], [0, 0.8 * w, h / 2], [0, 0, 1.0]])
        pose = tilt_and_place(guess, board.corners[ids], points, photo.size)
        goals = set()
        if pose["tilt"] < 14:
            goals.add("front")
        if abs(pose["x"]) > 20:
            goals.add("left" if pose["x"] > 0 else "right")
        if abs(pose["y"]) > 20:
            goals.add("up" if pose["y"] > 0 else "down")
        bx = pose["box"]
        goals |= {g for g, ok in zip(GOALS[5:], (bx[0] < 0.12, bx[2] > 0.88, bx[1] < 0.15, bx[3] > 0.85), strict=True) if ok}
        new = all(self._differs(ids, points, v, w) for v in self.views)
        if not new:
            return {**out, "hint": "move"}
        self.size, self.orientation = photo.size, photo.orientation
        self.views.append((ids, points))
        self.goals |= goals
        return {**out, "accepted": True, "hint": "good"}

    @staticmethod
    def _differs(ids, points, view, width) -> bool:
        common, a, b = np.intersect1d(ids, view[0], return_indices=True)
        return len(common) < 6 or float(np.mean(np.linalg.norm(points[a] - view[1][b], axis=1))) > 0.045 * width

    @property
    def ready(self) -> bool:
        return len(self.views) >= MIN_VIEWS and len(self.goals) >= 6

    def status(self) -> dict:
        return {"count": len(self.views), "target": TARGET_VIEWS, "goals": sorted(self.goals), "all": GOALS, "ready": self.ready}


class Session:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.board = Board()
        self.line_mm = 100.0
        self.camera_name = "laptop"
        self.calibration = Calibration()
        self.photos: list[Photo] = []
        self.map: DepthMap | None = None
        self.mono = None
        self.ai: dict | None = None
        self.sample: str | None = None
        self._live = {"key": None, "scale": None, "at": 0.0}
        settings = self.folder / "settings.json"
        if settings.exists():
            stored = json.loads(settings.read_text(encoding="utf-8"))
            self.camera_name = stored.get("camera", self.camera_name)
            self.set_line(stored["line_mm"])

    def _remember(self) -> None:
        text = json.dumps({"line_mm": self.line_mm, "camera": self.camera_name})
        (self.folder / "settings.json").write_text(text, encoding="utf-8")

    # --- board and cameras -------------------------------------------------------------------------------------

    def set_line(self, mm: float) -> None:
        """Real length of the 100 mm line on the print; all sizes of the board follow from it."""
        if not 60 <= mm <= 140:
            raise CaptureError("The line should be close to 100 mm. Measure it again.")
        self.line_mm, self.board = float(mm), replace(Board(), square=Board().square * mm / 100)
        self._remember()
        self.calibration = Calibration()
        if not self.sample:
            self.map = self.ai = None  # calculated with the old size

    def camera_file(self, name: str | None = None) -> Path:
        name = self.camera_name if name is None else name
        if not re.fullmatch(r"[a-z0-9_-]{1,32}", name):
            raise CaptureError("Unknown camera name.")
        return self.folder / "cameras" / f"{name}.json"

    def camera(self) -> Camera | None:
        path = self.camera_file()
        return Camera.load(path) if path.exists() else None

    def choose(self, name: str) -> None:
        self.camera_file(name)
        if name != self.camera_name or self.sample:
            self.camera_name, self.calibration = name, Calibration()
            self.clear_scene()
            self._remember()

    def calibrate(self) -> Camera:
        c = self.calibration
        views = [(self.board.corners[i], p) for i, p in c.views]
        if c.size is None:
            raise CaptureError("There are no photos of the board yet.")
        cam = fit_views(views, c.size, self.camera_name, c.orientation)
        if cam.verdict()[0] != "bad":
            cam.save(self.camera_file())
        return cam

    # --- scene -------------------------------------------------------------------------------------------------

    def clear_scene(self) -> None:
        self.photos, self.map, self.ai, self.sample = [], None, None, None

    def add_photo(self, photo: Photo) -> dict:
        cam = self.camera()
        if cam is None:
            raise CaptureError("Calibrate this camera first.")
        cam.check(photo.size, photo.orientation)
        if self.sample:
            self.clear_scene()  # photos of a sample must never mix with the user's own
        if len(self.photos) >= 6:
            raise CaptureError("Six photos are enough. Calculate now, or start a new scene.")
        ids, points = self.board.detect(photo.gray)
        out = {"corners": len(ids), "step_cm": None, "distance_m": None}
        if len(ids) >= 8:
            pose = self._board_centre(cam, ids, points)
            out["distance_m"] = round(float(np.linalg.norm(pose[1])), 2)
            if self.photos:
                first = self.board.detect(self.photos[0].gray)
                if len(first[0]) >= 8:
                    a, b = self._board_centre(cam, *first)[0], pose[0]
                    out["step_cm"] = round(100 * float(np.linalg.norm(a - b)), 1)
        self.photos.append(photo)
        self.map = self.ai = None
        return out

    def _board_centre(self, cam: Camera, ids, points) -> tuple[np.ndarray, np.ndarray]:
        """Camera centre on the board and position of the board in front of the camera."""
        _, r, t = cv2.solvePnP(self.board.corners[ids], points, cam.K, np.array(cam.dist), flags=cv2.SOLVEPNP_IPPE)
        R = cv2.Rodrigues(r)[0]
        middle = np.array([*np.array(self.board.size) / 2, 0])
        return (-R.T @ t).ravel(), R @ middle + t.ravel()

    def solve(self, baseline_m: float | None = None) -> DepthMap:
        if self.sample:
            raise CaptureError("This sample is already calculated. Start a new scene to use your own photos.")
        cam = self.camera()
        if cam is None:
            raise CaptureError("Calibrate this camera first.")
        prior = FOCAL_PRIOR.get(self.camera_name, 0.0)
        ruler = (baseline_m, max(0.001, 0.01 * baseline_m)) if baseline_m else None
        self.map = reconstruct(self.photos, cam, None if ruler else self.board, ruler, prior)
        self.ai = None
        return self.map

    def load_mono(self):
        if self.mono is None:
            from .mono import MonoDepth

            self.mono = MonoDepth()
        return self.mono

    def run_ai(self) -> dict:
        """Network depth of the first photo, with its own scale and with the scale of the board."""
        from .mono import anchor

        if self.map is None:
            raise CaptureError("Calculate the depth first.")
        raw = self.load_mono()(self.map.image, focal=float(self.map.K[0, 0]))
        a = anchor(raw, cv2.cvtColor(self.map.image, cv2.COLOR_BGR2GRAY), self.map.K, self.board)
        self.ai = {"raw": raw, "scale": a.scale if a else None}
        return self.ai

    # --- measurements -----------------------------------------------------------------------------------------

    def measure(self, points: list) -> dict:
        if self.map is None:
            raise CaptureError("Calculate the depth first.")
        points = [(float(x), float(y)) for x, y in points]
        ai = {"ai_raw_m": None, "ai_board_m": None}
        if len(points) == 1:
            p = measure.point(self.map, *points[0])
            out = {"kind": "distance", "value": p.distance, "sigma": p.sigma * p.distance / p.depth}
        elif len(points) == 2:
            m = measure.length(self.map, *points)
            out = {"kind": "length", "value": m.metres, "sigma": m.sigma}
        else:
            raise CaptureError("One or two points are needed.")
        if self.ai:
            X = [self.map.ray(x, y) * float(np.median(_window(self.ai["raw"], x, y))) for x, y in points]
            value = float(np.linalg.norm(X[0] - X[1]) if len(X) == 2 else np.linalg.norm(X[0]))
            ai = {"ai_raw_m": value, "ai_board_m": value * self.ai["scale"] if self.ai["scale"] else None}
        return {**out, **ai}

    def record(self, points: list, truth_m: float, note: str = "") -> dict:
        """Store a measurement together with the value of the tape measure."""
        if not 0.005 <= truth_m <= 50:
            raise CaptureError("The value of the tape measure must be between 5 mm and 50 m.")
        m = self.measure(points)
        flat = [round(v, 1) for p in points for v in p] + [""] * (4 - 2 * len(points))
        row = dict(zip(COLUMNS, [
            time.strftime("%Y-%m-%d %H:%M"), self.sample or self.camera_name, len(self.photos), m["kind"], *flat, truth_m,
            m["value"], m["sigma"], m["ai_board_m"], m["ai_raw_m"], note[:80],
        ], strict=True))  # fmt: skip
        path = self.folder / "measurements.csv"
        fresh = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLUMNS)
            if fresh:
                w.writeheader()
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) and k.endswith("_m") else "" if v is None else v) for k, v in row.items()})
        return m

    def measurements(self) -> list[dict]:
        path = self.folder / "measurements.csv"
        return read_measurements(path) if path.exists() else []

    def forget(self, index: int) -> None:
        """Remove one stored value, for example after a typing mistake."""
        path = self.folder / "measurements.csv"
        rows = []
        if path.exists():
            with path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
        if not 0 <= index < len(rows) - 1:
            raise CaptureError("This value does not exist.")
        del rows[index + 1]
        with path.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)

    # --- live -------------------------------------------------------------------------------------------------

    def live(self, photo: Photo, side: int) -> dict:
        """One live frame: network depth, with metres as long as the board was seen recently."""
        from .mono import anchor

        start = time.perf_counter()
        model, cam = self.load_mono(), self.camera()
        image, K = photo.bgr, None
        if cam is not None and tuple(cam.size) == photo.size:
            image, K = undistort(photo.bgr, cam), cam.K
        small = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) if max(photo.size) > 900 else image
        depth = model(small, side, focal=K[0, 0] * small.shape[1] / image.shape[1] if K is not None else None)
        if small is not image:
            depth = cv2.resize(depth, photo.size, interpolation=cv2.INTER_LINEAR)
        now = time.time()
        key = (self.camera_name, side)  # the scale of the network depends on the size of its input
        if self._live["key"] != key:
            self._live = {"key": key, "scale": None, "at": 0.0}
        found = anchor(depth, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), K, self.board) if K is not None else None
        if found:
            old = self._live["scale"]
            fresh = old is None or now - self._live["at"] > 3
            self._live |= {"scale": found.scale if fresh else 0.7 * old + 0.3 * found.scale, "at": now}
        scale = self._live["scale"] if K is not None else None
        return {
            "depth": depth * (scale or 1.0), "metric": scale is not None, "board": found is not None,
            "scale_age_s": round(now - self._live["at"], 1) if scale else None,
            "ms": round(1000 * (time.perf_counter() - start)), "device": model.device,
        }  # fmt: skip

    # --- samples -----------------------------------------------------------------------------------------------

    def open_sample(self, folder: str | Path) -> dict:
        """Load a recorded capture instead of a live camera."""
        folder = Path(folder)
        info = json.loads((folder / "sample.json").read_text(encoding="utf-8"))
        cameras = [Camera.load(folder / c) for c in info["cameras"]]
        photos = [load(folder / p) for p in info["photos"]]
        self.clear_scene()
        self.photos, self.sample = photos, info["name"]
        board = replace(Board(), square=info["square_m"]) if info.get("square_m") else None
        ruler = tuple(info["baseline_m"]) if info.get("baseline_m") else None
        self.map = reconstruct(photos, cameras if len(cameras) > 1 else cameras[0], board, ruler)
        return info

    def export_sample(self, target: str | Path, title: str) -> Path:
        """Save the current scene so that others can repeat it. Photos are written without any metadata."""
        cam = self.camera()
        if self.map is None or cam is None or self.sample:
            raise CaptureError("Take and calculate your own scene first.")
        target = Path(target)
        if target.exists():
            raise CaptureError(f"A sample with the name '{target.name}' exists already. Choose another name.")
        names = []
        for i, p in enumerate(self.photos, 1):
            names.append(f"photo{i}.jpg")
            save(target / names[-1], p.bgr, 93)
        replace(cam, orientation=1).save(target / "camera.json")  # the saved pixels are upright and carry no tag
        info = {
            "name": target.name, "title": title[:120], "kind": "photographed", "photos": names, "cameras": ["camera.json"],
            "square_m": self.board.square,
        }  # fmt: skip
        (target / "sample.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target


def _window(a: np.ndarray, x: float, y: float, r: int = 3) -> np.ndarray:
    return a[max(0, round(y) - r) : round(y) + r + 1, max(0, round(x) - r) : round(x) + r + 1]


def read_measurements(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in COLUMNS:
            if k.endswith("_m"):
                r[k] = float(r[k]) if r.get(k) else None
    return rows
