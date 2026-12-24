"""All numbers of the README. `python -m depthmind.experiments run` writes them to results/.

Development used the seeds below 1000. The test scenes start at 1000 and were not looked at while the method was
being built; the simulated camera, its calibration photos and the scene are new for every seed.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import measure, synth
from .board import Board
from .camera import Camera, calibrate, fit_views
from .depth import DepthMap, depth_from_match, match_pair, reconstruct, undistort
from .errors import CaptureError
from .images import Photo, load
from .poses import _planar_poses

ROOT = Path(__file__).resolve().parent.parent
TEST_SEED = 1000
NAMES = {
    "tutorial": "Two photos, assumed parallel, 10 cm by ruler",
    "board": "Two photos, position from the board only",
    "two": "Two photos",
    "three": "Three photos",
    "five": "Five photos",
}


# ------------------------------------------------------------------------------------------- simulated scenes


def _assume_parallel(photos: list[Photo], cam: Camera, step: float = 0.10) -> DepthMap:
    """What most tutorials do: move the camera along a ruler and believe that it did not turn."""
    a, b = (undistort(p.gray, cam) for p in photos[:2])
    f = cam.fx
    d, sigma = match_pair(a, b, int(f * step / 6) - 16, 16 * int(np.ceil((f * step / 0.35 - f * step / 6 + 32) / 16)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(d > 0, f * step / d, np.nan)
    return DepthMap(
        undistort(photos[0].bgr, cam), cam.K, z.astype(np.float32), z**2 / (f * step) * sigma, np.isfinite(z).astype(np.uint8), None, [cam]
    )


def _board_only(photos: list[Photo], cam: Camera, board: Board) -> DepthMap:
    """The position of each photo from the corners of the board alone, without the features of the scene."""
    from .depth import _pair_depth

    poses = []
    for p in photos[:2]:
        ids, points = board.detect(p.gray)
        poses.append(_planar_poses(board.corners[ids], cam.normalise(points))[0])
    (Ra, ta), (Rb, tb) = poses
    R = Rb @ Ra.T
    inv, s = _pair_depth(photos[0].gray, photos[1].gray, cam, cam, R, tb - R @ ta, 1.0, 0.35, 8.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(inv > 0, 1 / inv, np.nan)
    return DepthMap(undistort(photos[0].bgr, cam), cam.K, z, z**2 * s, np.isfinite(z).astype(np.uint8), None, [cam])


def _probe_points(depth: np.ndarray, rng: np.random.Generator, count: int) -> list[tuple[int, int, float]]:
    """Random points on surfaces; places within 9 pixels of an edge are skipped, as a person would do."""
    out, (h, w) = [], depth.shape
    yy, xx = np.mgrid[-9:10, -9:10]
    A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    solve = np.linalg.pinv(A)
    for _ in range(count * 4):
        x, y = int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40))
        v = (1 / depth[y - 9 : y + 10, x - 9 : x + 10]).ravel()
        if np.isfinite(v).all() and np.abs(v - A @ (solve @ v)).max() < 1e-3:
            out.append((x, y, float(depth[y, x])))
        if len(out) == count:
            break
    return out


def scene_trial(seed: int, points: int = 120) -> dict:
    """One simulated person: a new camera, 14 calibration photos, one scene, every method on the same points."""
    cv2.setNumThreads(1)
    rng, board = np.random.default_rng(seed), Board()
    true = synth.laptop_webcam(rng)
    cam = calibrate([Photo(p) for p in synth.calibration_photos(true, board, rng)], board)
    scene, poses = synth.desk(seed, board), synth.handheld(rng, 5)
    photos = [Photo(scene.photograph(true, R, t, rng)) for R, t in poses]
    out = {"seed": seed, "focal_error": cam.fx / true.fx - 1, "sigma_f": cam.sigma_f, "methods": {}, "failed": {}}
    runs = {
        "tutorial": lambda: _assume_parallel(photos, cam),
        "board": lambda: _board_only(photos, cam, board),
        "two": lambda: reconstruct(photos[:2], cam, board),
        "three": lambda: reconstruct(photos[:3], cam, board),
        "five": lambda: reconstruct(photos, cam, board),
    }
    # The true depth is rendered for the estimated camera of the depth map, whose focal length differs slightly.
    _, truth = scene.render(cam.K, true.size, *poses[0])
    probes = _probe_points(truth, rng, points)
    for name, run in runs.items():
        start = time.perf_counter()
        try:
            dm = run()
        except CaptureError as e:
            out["failed"][name] = str(e)
            continue
        seconds, rows = time.perf_counter() - start, []
        for x, y, z in probes:
            try:
                p = measure.point(dm, x, y)
                rows.append([z, p.depth, p.sigma])
            except CaptureError:
                rows.append([z, None, None])
        lengths = []
        for (x1, y1, z1), (x2, y2, z2) in zip(probes[::2], probes[1::2], strict=False):
            try:
                m = measure.length(dm, (x1, y1), (x2, y2))
            except CaptureError:
                continue
            lengths.append([float(np.linalg.norm(dm.ray(x1, y1) * z1 - dm.ray(x2, y2) * z2)), m.metres, m.sigma])
        out["methods"][name] = {"points": rows, "lengths": lengths, "seconds": seconds}
    return out


def focus_trial(seed: int) -> dict:
    """A phone that focuses again for every photo, so that its focal length moves by up to 1.5 %."""
    cv2.setNumThreads(1)
    rng, board = np.random.default_rng(seed), Board()
    true = synth.phone(rng)
    cam = calibrate([Photo(p) for p in synth.calibration_photos(true, board, rng)], board)
    scene, poses = synth.desk(seed, board), synth.handheld(rng, 3)
    change = float(rng.uniform(-0.015, 0.015))
    moved = Camera(true.size, true.fx * (1 + change), true.fy * (1 + change), true.cx, true.cy, true.dist)
    photos = [Photo(scene.photograph(moved, R, t, rng)) for R, t in poses]
    out = {"seed": seed, "change": change, "methods": {}}
    _, truth = scene.render(moved.K, true.size, *poses[0])
    probes = _probe_points(truth, rng, 80)
    for name, prior in (("fixed", 0.0), ("adjusted", 0.01)):
        dm = reconstruct(photos, cam, board, focal_prior=prior)
        rows = []
        for x, y, z in probes:
            try:
                p = measure.point(dm, x, y)
                rows.append([z, p.depth, p.sigma])
            except CaptureError:
                pass
        out["methods"][name] = {"points": rows, "scale": dm.poses.focal_scale}
    return out


# ------------------------------------------------------------------------------------------------ real photos


def motorcycle_truth() -> np.ndarray:
    z = cv2.imread(str(ROOT / "samples/motorcycle/truth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000
    z[z == 0] = np.nan
    return z


def _real_points(dm: DepthMap, truth: np.ndarray) -> dict:
    """Measurements as in the app, at random places on smooth surfaces."""
    rng, rel, inside = np.random.default_rng(0), [], []
    yy, xx = np.mgrid[-6:7, -6:7]
    A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    solve, tried = np.linalg.pinv(A), 0
    while tried < 400:
        x, y = int(rng.integers(20, truth.shape[1] - 20)), int(rng.integers(20, truth.shape[0] - 20))
        v = (1 / truth[y - 6 : y + 7, x - 6 : x + 7]).ravel()
        if not np.isfinite(v).all() or np.abs(v - A @ (solve @ v)).max() > 4e-3:
            continue
        tried += 1
        try:
            p = measure.point(dm, x, y)
        except CaptureError:
            continue
        z = 1 / float((solve @ v)[2])
        rel.append(100 * abs(p.depth / z - 1))
        inside.append(abs(p.depth - z) < 2 * p.sigma)
    return {"tried": tried, "measured": len(rel), "mean_abs_pct": float(np.mean(rel)), "median_abs_pct": float(np.median(rel)),
            "p95_pct": float(np.percentile(rel, 95)), "inside_2_sigma_pct": 100 * float(np.mean(inside))}  # fmt: skip


def _curve(ratio: np.ndarray) -> np.ndarray:
    """Share of pixels (%) whose error is at most 0, 0.25, 0.5 ... 10 %."""
    e = np.sort(np.abs(ratio - 1) * 100)
    return 100 * np.searchsorted(e, np.arange(0, 10.01, 0.25), side="right") / len(e)


def real_motorcycle(with_ai: bool = True) -> dict:
    """Two real photos with depth measured by structured light. Only the distance of the cameras is given."""
    folder = ROOT / "samples/motorcycle"
    cams = [Camera.load(folder / f"{s}.json") for s in ("left", "right")]
    photos, truth = [load(folder / f"{s}.png") for s in ("left", "right")], motorcycle_truth()
    dm = reconstruct(photos, cams, None, (0.193001, 0.0002))
    known = np.isfinite(truth)
    both = known & np.isfinite(dm.depth)
    R, _ = dm.poses.relative(0, 1)

    def errors(z, where):
        e = z[where] / truth[where] - 1
        return {"median_abs_pct": 100 * float(np.median(np.abs(e))), "mean_abs_pct": 100 * float(np.mean(np.abs(e))),
                "bias_pct": 100 * float(np.median(e)), "over_5_pct": 100 * float(np.mean(np.abs(e) > 0.05))}  # fmt: skip

    out = {
        "stereo": errors(dm.depth, both) | {"curve": _curve(dm.depth[both] / truth[both]).round(2).tolist()}, "points": _real_points(dm, truth), "coverage_pct": 100 * float(both.sum() / known.sum()),
        "rotation_error_deg": float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))),
    }  # fmt: skip
    if with_ai:
        from .mono import MonoDepth

        model, focal = MonoDepth(), cams[0].fx
        raw = model(photos[0].bgr, 518, focal)
        # The absolute scale of the network is not judged here, see samples/README.md. How much it depends on
        # things that do not change the scene can be judged: the size of the input image.
        out["ai_scale_by_input"] = {side: float(np.median(model(photos[0].bgr, side, focal)[both] / raw[both])) for side in (280, 392, 518)}
        # A known object that covers 6 % of the image width gives the scale; the result over many places.
        rng, medians, curves = np.random.default_rng(0), [], []
        for _ in range(300):
            x, y = int(rng.integers(30, 711)), int(rng.integers(30, 470))
            t, r = truth[y - 22 : y + 23, x - 22 : x + 23], raw[y - 22 : y + 23, x - 22 : x + 23]
            if np.isfinite(t).mean() > 0.9:
                z = raw * np.nanmedian(t / r)
                medians.append(errors(z, both)["median_abs_pct"])
                curves.append(_curve(z[both] / truth[both]))
        out["ai_anchored"] = {
            "median_abs_pct": float(np.median(medians)),
            "p90_of_places_pct": float(np.percentile(medians, 90)),
            "places": len(medians),
            "curve": np.median(curves, 0).round(2).tolist(),
        }
    return out


class Chessboard:
    """The board of the OpenCV photos: 9 x 6 inner corners. Its squares are the unit of length."""

    corners = np.array([[x, y, 0.0] for y in range(6) for x in range(9)])

    def detect(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ok, points = cv2.findChessboardCorners(gray, (9, 6), None, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return np.zeros(0, int), np.zeros((0, 2))
        term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 50, 1e-3)
        return np.arange(54), cv2.cornerSubPix(gray, points.astype(np.float32), (5, 5), (-1, -1), term).reshape(-1, 2).astype(float)


def real_opencv_pairs() -> dict:
    """A real rig of two cameras. The distance between them never changed, so its scatter shows the repeatability."""
    board, names = Chessboard(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]
    found = {}
    for side in ("left", "right"):
        for i in names:
            photo = load(ROOT / f"samples/opencv_stereo/{side}{i:02d}.jpg")
            found[side, i] = (photo, *board.detect(photo.gray))
    steps, spacing, angles, errors = [], [], [], []
    for i in names:  # leave one pair out, calibrate with the others, then use the pair
        cams = {}
        for side in ("left", "right"):
            views = [(board.corners, found[side, j][2]) for j in names if j != i and len(found[side, j][1])]
            cams[side] = fit_views(views, found[side, i][0].size, side)
        errors += [c.held_out for c in cams.values()]
        if not (len(found["left", i][1]) and len(found["right", i][1])):
            continue
        try:
            dm = reconstruct([found["left", i][0], found["right", i][0]], [cams["left"], cams["right"]], board)
        except CaptureError:
            continue
        R, _ = dm.poses.relative(0, 1)
        steps.append(dm.poses.baseline(0, 1))
        angles.append(cv2.Rodrigues(R)[0].ravel())
        # Independent of the board model: triangulate neighbouring corners and compare their distance with one square.
        a, b = (cams[s].normalise(found[s, i][2]) for s in ("left", "right"))
        p = dm.poses
        z = depth_from_match(p.R[0], p.t[0], p.R[1], p.t[1], 1.0, a, b)
        X = np.column_stack([a, np.ones(len(a))]) * z[:, None]
        grid = X.reshape(6, 9, 3)
        spacing += (
            np.linalg.norm(np.diff(grid, axis=1), axis=-1).ravel().tolist()
            + np.linalg.norm(np.diff(grid, axis=0), axis=-1).ravel().tolist()
        )
    steps, spacing = np.array(steps), np.array(spacing)
    return {
        "pairs": len(steps), "of": len(names), "held_out_px": float(np.mean(errors)),
        "baseline_squares": float(steps.mean()), "baseline_scatter_pct": 100 * float(steps.std(ddof=1) / steps.mean()),
        "angle_scatter_deg": float(np.degrees(np.std(angles, axis=0, ddof=1).max())),
        "square_mean": float(spacing.mean()), "square_scatter_pct": 100 * float(spacing.std()),
    }  # fmt: skip


# ----------------------------------------------------------------------------------------------------- summary

BINS = ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.2))


def _bootstrap(per_scene: list[np.ndarray], rng: np.random.Generator, rounds: int = 2000) -> list[float]:
    """95 % interval of the mean error; whole scenes are drawn again, because points of one scene are not independent."""
    sums, counts = np.array([v.sum() for v in per_scene]), np.array([len(v) for v in per_scene])
    pick = rng.integers(0, len(per_scene), (rounds, len(per_scene)))
    return np.percentile(sums[pick].sum(1) / counts[pick].sum(1), [2.5, 97.5]).tolist()


def summary(trials: list[dict], focus: list[dict]) -> dict:
    rng, out = np.random.default_rng(0), {"scenes": len(trials), "methods": {}, "focus": {}}
    out["focal_error_pct"] = 100 * float(np.mean([abs(t["focal_error"]) for t in trials]))
    for name, title in NAMES.items():
        done = [t["methods"][name] for t in trials if name in t["methods"]]
        rows = [np.array([r for r in m["points"] if r[1] is not None], float).reshape(-1, 3) for m in done]
        asked = sum(len(m["points"]) for m in done)
        all_rows = np.concatenate(rows)
        rel = np.abs(all_rows[:, 1] / all_rows[:, 0] - 1) * 100
        L = np.concatenate([np.array(m["lengths"], float).reshape(-1, 3) for m in done])
        out["methods"][name] = {
            "title": title, "scenes": len(done), "failed": len(trials) - len(done), "points": len(all_rows),
            "measured_pct": 100 * len(all_rows) / asked,
            "mean_abs_pct": float(rel.mean()), "interval": _bootstrap([np.abs(r[:, 1] / r[:, 0] - 1) * 100 for r in rows if len(r)], rng),
            "median_abs_pct": float(np.median(rel)), "p95_pct": float(np.percentile(rel, 95)), "over_5_pct": float((rel > 5).mean() * 100),
            "inside_2_sigma_pct": 100 * float(np.mean(np.abs(all_rows[:, 1] - all_rows[:, 0]) < 2 * all_rows[:, 2])),
            "length_mean_abs_mm": 1000 * float(np.mean(np.abs(L[:, 1] - L[:, 0]))), "length_median_abs_pct": 100 * float(np.median(np.abs(L[:, 1] / L[:, 0] - 1))),
            "length_inside_2_sigma_pct": 100 * float(np.mean(np.abs(L[:, 1] - L[:, 0]) < 2 * L[:, 2])),
            "seconds": float(np.median([m["seconds"] for m in done])),
            "by_distance": [
                {"from": a, "to": b, "n": int(k.sum()), "mean_abs_pct": float(rel[k].mean()), "median_abs_pct": float(np.median(rel[k])), "p95_pct": float(np.percentile(rel[k], 95))}
                for a, b in BINS
                if (k := (all_rows[:, 0] >= a) & (all_rows[:, 0] < b)).sum() > 20
            ],
        }  # fmt: skip
    for name in ("fixed", "adjusted"):
        r = np.concatenate([np.array(t["methods"][name]["points"], float) for t in focus])
        rel = np.abs(r[:, 1] / r[:, 0] - 1) * 100
        out["focus"][name] = {
            "scenes": len(focus), "mean_abs_pct": float(rel.mean()),
            "inside_2_sigma_pct": 100 * float(np.mean(np.abs(r[:, 1] - r[:, 0]) < 2 * r[:, 2])),
        }  # fmt: skip
    return out


def _rounded(v):
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_rounded(x) for x in v]
    return round(v, 5) if isinstance(v, float) else v


def _stored(job: tuple) -> dict:
    """Run one trial, or read it if an interrupted run already finished it."""
    function, seed = job
    path = ROOT / "results/parts" / f"{function.__name__}_{seed}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(function(seed), default=float))
    return json.loads(path.read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["run", "real", "summary"])
    p.add_argument("--scenes", type=int, default=30)
    p.add_argument("--focus-scenes", type=int, default=16)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--no-ai", action="store_true")
    a = p.parse_args()
    folder = ROOT / "results"
    raw, final = folder / "trials.json", folder / "summary.json"
    if a.what == "run":
        jobs = [(scene_trial, TEST_SEED + k) for k in range(a.scenes)] + [(focus_trial, TEST_SEED + 500 + k) for k in range(a.focus_scenes)]
        with ProcessPoolExecutor(a.jobs) as pool:
            done = list(pool.map(_stored, jobs))
        raw.write_text(json.dumps(_rounded({"trials": done[: a.scenes], "focus": done[a.scenes :]}), separators=(",", ":")))
    out = json.loads(final.read_text()) if final.exists() else {}
    if a.what != "real":
        data = json.loads(raw.read_text())
        out["simulated"] = summary(data["trials"], data["focus"])
    if a.what != "summary":
        out["motorcycle"], out["opencv_pairs"] = real_motorcycle(not a.no_ai), real_opencv_pairs()
    final.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
