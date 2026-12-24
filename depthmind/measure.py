"""Distances and lengths with an uncertainty that contains matching, pose, scale and focal length."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .depth import DepthMap, depth_from_match
from .errors import CaptureError


@dataclass
class Point:
    x: float
    y: float
    depth: float  # metres along the viewing direction
    distance: float  # metres in a straight line from the lens
    sigma: float  # standard deviation of the depth
    valid: float  # share of measured pixels around the point

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Length:
    metres: float
    sigma: float


def _patch(dm: DepthMap, x: float, y: float, radius: int) -> tuple[float, float, float]:
    """Depth, random error and share of valid pixels around a point, following a sloped surface."""
    h, w = dm.depth.shape
    if not (0 <= x < w and 0 <= y < h):
        raise CaptureError("The point is outside the image.")
    x0, x1 = max(0, round(x) - radius), min(w, round(x) + radius + 1)
    y0, y1 = max(0, round(y) - radius), min(h, round(y) + radius + 1)
    d, s = dm.depth[y0:y1, x0:x1], dm.sigma_random[y0:y1, x0:x1]
    ok = np.isfinite(d)
    share = float(ok.mean())
    if share < 0.3:
        raise CaptureError("Nothing was measured here: too smooth, reflecting, or hidden in the other photos.")
    ys, xs = np.nonzero(ok)
    v, middle = 1 / d[ok], float(np.median(1 / d[ok]))
    near = np.abs(v - middle) < np.maximum(4 * np.median(np.abs(v - middle)), 3 * float(np.median(s[ok])) * middle**2)
    A = np.column_stack([xs[near] + x0 - x, ys[near] + y0 - y, np.ones(near.sum())])
    value = middle
    if near.sum() >= 12 and share > 0.6:  # 1/z of a plane is linear in the image
        value = float(np.linalg.lstsq(A, v[near], rcond=None)[0][2])
        if abs(value - middle) > 0.1 * middle:
            value = middle
    # Neighbouring pixels share their matching window, so the patch counts as a few measurements only.
    return 1 / value, float(np.median(s[ok])) / np.sqrt(max(1.0, near.sum() / 81)), share


def _systematic(dm: DepthMap, points: list[Point]) -> np.ndarray:
    """Covariance of the depths caused by errors of pose, scale and focal length, which all points share."""
    if dm.poses is None:
        return np.zeros((len(points),) * 2)
    p, scale = dm.poses, dm.poses.focal_scale
    used = [i for i in range(1, len(p.R))]
    xr = np.array([dm.ray(q.x, q.y)[:2] for q in points]) * scale
    X = np.array([dm.ray(q.x, q.y) * q.depth for q in points])
    n = 6 * len(p.R) + 1
    J = np.zeros((len(points), n + 1))
    total = 0.0
    for s in used:
        R, t = p.relative(0, s)
        weight = p.baseline(0, s) ** 2
        Y = X @ R.T + t
        xs = Y[:, :2] / Y[:, 2:] * scale

        def z(step, s=s, xs=xs):
            Rr = cv2.Rodrigues(step[0:3])[0] @ p.R[0]
            Rs = cv2.Rodrigues(step[6 * s : 6 * s + 3])[0] @ p.R[s]
            return depth_from_match(Rr, p.t[0] + step[3:6], Rs, p.t[s] + step[6 * s + 3 : 6 * s + 6], scale * np.exp(step[-1]), xr, xs)

        for k in [*range(6), *range(6 * s, 6 * s + 6), n - 1]:
            e = np.zeros(n)
            e[k] = 1e-6
            J[:, k] += weight * (z(e) - z(-e)) / 2e-6
        total += weight
    J /= total
    J[:, n] = [q.depth for q in points]  # focal length of the calibration
    C = np.zeros((n + 1, n + 1))
    C[:n, :n] = p.cov
    if p.cov[-1, -1] == 0:
        C[n, n] = dm.cameras[0].sigma_f ** 2
    return J @ C @ J.T


def point(dm: DepthMap, x: float, y: float, radius: int = 6) -> Point:
    depth, random, share = _patch(dm, x, y, radius)
    q = Point(float(x), float(y), depth, depth * float(np.linalg.norm(dm.ray(x, y))), random, share)
    q.sigma = float(np.sqrt(random**2 + _systematic(dm, [q])[0, 0]))
    return q


def length(dm: DepthMap, a: tuple[float, float], b: tuple[float, float], radius: int = 6) -> Length:
    """Straight distance between two points of the scene. Its scale does not depend on where the lens is."""
    pts, random = [], []
    for x, y in (a, b):
        depth, s, share = _patch(dm, x, y, radius)
        pts.append(Point(x, y, depth, 0, s, share))
        random.append(s)
    rays = np.array([dm.ray(q.x, q.y) for q in pts])
    X = rays * np.array([[q.depth] for q in pts])
    u = X[1] - X[0]
    size = float(np.linalg.norm(u))
    if size == 0:
        return Length(0.0, 0.0)
    g = np.array([-(rays[0] @ u), rays[1] @ u]) / size
    C = np.diag(np.square(random)) + _systematic(dm, pts)
    click = 0.7 * np.mean([q.depth for q in pts]) / dm.K[0, 0]  # nobody hits an edge exactly
    return Length(size, float(np.sqrt(g @ C @ g + 2 * click**2)))
