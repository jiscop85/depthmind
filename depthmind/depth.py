"""Dense metric depth from two or more photos, with a standard deviation for every pixel."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .board import Board
from .camera import Camera
from .errors import CaptureError
from .images import Photo
from .poses import Poses, solve_poses

SIGMA_DISPARITY = 0.14  # smallest matching error in pixels, chosen on the development scenes
MIN_CORRELATION = 0.7  # between a 9 x 9 neighbourhood and its match, chosen on the development scenes
SHARED_ERROR = 0.6  # part of the matching error that all pairs share, chosen on the development scenes
MIN_PARALLAX = 1.5  # degrees, at the median distance


@dataclass
class DepthMap:
    """Depth in metres along the viewing direction of the first photo, NaN where nothing was measured."""

    image: np.ndarray  # first photo without lens distortion
    K: np.ndarray
    depth: np.ndarray
    sigma_random: np.ndarray  # matching error, independent from place to place
    support: np.ndarray  # number of photo pairs that agree
    poses: Poses | None = None
    cameras: list[Camera] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return float(np.isfinite(self.depth).mean())

    def ray(self, x: float, y: float) -> np.ndarray:
        return np.array([(x - self.K[0, 2]) / self.K[0, 0], (y - self.K[1, 2]) / self.K[1, 1], 1.0])

    def cloud(self, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Points (N, 3) in metres and colours (N, 3) as RGB."""
        ys, xs = np.mgrid[0 : self.depth.shape[0] : step, 0 : self.depth.shape[1] : step]
        z = self.depth[ys, xs]
        ok = np.isfinite(z)
        X = np.stack([(xs - self.K[0, 2]) / self.K[0, 0] * z, (ys - self.K[1, 2]) / self.K[1, 1] * z, z], -1)
        return X[ok].astype(np.float32), self.image[ys, xs][ok][:, ::-1]


def _frame(baseline: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Rotation into a frame whose x axis is the baseline. Works for any direction of movement."""
    x = baseline / np.linalg.norm(baseline)
    z = forward - (forward @ x) * x
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z])


def depth_from_match(Rr, tr, Rs, ts, scale, xr, xs) -> np.ndarray:
    """Depth in the first camera from a pair of matching ideal coordinates (..., 2)."""
    R = Rs @ Rr.T
    t = ts - R @ tr
    centre = -R.T @ t
    Q = _frame(centre, np.array([0, 0, 1.0]) + R[2])
    a = np.concatenate([np.asarray(xr) / scale, np.ones((*np.shape(xr)[:-1], 1))], -1)
    b = np.concatenate([np.asarray(xs) / scale, np.ones((*np.shape(xs)[:-1], 1))], -1) @ R
    a, b = a @ Q.T, b @ Q.T
    d = a[..., 0] / a[..., 2] - b[..., 0] / b[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.norm(centre) / d / a[..., 2]


def _agreement(left: np.ndarray, right: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of the surroundings of each pixel with the place it was matched to, and the grey-level variance.

    On a smooth wall only sensor noise is left, which is different in every photo, so the correlation is near zero.
    """
    a, size = left.astype(np.float32), (9, 9)
    b = cv2.remap(right.astype(np.float32), xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ma, mb = cv2.blur(a, size), cv2.blur(b, size)
    va, vb = cv2.blur(a * a, size) - ma * ma, cv2.blur(b * b, size) - mb * mb
    cov = cv2.blur(a * b, size) - ma * mb
    return cov / np.sqrt(np.maximum(va, 0.05) * np.maximum(vb, 0.05)), va


def _refine(left: np.ndarray, right: np.ndarray, d: np.ndarray, ys: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Improve a disparity below one pixel by least squares on the grey values (Lucas-Kanade along the row).

    Semi-global matching interpolates its cost, which pulls results towards whole pixels by up to 0.2 pixels.
    """
    a, r, size = left.astype(np.float32), right.astype(np.float32), (15, 15)
    slope = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3) / 8
    columns = np.arange(left.shape[1], dtype=np.float32)[None]
    ok, start = np.isfinite(d), np.nan_to_num(d)
    now, a0 = start.copy(), a - cv2.blur(a, size)
    for _ in range(rounds):
        b = cv2.remap(r, columns - now, ys, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        g = cv2.remap(slope, columns - now, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b0, g0 = b - cv2.blur(b, size), g - cv2.blur(g, size)
        gain = np.clip(cv2.blur(a0 * b0, size) / np.maximum(cv2.blur(b0 * b0, size), 0.05), 0.5, 2)
        step = cv2.blur(g0 * (a0 / gain - b0), size) / np.maximum(cv2.blur(g0 * g0, size), 0.05)
        now = now - np.clip(step, -0.5, 0.5)
    good = ok & (np.abs(now - start) < 1.0)  # a larger change means that the step ran away
    return np.where(good, now, d).astype(np.float32)


def _sgbm(low: int, count: int, block: int = 5) -> cv2.StereoSGBM:
    return cv2.StereoSGBM_create(
        minDisparity=low, numDisparities=count, blockSize=block, P1=8 * block**2, P2=32 * block**2, disp12MaxDiff=-1,
        preFilterCap=31, uniquenessRatio=5, speckleWindowSize=120, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )  # fmt: skip


def match_pair(left, right, low: int, count: int, seen_left=None, seen_right=None) -> tuple[np.ndarray, np.ndarray]:
    """Disparity of the left image and its standard deviation. NaN where the two directions disagree.

    `seen_left` and `seen_right` mark the pixels (255) that come from the photos and not from outside of them.
    """
    pad = max(0, low + count)
    more = max(0, -low)
    a = cv2.copyMakeBorder(left, 0, 0, pad, more, cv2.BORDER_CONSTANT, value=0)
    b = cv2.copyMakeBorder(right, 0, 0, pad, more, cv2.BORDER_CONSTANT, value=0)
    matcher = _sgbm(low, count)
    there = matcher.compute(a, b).astype(np.float32) / 16
    back = matcher.compute(cv2.flip(b, 1), cv2.flip(a, 1)).astype(np.float32)[:, ::-1] / 16
    end = pad + left.shape[1]
    there, back = there[:, pad:end], back[:, pad:end]
    d = np.where(there >= low, there, np.nan)
    xs = np.arange(left.shape[1], dtype=np.float32)[None] - np.nan_to_num(d, nan=1e6)
    ys = np.repeat(np.arange(left.shape[0], dtype=np.float32)[:, None], left.shape[1], 1)
    other = cv2.remap(back.copy(), xs, ys, cv2.INTER_NEAREST, borderValue=-1e6)
    d[~(np.abs(other - d) <= 1.0)] = np.nan
    if seen_right is not None:
        d[(cv2.remap(seen_right, xs, ys, cv2.INTER_NEAREST, borderValue=0) == 0) | (seen_left == 0)] = np.nan
    # The correlation tells how much of the grey-level variance is noise, the gradient along the row how well a
    # shift can be seen. Together they give the matching error.
    d = _refine(left, right, d, ys)
    exact = np.arange(left.shape[1], dtype=np.float32)[None] - np.nan_to_num(d)
    rho, variance = _agreement(left, right, exact, ys)
    g = cv2.Sobel(left, cv2.CV_32F, 1, 0, ksize=3) / 8
    energy = 81 * cv2.blur(g * g, (9, 9)) * np.clip(rho, 0.05, 1)
    sigma = np.sqrt(SIGMA_DISPARITY**2 + 2 * np.clip(1 - rho, 0, 1) * variance / np.maximum(energy, 1e-3))
    d[rho < MIN_CORRELATION] = np.nan
    d[sigma > 1.0] = np.nan
    return d, sigma


def _pair_depth(ref, src, cam_r, cam_s, R, t, scale, near, far):
    """Inverse depth of the first photo from one other photo, and its standard deviation."""
    centre = -R.T @ t
    B = np.linalg.norm(centre)
    Q = _frame(centre, np.array([0, 0, 1.0]) + R[2])
    f = (cam_r.fx + cam_r.fy) / 2 * scale
    rotations = (Q, Q @ R.T)  # camera -> common frame
    boxes = []
    for cam, rot in zip((cam_r, cam_s), rotations, strict=True):
        w, h = cam.size
        edge = np.array([[x, y] for x in np.linspace(0, w - 1, 9) for y in np.linspace(0, h - 1, 9)])
        p = np.column_stack([cam.normalise(edge) / scale, np.ones(len(edge))]) @ rot.T
        if p[:, 2].min() < 0.2:
            raise CaptureError("The camera moved forward or turned too much. Move it sideways and keep looking at the scene.")
        p = f * p[:, :2] / p[:, 2:]
        boxes.append((p.min(0), p.max(0)))
    y0, y1 = max(b[0][1] for b in boxes), min(b[1][1] for b in boxes)
    height = int(min(y1 - y0, 1.5 * max(cam_r.size)))
    if height < 100:
        raise CaptureError("The two photos show different parts of the scene.")
    maps = []
    for cam, rot, (lo, hi) in zip((cam_r, cam_s), rotations, boxes, strict=True):
        width = int(min(hi[0] - lo[0], 1.6 * max(cam_r.size)))
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
        rays = np.stack([(xs + lo[0]) / f, (ys + y0) / f, np.ones_like(xs)], -1) @ rot
        xn = rays[..., :2] / rays[..., 2:] * scale
        maps.append((_distort(cam, xn), lo[0], width))
    images, seen = [], []
    width = max(m[2] for m in maps)
    for photo, cam, (m, _, _) in zip((ref, src), (cam_r, cam_s), maps, strict=True):
        inside = (m[..., 0] >= 1) & (m[..., 0] <= cam.size[0] - 2) & (m[..., 1] >= 1) & (m[..., 1] <= cam.size[1] - 2)
        inside = cv2.copyMakeBorder(inside.astype(np.uint8) * 255, 0, 0, 0, width - m.shape[1], cv2.BORDER_CONSTANT, value=0)
        seen.append(cv2.erode(inside, np.ones((5, 5), np.uint8), borderValue=0))
        img = cv2.remap(photo, m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderValue=0)
        images.append(cv2.copyMakeBorder(img, 0, 0, 0, width - img.shape[1], cv2.BORDER_CONSTANT, value=0))
    offset = maps[1][1] - maps[0][1]  # column 0 means different directions in the two images
    low = int(np.floor(f * B / far + offset)) - 2
    count = int(np.ceil((f * B / near + offset - low) / 16)) * 16
    if count > 640:
        raise CaptureError("Something is too close to the camera, or the camera moved too far. Use a smaller step.")
    d, sigma = match_pair(*images, low, max(count, 16), *seen)
    inverse = (d - offset) / (f * B)  # 1/Z in the common frame
    w, h = cam_r.size
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    K = scaled(cam_r.K, scale)
    ray = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)], -1) @ Q.T
    mx = (f * ray[..., 0] / ray[..., 2] - maps[0][1]).astype(np.float32)
    my = (f * ray[..., 1] / ray[..., 2] - y0).astype(np.float32)
    inv = cv2.remap(inverse.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=np.nan)
    nearest = cv2.remap(inverse.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderValue=np.nan)
    inv[np.abs(inv - nearest) > 1.5 / (f * B)] = np.nan  # do not mix the two sides of an edge
    s = cv2.remap(sigma, mx, my, cv2.INTER_LINEAR, borderValue=np.nan) / (f * B)
    z = ray[..., 2]
    return inv * z, s * z


def _distort(cam: Camera, xn: np.ndarray) -> np.ndarray:
    k1, k2, p1, p2, k3 = cam.dist
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    u = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    v = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([cam.fx * u + cam.cx, cam.fy * v + cam.cy], -1).astype(np.float32)


def scaled(K: np.ndarray, scale: float) -> np.ndarray:
    K = K.copy()
    K[0, 0] *= scale
    K[1, 1] *= scale
    return K


def undistort(photo: np.ndarray, cam: Camera, scale: float = 1.0) -> np.ndarray:
    """The photo as a camera without lens distortion would have taken it."""
    ys, xs = np.mgrid[0 : cam.size[1], 0 : cam.size[0]].astype(np.float64)
    m = _distort(cam, np.stack([(xs - cam.cx) / cam.fx, (ys - cam.cy) / cam.fy], -1))
    return cv2.remap(photo, m[..., 0], m[..., 1], cv2.INTER_LINEAR)


def reconstruct(
    photos: list[Photo],
    camera: Camera | list[Camera],
    board: Board | None = None,
    baseline: tuple[float, float] | None = None,
    focal_prior: float = 0.0,
) -> DepthMap:
    """Depth of the first photo from all others. The scene must not move between the photos."""
    if len(photos) < 2:
        raise CaptureError("At least two photos from different places are needed.")
    cameras = camera if isinstance(camera, list) else [camera] * len(photos)
    for p, c in zip(photos, cameras, strict=True):
        c.check(p.size, p.orientation)
    grays = [p.gray for p in photos]
    poses = solve_poses(grays, cameras, board, baseline, focal_prior)
    z = (poses.points @ poses.R[0].T + poses.t[0])[:, 2]
    middle = float(np.median(z))
    steps = [poses.baseline(0, i) for i in range(1, len(photos))]
    parallax = np.degrees(np.arctan(np.array(steps) / middle))
    if parallax.max() < MIN_PARALLAX:
        raise CaptureError(
            f"The camera moved only {100 * max(steps):.1f} cm, too little for a scene at {middle:.1f} m. "
            f"Move it by about {100 * middle * 0.07:.0f} cm."
        )
    near, far = 0.65 * float(np.percentile(z, 0.5)), 2.0 * float(np.percentile(z, 99.5))
    inv, sig, problems = [], [], []
    for i in range(1, len(photos)):
        if parallax[i - 1] < MIN_PARALLAX:
            continue
        try:
            a, s = _pair_depth(grays[0], grays[i], cameras[0], cameras[i], *poses.relative(0, i), poses.focal_scale, near, far)
        except CaptureError as e:
            problems.append(e)
            continue
        inv.append(a)
        sig.append(s)
    if not inv:
        raise problems[0]
    depth, sigma, support = fuse(np.stack(inv), np.stack(sig))
    out = DepthMap(undistort(photos[0].bgr, cameras[0]), scaled(cameras[0].K, poses.focal_scale), depth, sigma, support, poses, cameras)
    if out.coverage < 0.06:
        raise CaptureError(
            f"Only {100 * out.coverage:.0f} % of the photo could be measured. Something moved, the photos show different scenes, "
            "or the surfaces are too smooth."
        )
    out.info = {
        "photos": len(photos), "pairs_used": len(inv), "steps_cm": [round(100 * s, 2) for s in steps],
        "median_distance_m": round(middle, 3), "features": poses.features, "reprojection_px": round(poses.rms, 3),
        "focal_scale": round(poses.focal_scale, 5), "coverage": round(out.coverage, 4), "scale_from": poses.scale_from,
    }  # fmt: skip
    return out


def remove_specks(depth: np.ndarray, smallest: int = 200) -> np.ndarray:
    """Mask of pixels that belong to a connected surface of at least `smallest` pixels."""
    v = np.nan_to_num(1000 / depth, nan=0.0, posinf=0.0).clip(0, 30000)
    levels = (v * 4).clip(0, 32000).astype(np.int16)
    out = levels.copy()
    cv2.filterSpeckles(out, 0, smallest, 4 * 15)
    return out > 0


def fuse(inv: np.ndarray, sig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine the pairs. A pixel is kept only if no usable pair clearly contradicts the others."""
    good = np.isfinite(inv) & (inv > 0)
    v, s = np.where(good, inv, 0.0), np.where(good, sig, 1.0)
    w = good / s**2
    if len(inv) > 1:
        order = np.where(good, inv, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pixels that no pair measured
            middle = np.nanmedian(order, 0)
        agree = good & (np.abs(inv - middle) < 3 * np.maximum(s, 1e-9))
        enough = agree.sum(0) > 0.5 * good.sum(0)
        w = w * agree * enough
    total = w.sum(0)
    support = (w > 0).sum(0).astype(np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (w * v).sum(0) / total
        depth = np.where(total > 0, 1 / mean, np.nan)
        # The pairs share the first photo, so a part of their errors is common and does not average out.
        best = np.sqrt(1 / w.max(0))
        sigma = np.where(total > 0, depth**2 * np.sqrt(1 / total + (SHARED_ERROR * best) ** 2 * (support > 1)), np.nan)
    lonely = ~remove_specks(depth)
    depth[lonely], sigma[lonely], support[lonely] = np.nan, np.nan, 0
    return depth.astype(np.float32), sigma.astype(np.float32), support
