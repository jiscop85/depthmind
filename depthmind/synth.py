"""Rendered scenes with exact depth. Every image made here is simulated, not photographed."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .board import Board
from .camera import Camera


@dataclass
class Quad:
    """A flat textured rectangle: corner, two edge vectors (metres) and an image."""

    corner: np.ndarray
    u: np.ndarray
    v: np.ndarray
    texture: np.ndarray
    lit: bool = True

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.u, self.v)
        return n / np.linalg.norm(n)


def noise(rng: np.random.Generator, shape: tuple[int, int], finest: float, octaves: int = 5) -> np.ndarray:
    """Smooth random pattern with several scales, mean 0, standard deviation 1."""
    out = np.zeros(shape, np.float32)
    for k in range(octaves):
        cell = finest * 2**k
        small = rng.normal(size=(max(2, int(shape[0] / cell) + 2), max(2, int(shape[1] / cell) + 2)))
        out += 0.75 ** (octaves - 1 - k) * cv2.resize(small.astype(np.float32), shape[::-1], interpolation=cv2.INTER_CUBIC)
    return (out - out.mean()) / out.std()


def material(rng: np.random.Generator, size: tuple[float, float], contrast: float, colour=None) -> np.ndarray:
    """Texture for a surface of the given size in metres. contrast is the standard deviation in grey levels."""
    shape = tuple(int(np.clip(s * 900, 60, 2600)) for s in size[::-1])
    colour = rng.uniform(70, 185, 3) if colour is None else np.asarray(colour, float)
    detail = noise(rng, shape, 2.5) * contrast
    tint = noise(rng, shape, 40, 2) * contrast * 0.3
    img = colour[None, None] + detail[..., None] + tint[..., None] * rng.uniform(-1, 1, 3)
    return np.clip(img, 4, 250).astype(np.float32)


def box(rng: np.random.Generator, centre, size, yaw: float, contrast: float) -> list[Quad]:
    """Box standing on y = centre[1] (y points down), with its top and four sides."""
    w, h, d = size
    c, s = np.cos(yaw), np.sin(yaw)
    x, z, up = np.array([c, 0, s]), np.array([-s, 0, c]), np.array([0, -1.0, 0])
    base, colour, quads = np.asarray(centre, float), rng.uniform(70, 190, 3), []
    for a, b, wa in ((x, -z, w), (z, x, d), (-x, z, w), (-z, -x, d)):
        depth = d if wa == w else w
        corner = base + b * depth / 2 - a * wa / 2 + up * h
        quads.append(Quad(corner, a * wa, -up * h, material(rng, (wa, h), contrast, colour)))
    top = base + up * h - x * w / 2 - z * d / 2
    quads.append(Quad(top, x * w, z * d, material(rng, (w, d), contrast, colour)))
    return quads


@dataclass
class Scene:
    quads: list[Quad]
    board_pose: tuple[np.ndarray, np.ndarray]  # board -> world

    def render(self, K: np.ndarray, size: tuple[int, int], R: np.ndarray, t: np.ndarray, ss: int = 2):
        """Image (float, BGR) at ss times the size, and exact depth at the size itself."""
        w, h = size
        S = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
        colour = np.zeros((h * ss, w * ss, 3), np.float32)
        near_fine = np.zeros((h * ss, w * ss), np.float32)  # 1/z of the closest surface so far
        near = np.zeros((h, w), np.float64)
        light = np.array([0.35, -0.75, -0.55])
        for q in self.quads:
            corner, u, v = R @ q.corner + t, R @ q.u, R @ q.v
            n = np.cross(u, v)
            if abs(n @ corner) < 1e-12:
                continue
            plane = n / (n @ corner)  # plane . X = 1, so 1/z is linear in the image
            poly = _clip(np.array([corner, corner + u, corner + u + v, corner + v]))
            if len(poly) < 3:
                continue
            th, tw = q.texture.shape[:2]
            to_image = np.column_stack([u / tw, v / th, corner + 0.5 * u / tw + 0.5 * v / th])
            shade = (
                1.0
                if not q.lit
                else 0.72 + 0.28 * abs(float(np.cross(q.u, q.v) @ light)) / (np.linalg.norm(np.cross(q.u, q.v)) * np.linalg.norm(light))
            )
            for fine in (True, False):
                Ks = S @ K if fine else K
                H, W = near_fine.shape if fine else near.shape
                p = poly @ Ks.T
                p = p[:, :2] / p[:, 2:]
                x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
                x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, (W, H))
                if x1 <= x0 or y1 <= y0:
                    continue
                g = np.linalg.inv(Ks).T @ plane
                ys, xs = np.arange(y0, y1)[:, None], np.arange(x0, x1)[None]
                inv = g[0] * xs + g[1] * ys + g[2]
                back = np.linalg.inv(Ks @ to_image)
                a = back[0, 0] * xs + back[0, 1] * ys + back[0, 2]
                b = back[1, 0] * xs + back[1, 1] * ys + back[1, 2]
                c = back[2, 0] * xs + back[2, 1] * ys + back[2, 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    a, b = a / c, b / c
                inside = (inv > 1e-6) & (a >= -0.5) & (a < tw - 0.5) & (b >= -0.5) & (b < th - 0.5)
                if not fine:
                    view = near[y0:y1, x0:x1]
                    hit = inside & (inv > view)
                    view[hit] = inv[hit]
                    continue
                view = near_fine[y0:y1, x0:x1]
                hit = inside & (inv > view)
                view[hit] = inv[hit]
                ratio = np.sqrt(abs(np.linalg.det(back)) / np.maximum(abs(c), 1e-12) ** 3)
                texture = _shrink(q.texture, float(np.median(ratio[hit])) if hit.any() else 1.0)
                sx, sy = texture.shape[1] / tw, texture.shape[0] / th
                patch = cv2.remap(
                    texture, ((a + 0.5) * sx - 0.5).astype(np.float32), ((b + 0.5) * sy - 0.5).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )  # fmt: skip
                colour[y0:y1, x0:x1][hit] = patch[hit] * shade
        with np.errstate(divide="ignore"):
            depth = np.where(near > 0, 1 / near, np.nan)
        return colour, depth

    def photograph(self, camera: Camera, R, t, rng: np.random.Generator, noise_level: float = 1.0, blur: float = 0.6):
        """What the given camera would record: lens distortion, vignetting, blur, sensor noise and JPEG."""
        w, h, ss = *camera.size, 2
        margin = 1.25
        K = camera.K.copy()
        K[:2, 2] += np.array([w, h]) * (margin - 1) / 2
        ideal, _ = self.render(K, (int(w * margin), int(h * margin)), R, t, ss)
        ys, xs = np.mgrid[0 : h * ss, 0 : w * ss].astype(np.float64)
        px = np.stack([(xs - (ss - 1) / 2) / ss, (ys - (ss - 1) / 2) / ss], -1)
        coarse = px[::8, ::8]
        n = camera.normalise(coarse.reshape(-1, 2)).reshape(*coarse.shape)
        target = n * [K[0, 0], K[1, 1]] + K[:2, 2]
        shift = (target - coarse).astype(np.float32)  # smooth, so it can be interpolated
        A = np.float32([[8, 0, 0], [0, 8, 0]])
        shift = cv2.warpAffine(shift, A, (w * ss, h * ss), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        at = (px + shift) * ss + (ss - 1) / 2
        img = cv2.remap(ideal, at.astype(np.float32), None, cv2.INTER_LINEAR)
        if blur:
            img = cv2.GaussianBlur(img, (0, 0), blur * ss)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        r2 = ((np.arange(w) - w / 2) ** 2)[None] + ((np.arange(h) - h / 2) ** 2)[:, None]
        img *= (1 - 0.3 * r2 / r2.max())[..., None].astype(np.float32)
        sigma = noise_level * np.sqrt(1.5**2 + 0.045 * np.maximum(img, 0))
        img = np.clip(img + rng.normal(size=img.shape).astype(np.float32) * sigma.astype(np.float32), 0, 255)
        jpeg = cv2.imencode(".jpg", img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


def _shrink(texture: np.ndarray, ratio: float) -> np.ndarray:
    """Reduce a texture that will be seen from far away, so that it does not flicker."""
    if ratio <= 1.2:
        return texture
    size = (max(2, round(texture.shape[1] / ratio)), max(2, round(texture.shape[0] / ratio)))
    return cv2.resize(texture, size, interpolation=cv2.INTER_AREA)


def _clip(poly: np.ndarray, near: float = 0.02) -> np.ndarray:
    out = []
    for a, b in zip(poly, np.roll(poly, -1, 0), strict=True):
        if a[2] >= near:
            out.append(a)
        if (a[2] >= near) != (b[2] >= near):
            out.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(out).reshape(-1, 3)


def look_at(eye, target, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """World -> camera for a camera at `eye` that looks at `target`; y points down."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    c, s = np.cos(roll), np.sin(roll)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ R
    return R, -R @ eye


def board_quads(board: Board, origin: np.ndarray, R: np.ndarray, margin: float = 0.012) -> list[Quad]:
    w, h = board.size
    img = cv2.cvtColor(board.image(120), cv2.COLOR_GRAY2BGR).astype(np.float32) * (210 / 255) + 18
    paper = np.full((20, 20, 3), 228, np.float32)
    x, y, back = R[:, 0], R[:, 1], R[:, 2] * 5e-4
    return [
        Quad(origin, x * w, y * h, img),
        Quad(origin - (x + y) * margin + back, x * (w + 2 * margin), y * (h + 2 * margin), paper),
    ]


def desk(seed: int, board: Board, contrast: float = 26.0) -> Scene:
    """A desk against a wall: the board leans near the middle, boxes stand between 0.5 and 2.6 m."""
    rng = np.random.default_rng(seed)
    floor, wall = 0.42, rng.uniform(2.7, 3.2)
    quads = [
        Quad(np.array([-3.0, floor, 0.05]), np.array([6.0, 0, 0]), np.array([0, 0, wall]), material(rng, (6, wall), contrast)),
        Quad(np.array([-3.0, -2.2, wall]), np.array([6.0, 0, 0]), np.array([0, 2.62, 0]), material(rng, (6, 2.62), contrast * 0.7)),
    ]
    for k, z in enumerate((0.75, 1.05, 1.45, 1.9, 2.35)):
        side = -1 if k % 2 else 1
        x = side * rng.uniform(0.24, 0.42) * z
        size = rng.uniform([0.1, 0.12, 0.08], [0.22, 0.34, 0.2]) * (0.6 + 0.4 * z)
        quads += box(rng, [x, floor, z + rng.uniform(-0.08, 0.08)], size, rng.uniform(-0.7, 0.7), contrast)
    lean, turn = rng.uniform(-0.3, -0.12), rng.uniform(-0.3, 0.3)
    Rx = np.array([[1, 0, 0], [0, np.cos(lean), -np.sin(lean)], [0, np.sin(lean), np.cos(lean)]])
    Ry = np.array([[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]])
    R = Ry @ Rx
    w, h = board.size
    foot = np.array([rng.uniform(-0.08, 0.08), floor - 0.02, rng.uniform(1.0, 1.35)])
    origin = foot - R @ np.array([w / 2, h, 0])
    return Scene(quads + board_quads(board, origin, R), (R, origin))


def laptop_webcam(rng: np.random.Generator | None = None) -> Camera:
    """A typical 720p laptop camera."""
    j = rng.normal(size=6) if rng is not None else np.zeros(6)
    f = 960 * (1 + 0.04 * j[0])
    return Camera((1280, 720), f, f, 640 + 9 * j[1], 360 + 7 * j[2], [0.05 + 0.03 * j[3], -0.12 + 0.03 * j[4], 0.0006 * j[5], -0.0004, 0.0])


def phone(rng: np.random.Generator | None = None) -> Camera:
    """A typical phone photo, 4:3, reduced to the working size."""
    j = rng.normal(size=6) if rng is not None else np.zeros(6)
    f = 1240 * (1 + 0.04 * j[0])
    return Camera((1600, 1200), f, f, 800 + 8 * j[1], 600 + 8 * j[2], [0.03 + 0.02 * j[3], -0.05 + 0.03 * j[4], 0.0004 * j[5], 0.0003, 0.0])


def calibration_photos(camera: Camera, board: Board, rng: np.random.Generator, count: int = 14) -> list[np.ndarray]:
    """Photos of the board alone, tilted and moved as the app asks for it."""
    wall = Quad(np.array([-3.0, -2.0, 1.6]), np.array([6.0, 0, 0]), np.array([0, 4.0, 0]), material(rng, (6, 4), 12))
    out = []
    w, h = board.size
    for k in range(count):
        a = 2 * np.pi * k / count + rng.normal(0, 0.2)
        tilt = 0.0 if k % 5 == 0 else rng.uniform(0.35, 0.75)
        axis = np.array([np.cos(a), np.sin(a), 0]) * tilt
        roll = rng.normal(0, 0.08) + (np.pi / 2 if k % 2 else 0)
        R = cv2.Rodrigues(axis)[0] @ cv2.Rodrigues(np.array([0, 0, roll]))[0]
        z = rng.uniform(0.33, 0.55)
        reach = np.array(camera.size) / 2 / camera.fx * z * rng.uniform(0.25, 0.6)
        centre = np.array([np.cos(2.4 * k) * reach[0], np.sin(2.4 * k) * reach[1], z])
        origin = centre - R @ np.array([w / 2, h / 2, 0])
        scene = Scene([wall, *board_quads(board, origin, R)], (R, origin))
        out.append(scene.photograph(camera, np.eye(3), np.zeros(3), rng))
    return out


def handheld(rng: np.random.Generator, count: int = 2, step: float = 0.10) -> list[tuple[np.ndarray, np.ndarray]]:
    """Poses of a camera that is moved sideways by hand: neither exactly straight nor exactly parallel."""
    start, poses = np.array([rng.normal(0, 0.03), rng.normal(-0.02, 0.03), 0.0]), []
    offsets = [0.0] + [(1 if k % 2 else -1) * step * ((k + 1) // 2) for k in range(1, count)]
    for d in offsets:
        eye = start + [d, rng.normal(0, 0.008), rng.normal(0, 0.008)]
        poses.append(look_at(eye, [start[0] + 0.6 * d + rng.normal(0, 0.03), rng.normal(0.08, 0.02), 1.5], rng.normal(0, 0.02)))
    return poses
