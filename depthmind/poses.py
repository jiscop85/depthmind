"""Where was the camera? Bundle adjustment over the board corners and natural features.

The board alone gives a poor rotation when it is small in the image: at 2 m, an error of 0.1 pixel in its
corners already turns the camera by a fraction of a degree, and that shifts the whole depth map. So the board
sets the scale, features from the whole image fix the rotation, and both are adjusted together.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .board import Board
from .camera import Camera
from .errors import CaptureError

SIGMA_BOARD, SIGMA_FEATURE = 0.15, 0.5  # expected errors in pixels
MIN_ANGLE = 0.2  # degrees; a point whose rays are closer to parallel has no usable distance


@dataclass
class Poses:
    R: np.ndarray  # (n, 3, 3), world -> camera
    t: np.ndarray  # (n, 3)
    focal_scale: float  # correction of the calibrated focal length
    cov: np.ndarray  # covariance of (rotation, translation) of every camera and of log(focal_scale)
    points: np.ndarray  # sparse scene points in the world
    rms: float  # pixels
    features: int
    scale_from: str

    def relative(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        R = self.R[b] @ self.R[a].T
        return R, self.t[b] - R @ self.t[a]

    def baseline(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.relative(a, b)[1]))


def match_features(grays: list[np.ndarray], cameras: list[Camera], count: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    """Tracks that start in the first image. Returns ideal coordinates (tracks, images, 2), NaN if not seen."""
    sift = cv2.SIFT_create(count, contrastThreshold=0.01)
    found = [sift.detectAndCompute(g, None) for g in grays]
    if any(d is None or len(k) < 20 for k, d in found):
        raise CaptureError("Too little to see. Add things with a pattern (books, boxes, newspaper) and more light.")
    roots = []
    for _, d in found:
        roots.append(np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)).astype(np.float32))
    first = np.array([k.pt for k in found[0][0]])
    tracks = np.full((len(first), len(grays), 2), np.nan)
    tracks[:, 0] = cameras[0].normalise(first)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i in range(1, len(grays)):
        there, back = matcher.knnMatch(roots[0], roots[i], 2), matcher.match(roots[i], roots[0])
        back = {m.queryIdx: m.trainIdx for m in back}
        good = [m for m, *rest in there if rest and m.distance < 0.8 * rest[0].distance and back.get(m.trainIdx) == m.queryIdx]
        if len(good) < 20:
            continue
        a = np.array([m.queryIdx for m in good])
        b = cameras[i].normalise(np.array([found[i][0][m.trainIdx].pt for m in good]))
        limit = 1.5 / np.sqrt(cameras[0].fx * cameras[i].fx)
        E, mask = cv2.findEssentialMat(tracks[a, 0], b, np.eye(3), cv2.USAC_MAGSAC, 0.9999, limit)
        if E is None or E.shape != (3, 3):
            continue
        ok = mask.ravel() > 0
        tracks[a[ok], i] = b[ok]
    seen = np.isfinite(tracks[..., 0]).sum(1) >= 2
    return tracks[seen], _spread(tracks[seen, 0], 700)


def _spread(points: np.ndarray, limit: int) -> np.ndarray:
    """Indices of at most `limit` points that cover the image evenly."""
    if len(points) <= limit:
        return np.arange(len(points))
    cell = np.floor((points - points.min(0)) / (np.ptp(points, 0) + 1e-9) * 15.999).astype(int)
    order = np.lexsort((np.arange(len(points)), cell[:, 0] * 16 + cell[:, 1]))
    key = (cell[:, 0] * 16 + cell[:, 1])[order]
    rank = np.arange(len(points)) - np.searchsorted(key, key)  # position of a point inside its cell
    return np.sort(order[np.argsort(rank, kind="stable")[:limit]])


def triangulate(R: np.ndarray, t: np.ndarray, tracks: np.ndarray) -> np.ndarray:
    """Linear triangulation of (N, n, 2) ideal coordinates with NaN for views that miss a point."""
    P = np.concatenate([R, t[..., None]], -1)
    rows = np.nan_to_num(tracks[..., None] * P[None, :, 2:3] - P[None, :, :2])
    _, _, V = np.linalg.svd(rows.reshape(len(tracks), -1, 4))
    X = V[:, -1]
    w = np.where(np.abs(X[:, 3:]) < 1e-12, 1e-12, X[:, 3:])
    return X[:, :3] / w


def _skew(v: np.ndarray) -> np.ndarray:
    o = np.zeros(len(v))
    return np.stack([o, -v[:, 2], v[:, 1], v[:, 2], o, -v[:, 0], -v[:, 1], v[:, 0], o], -1).reshape(-1, 3, 3)


class _Problem:
    """Levenberg-Marquardt with the points eliminated (Schur complement)."""

    def __init__(self, F, board_obs, tracks, focal_prior, baseline):
        self.F, self.n = np.asarray(F, float), len(F)
        self.board = board_obs  # camera index, board point, ideal coordinates
        ti, ci = np.nonzero(np.isfinite(tracks[..., 0]))
        self.ti, self.ci, self.xy = ti, ci, tracks[ti, ci]
        self.focal_prior, self.baseline = focal_prior, baseline
        self.free = np.ones(6 * self.n + 1, bool)
        if len(board_obs[0]) == 0:
            self.free[:6] = False  # no board: the first camera is the origin
        self.free[-1] = focal_prior > 0
        self.weights = np.ones(len(ti))

    def _project(self, R, t, a, ci, X):
        Y = np.einsum("nij,nj->ni", R[ci], X)
        p = Y + t[ci]
        s = np.exp(a)
        z = np.maximum(p[:, 2], 1e-6)
        uv = s * p[:, :2] / z[:, None]
        d = np.zeros((len(p), 2, 3))
        d[:, 0, 0] = d[:, 1, 1] = s / z
        d[:, :, 2] = -uv / z[:, None]
        return Y, uv, d

    def residuals(self, R, t, a, X):
        rb = (self._project(R, t, a, self.board[0], self.board[1])[1] - self.board[2]) * self.F[self.board[0], None]
        rf = (self._project(R, t, a, self.ci, X[self.ti])[1] - self.xy) * self.F[self.ci, None]
        return rb, rf

    def extra(self, t, a):
        r = [a / self.focal_prior] if self.focal_prior > 0 else []
        if self.baseline:
            r.append((np.linalg.norm(t[1]) - self.baseline[0]) / self.baseline[1])
        return np.array(r)

    def cost(self, R, t, a, X):
        rb, rf = self.residuals(R, t, a, X)
        e = np.linalg.norm(rf, axis=1) / SIGMA_FEATURE
        huber = np.where(e < 2, e**2, 4 * e - 4)
        b = np.linalg.norm(rb, axis=1) / SIGMA_BOARD
        return huber.sum() + np.where(b < 4, b**2, 8 * b - 16).sum() + (self.extra(t, a) ** 2).sum()

    def system(self, R, t, a, X):
        m = 6 * self.n + 1
        A, g = np.zeros((m, m)), np.zeros(m)
        N = len(X)
        W, V, gp = np.zeros((N, m, 3)), np.zeros((N, 3, 3)), np.zeros((N, 3))
        for kind in ("board", "feature"):
            if kind == "board":
                ci, P, xy = self.board
                sigma, bend = SIGMA_BOARD, 4.0
            else:
                ci, P, xy = self.ci, X[self.ti], self.xy
                sigma, bend = SIGMA_FEATURE, 2.0
            if len(ci) == 0:
                continue
            Y, uv, d = self._project(R, t, a, ci, P)
            scale = self.F[ci] / sigma
            r = (uv - xy) * scale[:, None]
            w = np.minimum(1, bend / np.maximum(np.linalg.norm(r, axis=1), 1e-9))
            d = d * scale[:, None, None]
            J = np.concatenate([-d @ _skew(Y), d, (uv * scale[:, None])[..., None]], -1)  # (k, 2, 7)
            JtJ, Jtr = np.einsum("nki,nkj,n->nij", J, J, w), np.einsum("nki,nk,n->ni", J, r, w)
            index = np.concatenate([6 * ci[:, None] + np.arange(6), np.full((len(ci), 1), m - 1)], 1)
            np.add.at(A, (index[:, :, None], index[:, None, :]), JtJ)
            np.add.at(g, index, Jtr)
            if kind == "feature":
                Jp = d @ R[ci]
                np.add.at(W, (self.ti[:, None], index), np.einsum("nki,nkj,n->nij", J, Jp, w))
                np.add.at(V, self.ti, np.einsum("nki,nkj,n->nij", Jp, Jp, w))
                np.add.at(gp, self.ti, np.einsum("nki,nk,n->ni", Jp, r, w))
        e = self.extra(t, a)
        if self.focal_prior > 0:
            A[-1, -1] += 1 / self.focal_prior**2
            g[-1] += e[0] / self.focal_prior
        if self.baseline:
            j = t[1] / np.linalg.norm(t[1]) / self.baseline[1]
            A[9:12, 9:12] += np.outer(j, j)
            g[9:12] += j * e[-1]
        return A, g, W, V, gp

    def reduced(self, A, g, W, V, gp, damp=0.0):
        V = V + np.eye(3) * ((damp + 1e-9) * np.einsum("nii->n", V)[:, None, None] / 3 + 1e-9)
        Vi = np.linalg.inv(V)
        WV = W @ Vi
        S = A - np.einsum("nik,njk->ij", WV, W)
        b = g - np.einsum("nik,nk->i", WV, gp)
        return S, b, Vi

    def solve(self, R, t, a, X, steps=60):
        damp, cost, f = 1e-3, self.cost(R, t, a, X), self.free
        for _ in range(steps):
            parts = self.system(R, t, a, X)
            improved = False
            for _ in range(8):
                S, b, Vi = self.reduced(*parts, damp)
                S = S[np.ix_(f, f)]
                S[np.diag_indices_from(S)] *= 1 + damp
                step = np.zeros(len(f))
                step[f] = -np.linalg.solve(S, b[f])
                dX = -np.einsum("nij,nj->ni", Vi, parts[4] + np.einsum("nij,i->nj", parts[2], step))
                R2 = np.stack([cv2.Rodrigues(step[6 * i : 6 * i + 3])[0] @ R[i] for i in range(self.n)])
                t2 = t + np.stack([step[6 * i + 3 : 6 * i + 6] for i in range(self.n)])
                new = self.cost(R2, t2, a + step[-1], X + dX)
                if new < cost:
                    done = cost - new < 1e-7 * cost
                    R, t, a, X, cost, damp, improved = R2, t2, a + step[-1], X + dX, new, damp / 5, True
                    break
                damp *= 5
            if not improved or done:
                break
        return R, t, a, X

    def covariance(self, R, t, a, X):
        S, _, _ = self.reduced(*self.system(R, t, a, X))
        f, C = self.free, np.zeros((len(self.free),) * 2)
        C[np.ix_(f, f)] = np.linalg.inv(S[np.ix_(f, f)])
        return C


def solve_poses(
    grays: list[np.ndarray],
    cameras: list[Camera],
    board: Board | None,
    baseline: tuple[float, float] | None = None,
    focal_prior: float = 0.0,
) -> Poses:
    """Poses of all photos.

    The scale comes from the board, or without a board from the measured distance `baseline` =
    (metres, standard deviation) between the first two photos. With `focal_prior` > 0 the focal length may
    move by about that fraction, which covers a phone that focuses again for each photo.
    """
    n, F = len(grays), [(c.fx + c.fy) / 2 for c in cameras]
    if len({id(c) for c in cameras}) > 1:
        focal_prior = 0.0  # one common factor makes no sense for different cameras
    found = [board.detect(g) if board else (np.zeros(0, int), np.zeros((0, 2))) for g in grays]
    counts = [len(i) for i, _ in found]
    clear = np.array([_is_clear(board.corners[i]) if board else False for i, _ in found])
    use_board = bool(clear[0] and clear[1:].any())
    if not use_board and not baseline:
        if board is not None:
            k = 0 if not clear[0] else 1
            raise CaptureError(
                f"The board is not clear in photo {k + 1} ({counts[k]} of {len(board.corners)} corners). It must be fully "
                "visible, flat, sharp and not farther than about 1.5 m."
            )
        raise CaptureError("Without the board, the distance between the two camera positions is needed.")
    tracks, chosen = match_features(grays, cameras)
    links = np.isfinite(tracks[..., 0]).sum(0)
    if links[1:].min(initial=links[0]) < 25:
        k = int(np.argmin(links[1:])) + 1
        raise CaptureError(f"Photo {k + 1} has too little in common with photo 1. Move the camera less, or add patterned things.")

    R, t = np.zeros((n, 3, 3)), np.zeros((n, 3))
    if use_board:
        xn = [c.normalise(p) for c, (_, p) in zip(cameras, found, strict=True)]
        good = np.flatnonzero(clear)
        options = [_planar_poses(board.corners[found[i][0]], xn[i]) for i in good]
        R[good], t[good] = _board_poses(options, tracks[:, good])
        X = triangulate(R[good], t[good], tracks[:, good])
        known = (np.isfinite(tracks[:, good, 0]).sum(1) >= 2) & ((X @ R[0].T + t[0])[:, 2] > 0)
        for i in np.flatnonzero(~clear):
            R[i], t[i] = _resection(X, tracks[:, i], known, F[i], i)
        board_obs = (np.repeat(np.arange(n), counts), np.concatenate([board.corners[i] for i, _ in found]), np.concatenate(xn))
        baseline = None
    else:
        R[0] = np.eye(3)
        for i in range(1, n):
            if i == 1:
                both = np.isfinite(tracks[:, i, 0])
                a, b = tracks[both, 0], tracks[both, 1]
                E, _ = cv2.findEssentialMat(a, b, np.eye(3), cv2.USAC_MAGSAC, 0.9999, 1.0 / F[0])
                _, Ri, ti, _ = cv2.recoverPose(E[:3], a, b, np.eye(3))
                R[1], t[1] = Ri, ti.ravel() / np.linalg.norm(ti) * baseline[0]
                X = triangulate(R[:2], t[:2], tracks[:, :2])
                known = both & (X[:, 2] > 0)
            else:
                R[i], t[i] = _resection(X, tracks[:, i], known, F[i], i)
        board_obs = (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 2)))

    a = 0.0
    use = np.zeros(len(tracks), bool)
    use[chosen] = True
    for limit in (12.0, 3.0, 2.0):  # pixels; the first poses are rough, so the first limit is wide
        X = triangulate(R, t, tracks / np.exp(a))
        err = _errors(R, t, a, X, tracks, F)
        bad = ~(err < limit)
        kept = np.where(bad, np.nan, 0.0)[..., None] + tracks
        ok = use & (np.isfinite(kept[..., 0]).sum(1) >= 2)
        apart = _parallax(R, kept) > MIN_ANGLE
        if ok.sum() >= 20 and (ok & apart).sum() < 20:
            raise CaptureError("The camera did not move between the photos. Move it sideways; turning it is not enough.")
        ok &= apart
        if ok.sum() < 20:
            raise CaptureError("The photos do not fit together. Nothing may move between them, and the focus must stay locked.")
        problem = _Problem(F, board_obs, kept[ok], focal_prior, baseline)
        R, t, a, X = problem.solve(R, t, a, X[ok])
    rb, rf = problem.residuals(R, t, a, X)
    chi = np.sqrt(np.mean(np.minimum(np.linalg.norm(rf, axis=1) / SIGMA_FEATURE, 3) ** 2) / 2)
    if use_board:
        chi = max(chi, np.sqrt(np.mean((rb / SIGMA_BOARD) ** 2)))
        if np.sqrt(np.mean(rb**2) * 2) > 1.5:
            raise CaptureError("The board does not fit the photos: it bends, it moved, or the focus changed.")
    cov = problem.covariance(R, t, a, X) * max(1.0, chi) ** 2
    rms = float(np.sqrt(np.mean((rf**2).sum(1))))
    return Poses(R, t, float(np.exp(a)), cov, X, rms, len(X), "board" if use_board else "ruler")


def _is_clear(corners: np.ndarray) -> bool:
    """Enough corners, and not all of them in one line, as when something hides most of the board."""
    if len(corners) < 8:
        return False
    s = np.linalg.svd(corners[:, :2] - corners[:, :2].mean(0), compute_uv=False)
    return bool(s[1] > 0.2 * s[0])


def _resection(X, seen, known, focal, i) -> tuple[np.ndarray, np.ndarray]:
    """Pose of one photo from scene points that the other photos already located."""
    use = known & np.isfinite(seen[:, 0])
    ok = use.sum() >= 12
    if ok:
        K = np.diag([1000.0, 1000.0, 1.0])
        ok, r, tv, _ = cv2.solvePnPRansac(X[use], 1000 * seen[use], K, None, reprojectionError=3000 / focal)
    if not ok:
        raise CaptureError(f"Photo {i + 1} has too little in common with the others.")
    return cv2.Rodrigues(r)[0], tv.ravel()


def _planar_poses(corners: np.ndarray, xn: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """A small flat board can be explained by two tilts. Both are returned."""
    K = np.diag([1000.0, 1000.0, 1.0])  # OpenCV works badly with coordinates much smaller than 1
    out = []
    _, rs, ts, _ = cv2.solvePnPGeneric(corners, 1000 * xn, K, None, flags=cv2.SOLVEPNP_IPPE)
    for r, t in zip(rs, ts, strict=True):
        r2, t2 = cv2.solvePnPRefineLM(corners, 1000 * xn, K, None, r.copy(), t.copy())
        if not (np.isfinite(r2).all() and np.isfinite(t2).all()):
            r2, t2 = r, t
        if np.isfinite(r2).all() and np.isfinite(t2).all() and t2[2] > 0:
            out.append((cv2.Rodrigues(r2)[0], t2.ravel()))
    if not out:
        raise CaptureError("The position of the board could not be found. Turn it a little and try again.")
    return out


def _board_poses(options: list, tracks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose the tilt in every photo that agrees best with the features of the whole scene."""
    best = None
    for Ra, ta in options[0]:
        total, chosen = 0.0, [(Ra, ta)]
        for i, option in enumerate(options[1:], 1):
            both = np.isfinite(tracks[:, i, 0])
            a = np.column_stack([tracks[both, 0], np.ones(both.sum())])
            b = np.column_stack([tracks[both, i], np.ones(both.sum())])
            costs = []
            for Rb, tb in option:
                R = Rb @ Ra.T
                E = _skew((tb - R @ ta)[None])[0] @ R
                line = a @ E.T
                costs.append(float(np.median(np.abs((b * line).sum(1)) / np.linalg.norm(line[:, :2], axis=1))))
            k = int(np.argmin(costs))
            total += costs[k]
            chosen.append(option[k])
        if best is None or total < best[0]:
            best = (total, chosen)
    return np.stack([r for r, _ in best[1]]), np.stack([t for _, t in best[1]])


def _parallax(R: np.ndarray, tracks: np.ndarray) -> np.ndarray:
    """Largest angle in degrees between the first ray to each point and the other rays."""
    rays = np.concatenate([tracks, np.ones_like(tracks[..., :1])], -1)
    rays = np.einsum("cji,ncj->nci", R, rays)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    angle = np.linalg.norm(np.cross(rays[:, 1:], rays[:, :1]), axis=-1)
    return np.degrees(np.nan_to_num(angle)).max(1)


def _errors(R, t, a, X, tracks, F) -> np.ndarray:
    p = np.einsum("cij,nj->nci", R, X) + t
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.linalg.norm(np.exp(a) * p[..., :2] / p[..., 2:] - tracks, axis=-1) * np.asarray(F)
    return np.where(p[..., 2] > 0, e, np.nan)
