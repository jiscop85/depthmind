import cv2
import numpy as np
import pytest

from depthmind import measure, synth
from depthmind.camera import Camera, calibrate, fit_views
from depthmind.depth import reconstruct
from depthmind.errors import CaptureError
from depthmind.images import Photo

from .conftest import SMALL, looking, shoot


def relative_error(dm, truth):
    ok = np.isfinite(dm.depth) & np.isfinite(truth)
    return np.abs(dm.depth[ok] / truth[ok] - 1), ok.mean()


def inside(dm, truth, sigmas=2):
    """Share of the points whose error is within the stated uncertainty. How large the error is depends on the noise
    of the photos, and the noise pattern matters differently on every platform. The uncertainty has to follow."""
    ok = [(x, y) for y in range(60, 520, 40) for x in range(80, 920, 60) if np.isfinite(dm.depth[y, x]) and np.isfinite(truth[y, x])]
    found = [(measure.point(dm, x, y), truth[y, x]) for x, y in ok]
    return np.mean([abs(p.depth - t) < sigmas * p.sigma for p, t in found])


def test_renderer_agrees_with_projection(board):
    scene = synth.desk(1, board)
    R, t = looking((0.02, 0, 0))[0]
    img = scene.photograph(SMALL, R, t, np.random.default_rng(0), noise_level=0)
    ids, seen = board.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    X = (board.corners[ids] @ scene.board_pose[0].T + scene.board_pose[1]) @ R.T + t
    expected = cv2.projectPoints(X, np.zeros(3), np.zeros(3), SMALL.K, np.array(SMALL.dist))[0][:, 0]
    assert len(ids) >= 20
    assert np.linalg.norm(seen - expected, axis=1).max() < 0.15


def test_normalise_inverts_opencv_distortion():
    xy = np.random.default_rng(0).uniform([-0.6, -0.35], [0.6, 0.35], (200, 2))
    px = cv2.projectPoints(np.column_stack([xy, np.ones(200)]), np.zeros(3), np.zeros(3), SMALL.K, np.array(SMALL.dist))[0]
    assert np.abs(SMALL.normalise(px) - xy).max() < 1e-9


def test_calibration_finds_the_camera(calibration_photos, board, tmp_path):
    cam = calibrate([Photo(p) for p in calibration_photos], board)
    assert cam.fx == pytest.approx(SMALL.fx, rel=0.003)
    assert abs(cam.cx - SMALL.cx) < 2 and abs(cam.cy - SMALL.cy) < 2
    assert cam.held_out < 0.3 and cam.verdict()[0] == "good"
    cam.save(tmp_path / "c.json")
    assert Camera.load(tmp_path / "c.json") == cam


def test_calibration_drops_a_photo_that_does_not_fit(calibration_photos, board):
    views = [(board.corners[i], p) for i, p in (board.detect(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)) for p in calibration_photos)]
    views[3] = (views[3][0], views[3][1] + np.random.default_rng(0).normal(0, 4, views[3][1].shape))
    cam = fit_views(views, SMALL.size)
    assert cam.views == len(views) - 1 and cam.fx == pytest.approx(SMALL.fx, rel=0.004)


def test_flat_photos_only_are_not_called_good(board):
    """Without tilt, focal length and distance cannot be separated. The verdict has to say so."""
    rng, views = np.random.default_rng(1), []  # here the focal length comes out 60 % wrong with a tiny residual
    for k in range(10):
        t = np.array([rng.uniform(-0.2, 0.05), rng.uniform(-0.2, 0), 0.6 + 0.01 * k])
        px = cv2.projectPoints(board.corners, rng.normal(0, 0.01, 3), t, SMALL.K, np.array(SMALL.dist))[0][:, 0]
        views.append((board.corners, px + rng.normal(0, 0.1, px.shape)))
    cam = fit_views(views, SMALL.size)
    assert abs(cam.fx / SMALL.fx - 1) > 0.1 and cam.rms < 0.2
    assert cam.verdict()[0] == "bad"


def test_two_photos(pair, board):
    dm = reconstruct(pair.photos, SMALL, board)
    err, share = relative_error(dm, pair.truth())
    assert np.median(err) < 0.02 and np.percentile(err, 90) < 0.04 and share > 0.6
    assert inside(dm, pair.truth()) > 0.75 and inside(dm, pair.truth(), 3) > 0.9
    assert dm.poses.baseline(0, 1) == pytest.approx(np.linalg.norm([0.09, 0.005, 0.004]), rel=0.02)


def test_third_photo_measures_more(pair, triple, board):
    two, three = reconstruct(pair.photos, SMALL, board), reconstruct(triple.photos, SMALL, board)
    assert three.coverage > two.coverage + 0.02
    assert np.median(relative_error(three, triple.truth())[0]) < 0.005


@pytest.mark.parametrize("step", [(-0.09, 0, 0), (0, -0.09, 0), (0.06, 0.06, 0.01)], ids=["left", "up", "diagonal"])
def test_any_sideways_direction_works(step, board):
    s = shoot(looking((0, 0, 0), step))
    dm = reconstruct(s.photos, SMALL, board)
    err, share = relative_error(dm, s.truth())
    assert np.median(err) < 0.03 and share > 0.5
    assert inside(dm, s.truth(), 3) > 0.9


def test_ruler_instead_of_board(triple):
    B = float(np.linalg.norm([0.09, 0.005, 0.004]))
    dm = reconstruct(triple.photos, SMALL, None, (B, 1e-4))
    assert dm.poses.scale_from == "ruler"
    assert np.median(relative_error(dm, triple.truth())[0]) < 0.008


def test_changed_focus_goes_into_the_uncertainty(board):
    """A phone may focus again. The correction must point the right way, and the stated error must cover the rest."""
    moved = Camera(SMALL.size, SMALL.fx * 1.015, SMALL.fy * 1.015, SMALL.cx, SMALL.cy, SMALL.dist)
    s = shoot(looking((0, 0, 0), (0.09, 0, 0), (-0.09, 0, 0)), seed=5, camera=moved)
    truth = s.truth(moved.K)
    plain = reconstruct(s.photos, SMALL, board)
    dm = reconstruct(s.photos, SMALL, board, focal_prior=0.01)
    assert np.median(relative_error(dm, truth)[0]) < np.median(relative_error(plain, truth)[0])
    assert abs(dm.poses.focal_scale - 1.015) < 2.5 * np.sqrt(dm.poses.cov[-1, -1])
    x, y = 480, 60  # on the wall
    a, b = measure.point(plain, x, y), measure.point(dm, x, y)
    assert abs(a.depth - truth[y, x]) > 2 * a.sigma and abs(b.depth - truth[y, x]) < 2 * b.sigma


def test_hidden_board_in_one_photo_is_no_problem(triple, board):
    photos = [Photo(p.bgr.copy()) for p in triple.photos]
    _, corners = board.detect(photos[2].gray)
    x0, y0 = corners.min(0).astype(int) - 40
    x1, y1 = corners.max(0).astype(int) + 40
    photos[2].bgr[max(y0, 0) : y1, max(x0, 0) : x1] = 90
    assert np.median(relative_error(reconstruct(photos, SMALL, board), triple.truth())[0]) < 0.006


def test_smooth_wall_is_left_empty_and_not_invented(board):
    def paint(scene):
        scene.quads[1].texture = np.full((60, 60, 3), 150, np.float32)

    s = shoot(looking((0, 0, 0), (0.09, 0, 0), (-0.09, 0, 0)), change=paint)
    truth = s.truth()
    dm = reconstruct(s.photos, SMALL, board)
    wall = truth > scene_wall(s) - 0.05
    assert np.isfinite(dm.depth[wall]).mean() < 0.2
    err, _ = relative_error(dm, truth)
    assert (err > 0.1).mean() < 0.02


def scene_wall(s):
    return float(s.scene.quads[1].corner[2])


def test_uncertainty_is_honest(triple, board):
    """About 95 % of the true values must lie within two standard deviations."""
    dm, truth, rng = reconstruct(triple.photos, SMALL, board), triple.truth(), np.random.default_rng(0)
    points, lengths, last = [], [], None
    from depthmind.experiments import _probe_points

    for x, y, z in _probe_points(truth, rng, 150):
        try:
            p = measure.point(dm, x, y)
        except CaptureError:
            continue
        points.append(abs(p.depth - z) < 2 * p.sigma)
        if last:
            m = measure.length(dm, last[:2], (x, y))
            lengths.append(abs(m.metres - np.linalg.norm(dm.ray(*last[:2]) * last[2] - dm.ray(x, y) * z)) < 2 * m.sigma)
        last = (x, y, z)
    assert len(points) > 100 and np.mean(points) > 0.88 and np.mean(lengths) > 0.88


@pytest.mark.parametrize(
    ("eyes", "part"),
    [
        (((0, 0, 0), (0, 0, 0)), "did not move"),
        (((0, 0, 0), (0.012, 0, 0)), "too little"),
        (((0, 0, 0), (0, 0, 0.15)), "sideways"),
    ],
    ids=["same place", "tiny step", "forward"],
)
def test_bad_captures_are_refused_with_a_reason(eyes, part, board):
    with pytest.raises(CaptureError, match=part):
        reconstruct(shoot(looking(*eyes)).photos, SMALL, board)


def test_something_moved_or_no_board(pair, board):
    with pytest.raises(CaptureError, match="At least two"):
        reconstruct(pair.photos[:1], SMALL, board)
    with pytest.raises(CaptureError, match="distance between"):
        reconstruct(pair.photos, SMALL, None)
    other = shoot(looking((0.05, 0, 0)), seed=8).photos[0]
    with pytest.raises(CaptureError, match="different scenes|in common"):
        reconstruct([pair.photos[0], other], SMALL, board)

    def push(scene):
        for q in scene.quads[-2:]:
            q.corner = q.corner + [0, 0.03, 0]  # along the baseline, two photos could not reveal it

    moved_board = shoot(looking((0.09, 0.005, 0.004)), change=push).photos[0]
    with pytest.raises(CaptureError, match="moved|fit together"):
        reconstruct([pair.photos[0], moved_board], SMALL, board)
    empty = [Photo(np.full((540, 960, 3), 120, np.uint8))] * 2
    with pytest.raises(CaptureError):
        reconstruct(empty, SMALL, board)
    with pytest.raises(CaptureError, match="calibrated at"):
        reconstruct([Photo(p.bgr[:, :700]) for p in pair.photos], SMALL, board)
