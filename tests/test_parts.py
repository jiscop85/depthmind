import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from depthmind import images
from depthmind.board import Board
from depthmind.cli import main
from depthmind.cloud import ply
from depthmind.depth import fuse, match_pair
from depthmind.errors import CaptureError
from depthmind.report import markdown, summarise
from depthmind.session import COLUMNS, Calibration, Session

from .conftest import SMALL, jpeg


def with_exif(data: bytes, orientation: int) -> bytes:
    """JPEG with an orientation tag and, like a phone photo, a position."""
    ifd = struct.pack("<H", 1) + struct.pack("<HHIHH", 0x0112, 3, 1, orientation, 0) + struct.pack("<I", 0)
    body = b"Exif\0\0" + b"II*\0" + struct.pack("<I", 8) + ifd + b"GPS 35.7 N 51.4 E"
    return data[:2] + b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body + data[2:]


def test_photo_is_turned_reduced_and_stripped(tmp_path):
    img = np.zeros((1200, 2400, 3), np.uint8)
    img[:100] = 255  # bright strip at the top of the stored pixels
    raw = with_exif(jpeg(img), 3)
    p = images.decode(raw)
    assert p.size == (1600, 800) and p.orientation == 3
    assert p.bgr[-20:].mean() > 240 and p.bgr[:20].mean() < 5
    images.save(tmp_path / "نمونه.jpg", p.bgr)
    saved = (tmp_path / "نمونه.jpg").read_bytes()
    assert b"GPS" in raw and b"GPS" not in saved and b"Exif" not in saved
    with pytest.raises(CaptureError):
        images.decode(b"not a photo")


def test_board_pdf_has_real_size(tmp_path):
    pdf = Board().pdf()
    assert pdf.startswith(b"%PDF") and pdf.count(b" re") > 100
    _, _, w, h = (float(v) for v in pdf.split(b"0 g\n")[1].split(b" re")[0].split())
    assert w == pytest.approx(35 * 72 / 25.4, abs=1e-3) and h == pytest.approx(w, abs=1e-3)
    start = int(pdf.split(b"startxref\n")[1].split()[0])
    assert pdf[start : start + 4] == b"xref"
    assert b"/MediaBox [0 0 612.000 792.000]" in Board().pdf("letter")
    with pytest.raises(ValueError):
        Board(square=0.05).pdf()


def test_board_image_and_model_agree():
    b = Board()
    ids, points = b.detect(cv2.copyMakeBorder(b.image(60), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255))
    assert len(ids) == 24
    assert np.abs((points - 39.5) / 60 - b.corners[ids][:, :2] / b.square).max() < 0.02


def test_matching_is_exact_below_one_pixel():
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.normal(128, 60, (240, 700)).astype(np.float32), (0, 0), 1.5) * 1.0
    base = 128 + (base - 128) * 4
    left = base[:, 100:600]
    right = cv2.warpAffine(base, np.float32([[1, 0, -100 - 30.4], [0, 1, 0]]), (500, 240), flags=cv2.INTER_CUBIC)
    left, right = (np.clip(a, 0, 255).astype(np.uint8) for a in (left, right))
    d, _ = match_pair(left, right, 0, 64)
    inner = d[20:-20, 80:-20]
    assert np.isfinite(inner).mean() > 0.95 and abs(np.nanmedian(inner) - 30.4) < 0.03 and np.nanstd(inner) < 0.2
    noise = [rng.normal(128, 2, (240, 500)).clip(0, 255).astype(np.uint8) for _ in range(2)]
    assert np.isfinite(match_pair(*noise, 0, 64)[0]).mean() < 0.02


def test_fusion_rejects_contradictions():
    inv, sig = np.full((3, 40, 40), 0.5), np.full((3, 40, 40), 0.005)
    inv[2] = 0.8  # one wrong pair is outvoted
    z, s, n = fuse(inv, sig)
    assert np.allclose(z, 2, atol=1e-5) and (n == 2).all() and (s < 0.02).all()
    z, _, _ = fuse(inv[1:], sig[1:])  # one against one: nobody knows
    assert np.isnan(z).all()


def test_ply_can_be_read_back():
    p, c = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32), np.arange(15, dtype=np.uint8).reshape(5, 3)
    head, body = ply(p, c).split(b"end_header\n")
    assert b"element vertex 5" in head and len(body) == 5 * 15
    assert np.frombuffer(body[:12], "<f4").tolist() == p[0].tolist() and list(body[12:15]) == [0, 1, 2]


def row(**k):
    return {**dict.fromkeys(COLUMNS), "kind": "length", "truth_m": 1.0, "stereo_m": 1.01, "stereo_sigma_m": 0.01, **k}


def test_report_compares_on_the_same_points_only():
    rows = [row(ai_raw_m=1.2, ai_board_m=1.05), row(stereo_m=2.0)]  # the second one has no AI value
    table = {s["key"]: s for s in summarise(rows)}
    assert table["stereo_m"]["n"] == table["ai_raw_m"]["n"] == 1
    assert table["stereo_m"]["mean_abs_pct"] == pytest.approx(1) and table["ai_raw_m"]["bias_pct"] == pytest.approx(20)
    assert "AI, one photo" in markdown(rows) and "No measurements" in markdown([])


def test_guided_calibration(calibration_photos, board):
    c = Calibration()
    first = images.Photo(calibration_photos[0])
    assert c.add(first, board, live=True)["hint"] == "still"  # a single live frame does not prove a steady hand
    assert c.add(first, board, live=True)["accepted"]
    assert c.add(first, board, live=True)["hint"] == "move"
    assert c.add(images.Photo(np.full((540, 960, 3), 90, np.uint8)), board, live=True)["hint"] == "board"
    blurred = images.Photo(cv2.GaussianBlur(calibration_photos[1], (0, 0), 6))
    assert not c.add(blurred, board, live=False)["accepted"]
    for p in calibration_photos[1:]:
        c.add(images.Photo(p), board, live=False)
    assert c.ready and {"left", "right", "up", "down"} <= c.goals


def test_session_from_calibration_to_table(tmp_path, calibration_photos, triple):
    s = Session(tmp_path / "data")
    with pytest.raises(CaptureError, match="Calibrate"):
        s.add_photo(triple.photos[0])
    for p in calibration_photos:
        s.calibration.add(images.Photo(p), s.board, live=False)
    assert s.calibrate().verdict()[0] == "good"
    notes = [s.add_photo(p) for p in triple.photos]
    assert notes[0]["step_cm"] is None and notes[1]["step_cm"] == pytest.approx(9.0, abs=1.5)
    with pytest.raises(CaptureError, match="Calculate"):
        s.measure([(300, 300)])
    s.solve()
    z = triple.truth()
    x, y = 480, 60
    true = float(z[y, x]) * float(np.linalg.norm(s.map.ray(x, y)))
    m = s.record([(x, y)], true)
    assert m["value"] == pytest.approx(true, rel=0.02)
    stored = Session(tmp_path / "data")  # everything survives a restart
    assert stored.camera() is not None and len(stored.measurements()) == 1
    stored.forget(0)
    assert stored.measurements() == []
    with pytest.raises(CaptureError):
        stored.forget(0)
    for bad in (0, -1, 1000, float("nan")):
        with pytest.raises(CaptureError):
            s.record([(x, y)], bad)

    out = s.export_sample(tmp_path / "samples/mine", "My desk")  # a capture can be repeated by others
    with pytest.raises(CaptureError, match="exists already"):  # and never overwrites another one
        s.export_sample(out, "My desk")
    again = Session(tmp_path / "other")
    again.open_sample(out)
    assert np.nanmedian(np.abs(again.map.depth / s.map.depth - 1)) < 0.005


def test_own_photos_never_mix_with_a_sample(tmp_path, triple):
    s = Session(tmp_path)
    triple.camera.save(s.camera_file())
    s.open_sample(Path(__file__).parent.parent / "samples/simulated_desk")
    with pytest.raises(CaptureError, match="already calculated"):
        s.solve()
    s.add_photo(triple.photos[0])
    assert len(s.photos) == 1 and s.sample is None and s.map is None


def test_the_camera_is_still_known_after_a_restart(tmp_path, triple):
    s = Session(tmp_path)
    s.choose("integrated_webcam")
    triple.camera.save(s.camera_file())
    assert Session(tmp_path).camera() is not None


def test_new_board_size_discards_the_old_result(tmp_path, triple):
    s = Session(tmp_path)
    triple.camera.save(s.camera_file())
    for p in triple.photos:
        s.add_photo(p)
    before = s.solve().depth
    s.set_line(98)
    assert s.map is None
    assert np.nanmedian(s.solve().depth / before) == pytest.approx(0.98, abs=0.002)


def test_forget_survives_line_breaks_in_a_note(tmp_path, triple):
    s = Session(tmp_path)
    triple.camera.save(s.camera_file())
    for p in triple.photos:
        s.add_photo(p)
    s.solve()
    s.record([(480, 60)], 2.0, "first\nline")
    s.record([(480, 60)], 3.0)
    s.forget(0)
    assert [r["truth_m"] for r in s.measurements()] == [3.0]


def test_printed_size_changes_the_scale(tmp_path):
    s = Session(tmp_path)
    s.set_line(97)
    assert s.board.square == pytest.approx(0.03395) and Session(tmp_path).line_mm == 97
    with pytest.raises(CaptureError):
        s.set_line(3)


def test_command_line(tmp_path, calibration_photos, pair, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i, p in enumerate(calibration_photos):
        images.save(f"cal/{i:02d}.jpg", p)
    for i, p in enumerate(pair.photos):
        images.save(f"s{i}.png", p.bgr)
    assert main(["board"]) == 0 and (tmp_path / "board.pdf").stat().st_size > 5000
    assert main(["calibrate", *map(str, sorted((tmp_path / "cal").iterdir())), "-o", "cam.json"]) == 0
    assert main(["depth", "s0.png", "s1.png", "-c", "cam.json", "-o", "out"]) == 0
    mm = cv2.imread("out_depth.png", cv2.IMREAD_UNCHANGED)
    truth = pair.truth()
    ok = (mm > 0) & np.isfinite(truth)
    assert mm.dtype == np.uint16 and np.median(np.abs(mm[ok] / 1000 / truth[ok] - 1)) < 0.01
    assert json.loads((tmp_path / "out.json").read_text())["photos"] == 2
    assert main(["depth", "s0.png", "missing.png", "-c", "cam.json"]) == 1
    assert "Error" in capsys.readouterr().err


def test_camera_files_cannot_leave_the_folder(tmp_path):
    s = Session(tmp_path)
    for name in ("../evil", "a/b", "", "A", "x" * 40):
        with pytest.raises(CaptureError):
            s.choose(name)
    assert SMALL.fov == pytest.approx(63.2, abs=0.1)
