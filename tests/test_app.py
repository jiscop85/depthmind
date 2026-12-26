import http.client
import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from depthmind.app.server import App

from .conftest import jpeg

ROOT = Path(__file__).parent.parent


@pytest.fixture
def app(tmp_path):
    a = App(tmp_path / "data", 0, ROOT / "samples")
    threading.Thread(target=a.server.serve_forever, daemon=True).start()
    yield a
    a.close()


def call(port, method, path, body=None, headers=None, host="localhost"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    if body is not None and not isinstance(body, bytes):
        body = json.dumps(body).encode()
    c.request(method, path, body, {"Host": f"{host}:{port}", **(headers or {})})
    r = c.getresponse()
    data = r.read()
    kind = r.getheader("Content-Type") or ""
    return r.status, json.loads(data) if "json" in kind else data


def port_of(a):
    return a.server.server_address[1]


def test_pages(app):
    p = port_of(app)
    for path in (
        "/",
        "/static/app.js",
        "/static/text.js",
        "/static/cloud.js",
        "/static/style.css",
        "/static/vazirmatn.woff2",
        "/board.pdf",
        "/board.png",
    ):
        status, data = call(p, "GET", path)
        assert status == 200 and len(data) > 100, path
    for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/static/server.py", "/img/scene.jpg", "/nothing"):
        assert call(p, "GET", path)[0] == 404, path


def test_only_this_computer_and_this_page(app):
    p = port_of(app)
    assert app.server.server_address[0] == "127.0.0.1"
    assert call(p, "GET", "/api/state", host="evil.example")[0] == 403
    assert call(p, "POST", "/api/scene/clear", {}, {"Origin": "https://evil.example"})[0] == 403
    assert call(p, "POST", "/api/scene/clear", {}, {"Origin": f"http://localhost:{p}"})[0] == 200


def test_errors_are_explained(app):
    p = port_of(app)
    status, d = call(p, "POST", "/api/scene/solve", {})
    assert status == 422 and "Calibrate" in d["error"]
    status, d = call(p, "POST", "/api/photo", b"garbage")
    assert status == 422 and "photo" in d["error"]
    assert call(p, "POST", "/api/sample", {"name": "../../etc"})[0] == 422


def test_sample_measure_and_store(app):
    p = port_of(app)
    status, s = call(p, "POST", "/api/sample", {"name": "simulated_desk"})
    assert status == 200 and s["map"]["photos"] == 4 and s["map"]["coverage"] > 0.7
    truth = json.loads((ROOT / "samples/simulated_desk/truth.json").read_text())
    K, seen = app.session.map.K, 0
    for name, (a, b) in zip(truth["names"], truth["points"], strict=True):
        px = [(K @ np.array(X))[:2] / X[2] for X in (a, b)]
        if min(map(min, px)) < 10 or max(q[0] for q in px) > 1270 or max(q[1] for q in px) > 710:
            continue
        status, m = call(p, "POST", "/api/measure", {"points": [list(q) for q in px]})
        if status == 200:
            seen += 1
            assert abs(m["value"] - np.linalg.norm(np.subtract(a, b))) < 0.006, name
    assert seen >= 4
    assert call(p, "POST", "/api/record", {"points": [[640, 100]], "truth_cm": 270})[0] == 200
    status, d = call(p, "GET", "/api/measurements")
    assert len(d["rows"]) == 1 and d["distance"][0]["n"] == 1
    assert call(p, "POST", "/api/forget", {"index": 0})[0] == 200
    for path, size in (("/img/scene.jpg", 1e4), ("/img/depth.png", 1e4), ("/cloud.bin", 1e6), ("/cloud.ply", 1e6)):
        status, data = call(p, "GET", path)
        assert status == 200 and len(data) > size
    status, d = call(p, "POST", "/api/export", {"name": "copy"})
    assert status == 422  # a sample is not the user's own capture


def test_phone_reaches_the_upload_only(app, calibration_photos):
    link = call(port_of(app), "POST", "/api/phone", {})[1]
    port, token = app.phone_server.server_address[1], app.token
    assert link["url"].endswith(f"/{token}/") and len(link["qr"]) >= 21
    for path in ("/", "/wrong/", f"/{token[:-1]}/", "/api/state", "/board.pdf"):
        assert call(port, "GET", path)[0] in (403, 404), path
    assert call(port, "GET", f"/{token}/api/state")[0] == 404
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.sock = __import__("socket").create_connection(("127.0.0.1", port))
    c.sock.sendall(b"GET /\xff\xfe/ HTTP/1.1\r\nHost: x\r\n\r\n")
    assert b"403" in c.sock.recv(100)
    c.close()
    assert call(port, "GET", f"/{token}/app.js")[0] == 404
    assert call(port, "GET", f"/{token}/")[0] == 200 and call(port, "GET", f"/{token}/text.js")[0] == 200
    photo = jpeg(calibration_photos[0])
    assert call(port, "POST", "/wrong/photo", photo)[0] == 403
    assert call(port, "POST", f"/{token}/photo", photo)[0] == 422  # the computer expects another camera
    call(port_of(app), "POST", "/api/camera", {"name": "phone"})
    call(port_of(app), "POST", "/api/mode", {"mode": "measure"})
    assert call(port, "POST", f"/{token}/photo", photo)[0] == 422  # a late photo must not destroy a result
    call(port_of(app), "POST", "/api/mode", {"mode": "calibrate"})
    status, d = call(port, "POST", f"/{token}/photo", photo)
    assert status == 200 and d["look"]["accepted"] and d["calibration"]["count"] == 1


def test_too_large_upload_is_refused(app):
    c = http.client.HTTPConnection("127.0.0.1", port_of(app), timeout=10)
    c.putrequest("POST", "/api/photo", skip_host=True)
    c.putheader("Host", f"localhost:{port_of(app)}")
    c.putheader("Content-Length", str(10**9))
    c.endheaders()
    assert c.getresponse().status == 422


def test_live_mode_uses_the_board_for_scale(app, triple, monkeypatch):
    """The network is replaced by one that sees the right shape with a wrong scale."""
    s, truth = app.session, triple.truth()
    triple.camera.save(s.camera_file())

    class Fake:
        device = "test"

        def __call__(self, bgr, side, focal=None):
            import cv2

            return cv2.resize(np.nan_to_num(truth, nan=3).astype(np.float32) * 1.7, bgr.shape[1::-1])

    s.mono = Fake()
    out = s.live(triple.photos[0], 280)
    assert out["metric"] and out["board"]
    assert np.nanmedian(np.abs(out["depth"] / truth - 1)) < 0.03
    blank = type(triple.photos[0])(np.full_like(triple.photos[0].bgr, 100))
    later = s.live(blank, 280)
    assert later["metric"] and not later["board"] and later["scale_age_s"] < 5
    assert not s.live(blank, 518)["metric"]  # another input size has another scale; the old one would be wrong


def test_model_download_is_checked(tmp_path, monkeypatch):
    from depthmind import mono

    fake = tmp_path / "server.onnx"
    fake.write_bytes(b"not the model")
    monkeypatch.setenv("DEPTHMIND_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(mono, "URL", fake.as_uri())
    with pytest.raises(OSError, match="damaged"):
        mono.download()
    assert not list((tmp_path / "cache").iterdir())


def test_texts_exist_in_both_languages():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    import re
    import subprocess

    static = ROOT / "depthmind/app/static"
    code = "global.navigator={language:'en'};global.localStorage={getItem(){return null}};" + (static / "text.js").read_text(
        encoding="utf-8"
    )
    code += ";console.log(JSON.stringify([Object.keys(TEXT.en),Object.keys(TEXT.fa)]))"
    en, fa = json.loads(subprocess.run([node, "-e", code], capture_output=True, check=True, text=True, encoding="utf-8").stdout)
    assert sorted(en) == sorted(fa)
    used = set(re.findall(r'data-t="(\w+)"', "".join((static / f).read_text(encoding="utf-8") for f in ("index.html", "phone.html"))))
    used |= set(re.findall(r'\bT\("(\w+)"[,)]', (static / "app.js").read_text(encoding="utf-8")))
    assert used <= set(en)
