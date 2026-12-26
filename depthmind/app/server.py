"""Local web app. The standard library is enough; nothing leaves the computer.

The app itself answers only on this computer. When the user connects a phone, a second and much smaller server
starts on the local network. It knows two things: a page with one button, and how to receive a photo. Its address
contains a random token.
"""

from __future__ import annotations

import json
import re
import secrets
import socket
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from .. import __version__
from ..cloud import ply
from ..errors import CaptureError
from ..images import decode
from ..report import markdown, summarise
from ..session import Session

STATIC = Path(__file__).parent / "static"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
}
MAX_BODY = 40 * 2**20


def colour(depth: np.ndarray, near: float, far: float, alpha: bool = True) -> np.ndarray:
    """Near is warm, far is cool. 1/z gives near things, which matter most, the larger part of the scale."""
    v = (1 / np.clip(np.nan_to_num(depth, nan=far), near, far) - 1 / far) / (1 / near - 1 / far)
    img = cv2.applyColorMap((20 + 225 * v).astype(np.uint8), cv2.COLORMAP_TURBO)
    if alpha:
        img = np.dstack([img, np.isfinite(depth).astype(np.uint8) * 255])
    return img


def span(depth: np.ndarray) -> tuple[float, float]:
    ok = depth[np.isfinite(depth)]
    if len(ok) == 0:
        return 0.5, 3.0
    near, far = np.percentile(ok, [1, 99])
    return float(max(near, 0.05)), float(max(far, near * 1.05))


def png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()


def jpg(img: np.ndarray, quality: int = 88) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "depthmind", ""
    protocol_version = "HTTP/1.1"
    timeout = 60
    app: App

    def log_message(self, *args) -> None:
        pass

    def reply(self, body: bytes, kind: str = "application/json", status: int = 200, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if kind.startswith("text/html"):
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'none'",
            )
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, data, status: int = 200) -> None:
        self.reply(json.dumps(data, ensure_ascii=False, default=_plain).encode(), status=status)

    def body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= MAX_BODY:
            self.close_connection = True
            raise CaptureError("This file is too large (limit 40 MB).")
        return self.rfile.read(n)

    def static(self, name: str) -> None:
        path = STATIC / name
        if "/" in name or not path.is_file() or path.suffix not in TYPES:
            self.json({"error": "not found"}, 404)
        else:
            self.reply(path.read_bytes(), TYPES[path.suffix])

    def answer(self, action) -> None:
        try:
            action()
        except CaptureError as e:
            self.json({"error": str(e)}, 422)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as e:  # the page must show a reason, never hang
            traceback.print_exc()
            self.json({"error": f"Internal error: {type(e).__name__}: {e}"}, 500)


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v).__name__)


class AppHandler(Handler):
    def allowed(self) -> bool:
        """Only this computer, and only pages that this server delivered (no other website, no DNS tricks)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and (not origin or urlsplit(origin).netloc == self.headers.get("Host"))

    def do_GET(self) -> None:
        self.answer(self._get)

    def do_POST(self) -> None:
        self.answer(self._post)

    def _get(self) -> None:
        if not self.allowed():
            return self.json({"error": "forbidden"}, 403)
        url, app = urlsplit(self.path), self.app
        s = app.session
        if url.path == "/":
            return self.static("index.html")
        if url.path.startswith("/static/"):
            return self.static(url.path[8:])
        if url.path == "/board.pdf":
            paper = "letter" if "letter" in url.query else "a4"
            return self.reply(type(s.board)().pdf(paper), "application/pdf")
        if url.path == "/board.png":
            return self.reply(png(s.board.image(160)), "image/png")
        if url.path == "/api/state":
            return self.json(app.state())
        if url.path == "/api/measurements":
            rows = s.measurements()
            return self.json(
                {"rows": rows, "distance": summarise(rows, "distance"), "length": summarise(rows, "length"), "markdown": markdown(rows)}
            )
        if url.path == "/api/measurements.csv":
            path = s.folder / "measurements.csv"
            return self.reply(
                path.read_bytes() if path.exists() else b"",
                "text/csv; charset=utf-8",
                extra={"Content-Disposition": "attachment; filename=measurements.csv"},
            )
        if m := re.fullmatch(r"/img/photo/(\d)", url.path):
            photos = s.photos
            k = int(m[1])
            if k < len(photos):
                img = photos[k].bgr
                return self.reply(jpg(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)), "image/jpeg")
        dm = s.map
        if dm is not None:
            if url.path == "/img/scene.jpg":
                return self.reply(jpg(dm.image, 92), "image/jpeg")
            if url.path == "/img/depth.png":
                return self.reply(png(colour(dm.depth, *span(dm.depth))), "image/png")
            if url.path == "/img/ai.png" and s.ai:
                return self.reply(png(colour(s.ai["raw"] * (s.ai["scale"] or 1), *span(dm.depth))), "image/png")
            if url.path == "/cloud.ply":
                return self.reply(
                    ply(*dm.cloud()), "application/octet-stream", extra={"Content-Disposition": "attachment; filename=scene.ply"}
                )
            if url.path == "/cloud.bin":
                step = max(1, int(np.ceil(np.sqrt(np.isfinite(dm.depth).sum() / 400_000))))
                p, c = dm.cloud(step)
                return self.reply(np.uint32(len(p)).tobytes() + p.astype("<f4").tobytes() + c.tobytes(), "application/octet-stream")
        self.json({"error": "not found"}, 404)

    def _post(self) -> None:
        if not self.allowed():
            return self.json({"error": "forbidden"}, 403)
        url, app = urlsplit(self.path), self.app
        q, data, s = parse_qs(url.query), self.body(), app.session
        if url.path == "/api/live":
            return self._live(q, data)
        with s.lock:
            if url.path == "/api/photo":
                return self.json(app.receive(data, live=q.get("live") == ["1"]))
            args = json.loads(data or b"{}")
            if url.path == "/api/board":
                s.set_line(float(args["line_mm"]))
            elif url.path == "/api/camera":
                s.choose(str(args["name"]))
            elif url.path == "/api/mode":
                app.mode = args["mode"] if args.get("mode") in ("calibrate", "scene") else "wait"
            elif url.path == "/api/calibrate/reset":
                s.calibration = type(s.calibration)()
            elif url.path == "/api/calibrate":
                cam = s.calibrate()
                return self.json({"verdict": cam.verdict(), "camera": app.describe(cam)})
            elif url.path == "/api/scene/clear":
                s.clear_scene()
            elif url.path == "/api/scene/solve":
                b = args.get("baseline_cm")
                s.solve(float(b) / 100 if b else None)
            elif url.path == "/api/ai":
                s.run_ai()
            elif url.path == "/api/measure":
                return self.json(s.measure(args["points"]))
            elif url.path == "/api/record":
                return self.json(s.record(args["points"], float(args["truth_cm"]) / 100, str(args.get("note", ""))))
            elif url.path == "/api/forget":
                s.forget(int(args["index"]))
            elif url.path == "/api/sample":
                folder = next((f for f in app.samples if f.name == args.get("name")), None)
                if folder is None:
                    raise CaptureError("Unknown sample.")
                s.open_sample(folder)
            elif url.path == "/api/export":
                name = re.sub(r"[^a-z0-9_-]+", "_", str(args.get("name") or "my_scene").lower()).strip("_") or "my_scene"
                out = s.export_sample(app.sample_folder / name, str(args.get("title") or name))
                return self.json({"folder": str(out)})
            elif url.path == "/api/phone":
                return self.json(app.phone_link())
            else:
                return self.json({"error": "not found"}, 404)
            return self.json(app.state())

    def _live(self, q: dict, data: bytes) -> None:
        s = self.app.session
        photo = decode(data)
        side = int(np.clip(int(q.get("side", ["280"])[0]), 140, 518)) // 14 * 14
        with self.app.live_lock:
            out = s.live(photo, side)
        depth = out.pop("depth")
        w, h = photo.size
        x, y = (int(np.clip(float(q.get(k, ["0.5"])[0]), 0, 1) * (n - 1)) for k, n in (("x", w), ("y", h)))
        near, far = span(depth)
        out |= {"value": float(np.median(depth[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5])), "near": near, "far": far}
        img = colour(cv2.resize(depth, (w // 2, h // 2)), near, far, alpha=False)
        self.reply(jpg(img, 80), "image/jpeg", extra={"X-Depth": json.dumps(out, default=_plain)})


class PhoneHandler(Handler):
    """The only part that other devices on the network can reach."""

    def _ok(self) -> bool:
        path = urlsplit(self.path).path
        given = path.split("/")[1] if path.count("/") >= 1 else ""
        good = secrets.compare_digest(given.encode("utf-8", "replace"), self.app.token.encode())
        if not good:
            self.close_connection = True
            self.json({"error": "forbidden"}, 403)
        return good

    def do_GET(self) -> None:
        if self._ok():
            name = urlsplit(self.path).path.split("/", 2)[2] or "phone.html"
            if name == "status":
                self.answer(lambda: self.json(self.app.phone_status()))
            elif name in ("phone.html", "phone.js", "text.js", "style.css", "vazirmatn.woff2"):
                self.static(name)
            else:
                self.json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        if self._ok():
            self.answer(self._photo)

    def _photo(self) -> None:
        data = self.body()
        with self.app.session.lock:
            if self.app.session.camera_name != "phone":
                raise CaptureError("Choose 'Phone' as the camera on the computer first.")
            self.json(self.app.receive(data, live=False) | self.app.phone_status())


class App:
    def __init__(self, folder: str | Path = "depthmind_data", port: int = 8000, samples: str | Path | None = None):
        self.session = Session(folder)
        self.sample_folder = Path(samples) if samples else Path("samples")
        self.mode, self.token, self.live_lock = "calibrate", secrets.token_urlsafe(9), threading.Lock()
        self.phone_server = None
        self.changes = 0
        handler = type("BoundApp", (AppHandler,), {"app": self})
        for candidate in (*range(port, port + 20), 0):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", candidate), handler)
                break
            except OSError:
                continue
        self.server.daemon_threads = True

    @property
    def samples(self) -> list[Path]:
        return sorted(p.parent for p in self.sample_folder.glob("*/sample.json"))

    @property
    def url(self) -> str:
        return f"http://localhost:{self.server.server_address[1]}/"

    def describe(self, cam) -> dict:
        return {
            "size": cam.size, "views": cam.views, "error_px": round(max(cam.rms, cam.held_out or 0), 3),
            "focal_uncertainty_pct": round(100 * cam.sigma_f, 3), "fov": round(cam.fov, 1), "verdict": cam.verdict(),
        }  # fmt: skip

    def state(self) -> dict:
        s = self.session
        cam, dm = s.camera(), s.map
        out = {
            "version": __version__, "line_mm": s.line_mm, "camera_name": s.camera_name, "mode": self.mode,
            "camera": self.describe(cam) if cam else None, "calibration": s.calibration.status(),
            "photos": len(s.photos), "sample": s.sample, "changes": self.changes, "map": None,
            "samples": [{"name": f.name, "title": json.loads((f / "sample.json").read_text(encoding="utf-8"))["title"]} for f in self.samples],
        }  # fmt: skip
        if dm is not None:
            near, far = span(dm.depth)
            out["map"] = {
                **dm.info,
                "size": [dm.image.shape[1], dm.image.shape[0]],
                "near": near,
                "far": far,
                "ai": bool(s.ai),
                "ai_scale": s.ai and s.ai["scale"],
                "focal": float(dm.K[0, 0] / dm.image.shape[1]),
                "views": self._views(dm),
            }
        return out

    @staticmethod
    def _views(dm) -> list[dict]:
        """Position and direction of every photo as seen from the first one, for the 3D view."""
        out = []
        for i in range(len(dm.poses.R)):
            R, t = dm.poses.relative(0, i)
            out.append({"centre": (-R.T @ t).tolist(), "turn": R.tolist()})
        return out

    def receive(self, data: bytes, live: bool) -> dict:
        photo, s = decode(data), self.session
        if self.mode == "wait":
            raise CaptureError("Open 'Calibrate' or 'Photos' on the computer first.")
        if not live:
            self.changes += 1
        if self.mode == "scene":
            return {"scene": s.add_photo(photo), "photos": len(s.photos)}
        look = s.calibration.add(photo, s.board, live)
        if look["accepted"] and live:
            self.changes += 1
        return {"look": look, "calibration": s.calibration.status()}

    def phone_status(self) -> dict:
        s = self.session
        return {"mode": self.mode, "calibration": s.calibration.status(), "photos": len(s.photos), "camera": s.camera_name}

    def phone_link(self) -> dict:
        if self.phone_server is None:
            self.phone_server = ThreadingHTTPServer(("0.0.0.0", 0), type("BoundPhone", (PhoneHandler,), {"app": self}))
            self.phone_server.daemon_threads = True
            threading.Thread(target=self.phone_server.serve_forever, daemon=True).start()
        urls = [f"http://{a}:{self.phone_server.server_address[1]}/{self.token}/" for a in lan_addresses()]
        code = cv2.QRCodeEncoder_create().encode(urls[0])
        return {"url": urls[0], "others": urls[1:4], "qr": (code < 128).astype(int).tolist()}

    def run(self, browser: bool = True) -> None:
        print(f"depthmind {__version__} is running at {self.url}\nLeave this window open. Stop with Ctrl+C.", flush=True)
        if browser:
            threading.Timer(0.6, webbrowser.open, (self.url,)).start()
        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.", file=sys.stderr)

    def close(self) -> None:
        for server in (self.server, self.phone_server):
            if server:
                server.shutdown()
                server.server_close()


def lan_addresses() -> list[str]:
    """Addresses of this computer in local networks, the most likely Wi-Fi address first. No packet is sent."""
    found = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.168.255.255", 9))
            found.append(s.getsockname()[0])
        except OSError:
            pass
    try:  # with a VPN the first answer may be the address of the VPN
        found += [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError:
        pass
    found = [a for a in dict.fromkeys(found) if not a.startswith(("127.", "169.254."))]
    return sorted(found, key=lambda a: not a.startswith("192.168.")) or ["127.0.0.1"]
