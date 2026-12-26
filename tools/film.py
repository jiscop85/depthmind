"""The animation of the README: the app's own 3D view of the motorcycle sample, filmed frame by frame.

Needs playwright with Chromium and Pillow.
"""

from __future__ import annotations

import base64
import io
import json
import math
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from depthmind.app.server import App

ROOT = Path(__file__).resolve().parent.parent
SIZE, FPS = (720, 486), 15


def label(img: Image.Image, text: str) -> Image.Image:
    draw, font = ImageDraw.Draw(img, "RGBA"), ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    w = draw.textlength(text, font=font)
    draw.rectangle((18, SIZE[1] - 56, 18 + w + 26, SIZE[1] - 18), fill=(4, 18, 31, 215))
    draw.text((31, SIZE[1] - 50), text, font=font, fill=(234, 240, 248))
    return img


def main() -> None:
    app = App(tempfile.mkdtemp(), 0, ROOT / "samples")
    threading.Thread(target=app.server.serve_forever, daemon=True).start()
    request = urllib.request.Request(app.url + "api/sample", json.dumps({"name": "motorcycle"}).encode())
    urllib.request.urlopen(request, timeout=120).read()
    get = lambda path: Image.open(io.BytesIO(urllib.request.urlopen(app.url + path).read()))  # noqa: E731
    photo = get("img/scene.jpg").convert("RGB").resize(SIZE, Image.LANCZOS)
    depth = get("img/depth.png").resize(SIZE, Image.NEAREST)
    depth = Image.alpha_composite(Image.new("RGBA", SIZE, (12, 28, 50, 255)), depth).convert("RGB")
    frames = [label(photo.copy(), "Two photos")] * 14
    for k in range(14):
        x, img = int(SIZE[0] * (0.5 - 0.5 * math.cos(math.pi * (k + 1) / 14))), photo.copy()
        img.paste(depth.crop((0, 0, x, SIZE[1])), (0, 0))
        ImageDraw.Draw(img).line((x, 0, x, SIZE[1]), fill=(47, 214, 238), width=3)
        frames.append(label(img, "Depth in metres"))
    frames += [label(depth.copy(), "Depth in metres")] * 9
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
        )
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        page.goto(app.url)
        page.evaluate(
            """async ([w, h]) => {
              const c = document.createElement("canvas");
              Object.assign(c.style, { position: "fixed", inset: 0, width: `${w}px`, height: `${h}px` });
              document.body.replaceChildren(c);
              window.V = new CloudView(c);
              const map = (await (await fetch("/api/state")).json()).map, data = await (await fetch("/cloud.bin")).arrayBuffer();
              V.start = () => {}; V.load(data, map);
            }""",
            SIZE,
        )
        for k in range(96):
            t = k / 95
            turn, away = math.sin(2 * math.pi * t), 0.5 - 0.5 * math.cos(2 * math.pi * t)
            url = page.evaluate(
                "([y, p, z, s]) => { Object.assign(V, {yaw: y, pitch: p, zoom: z, sweep: s}); V.draw(); return V.c.toDataURL('image/jpeg', .95); }",
                [0.36 * turn, 0.2 * away, 1 + 0.12 * away, min(1.0, max(0.0, (k - 3) / 26))],
            )
            img = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB")
            frames.append(label(img, "3D, measured from two photos"))
        browser.close()
    app.close()
    last = np.asarray(frames[-1], np.float32)
    first = np.asarray(frames[0], np.float32)
    frames += [Image.fromarray((last + (first - last) * (k + 1) / 7).astype(np.uint8)) for k in range(6)]
    frames[0].save(ROOT / "docs/demo.webp", save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, quality=50, method=5)


if __name__ == "__main__":
    main()
