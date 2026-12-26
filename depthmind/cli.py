"""Command line. `depthmind app` is all most people need."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .errors import CaptureError


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="depthmind", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command")

    a = sub.add_parser("app", help="open the app in the browser (default)")
    a.add_argument("--data", default="depthmind_data", help="folder for calibrations and measurements")
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--samples", default="samples")
    a.add_argument("--no-browser", action="store_true")

    a = sub.add_parser("board", help="write the board as a PDF")
    a.add_argument("file", nargs="?", default="board.pdf")
    a.add_argument("--paper", choices=["a4", "letter"], default="a4")

    a = sub.add_parser("calibrate", help="calibrate a camera from photos of the board")
    a.add_argument("photos", nargs="+")
    a.add_argument("-o", "--out", default="camera.json")
    a.add_argument("--square", type=float, default=35.0, help="real side of a square in mm")

    a = sub.add_parser("depth", help="depth and point cloud from photos of one scene")
    a.add_argument("photos", nargs="+")
    a.add_argument("-c", "--camera", nargs="+", required=True, help="one camera file, or one for each photo")
    a.add_argument("--square", type=float, default=35.0, help="real side of a square in mm")
    a.add_argument("--baseline", type=float, help="without the board: distance between the first two positions in mm")
    a.add_argument("--refocus", action="store_true", help="the focus may have changed between the photos")
    a.add_argument("-o", "--out", default="scene", help="writes OUT.ply, OUT_depth.png (mm, 16 bit) and OUT.json")

    a = sub.add_parser("grab", help="save one frame of a camera or network stream")
    a.add_argument("file")
    a.add_argument("--source", default="0", help="camera number; for a stream set DEPTHMIND_STREAM, so that no password is typed here")

    a = sub.add_parser("report", help="accuracy table from measurements.csv")
    a.add_argument("file", nargs="?", default="depthmind_data/measurements.csv")

    args = p.parse_args(argv)
    try:
        return _run(args if args.command else p.parse_args(["app"]))
    except (CaptureError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _run(args) -> int:
    if args.command == "app":
        from .app.server import App

        App(args.data, args.port, args.samples).run(not args.no_browser)
    elif args.command == "board":
        from .board import Board

        Path(args.file).write_bytes(Board().pdf(args.paper))
        print(f"{args.file}: print at 100 % and check the 100 mm line.")
    elif args.command == "calibrate":
        from .board import Board
        from .camera import calibrate
        from .images import load

        cam = calibrate([load(f) for f in args.photos], Board(square=args.square / 1000), Path(args.out).stem)
        cam.save(args.out)
        print(f"{args.out}: {cam.views} photos, error {cam.rms:.2f} px, on unseen photos {cam.held_out:.2f} px. {cam.verdict()[1]}")
        return 0 if cam.verdict()[0] != "bad" else 1
    elif args.command == "depth":
        _depth(args)
    elif args.command == "grab":
        _grab(args)
    elif args.command == "report":
        from .report import markdown
        from .session import read_measurements

        print(markdown(read_measurements(args.file)))
    return 0


def _depth(args) -> None:
    import numpy as np

    from .board import Board
    from .camera import Camera
    from .cloud import write_ply
    from .depth import reconstruct
    from .images import load, save

    cameras = [Camera.load(c) for c in args.camera]
    if len(cameras) not in (1, len(args.photos)):
        raise CaptureError("Give one camera file, or one for each photo.")
    ruler = (args.baseline / 1000, max(0.001, args.baseline / 1e5)) if args.baseline else None
    board = None if ruler else Board(square=args.square / 1000)
    dm = reconstruct(
        [load(f) for f in args.photos], cameras[0] if len(cameras) == 1 else cameras, board, ruler, 0.01 if args.refocus else 0.0
    )
    write_ply(f"{args.out}.ply", *dm.cloud())
    save(f"{args.out}_depth.png", np.nan_to_num(1000 * dm.depth).clip(0, 65535).astype(np.uint16))
    Path(f"{args.out}.json").write_text(json.dumps({**dm.info, "K": dm.K.tolist()}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dm.info, indent=2))


def _grab(args) -> None:
    import os

    import cv2

    from .images import save

    stream = os.environ.get("DEPTHMIND_STREAM")
    cap = cv2.VideoCapture(stream or (int(args.source) if args.source.isdigit() else args.source))
    frame = None
    for _ in range(15):  # the first frames are dark or old
        ok, new = cap.read()
        frame = new if ok else frame
    cap.release()
    if frame is None:
        raise CaptureError("No picture from this camera.")  # without the address, which may contain a password
    save(args.file, frame, 97)
    print(f"{args.file}: {frame.shape[1]}x{frame.shape[0]}")


if __name__ == "__main__":
    sys.exit(main())
