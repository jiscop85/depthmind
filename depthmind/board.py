"""The printed board: it calibrates the camera and gives every photo its scale."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

PAPER = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}  # millimetres


@dataclass(frozen=True)
class Board:
    """ChArUco board. `square` is the real side of a square in metres, measured on the print."""

    cols: int = 5
    rows: int = 7
    square: float = 0.035
    marker_ratio: float = 0.7
    _cv: cv2.aruco.CharucoBoard = field(init=False, repr=False, compare=False, default=None)
    _detector: cv2.aruco.CharucoDetector = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        board = cv2.aruco.CharucoBoard((self.cols, self.rows), self.square, self.square * self.marker_ratio, dictionary)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax = 3, 43
        params.adaptiveThreshWinSizeStep, params.minMarkerPerimeterRate = 8, 0.01
        object.__setattr__(self, "_cv", board)
        object.__setattr__(self, "_detector", cv2.aruco.CharucoDetector(board, detectorParams=params))

    @property
    def corners(self) -> np.ndarray:
        """Inner corners in metres, (N, 3), z = 0."""
        return np.asarray(self._cv.getChessboardCorners(), np.float64)

    @property
    def size(self) -> tuple[float, float]:
        return self.cols * self.square, self.rows * self.square

    def detect(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ids and sub-pixel positions of the visible inner corners. Both empty if none is found."""
        points, ids = self._find(gray)
        if len(ids) < len(self.corners) and max(gray.shape) <= 2000:  # a far board has markers of a few pixels only
            larger, more = self._find(cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
            if len(more) > len(ids):
                points, ids = (larger + 0.5) / 2 - 0.5, more
        if len(ids) == 0:
            return np.zeros(0, int), np.zeros((0, 2))
        # The window must end before the markers begin. If it touches them, they pull on the corner: with a window
        # of 0.3 squares the error was five times larger, and the board looked 0.17 % too small.
        spacing = _spacing(points, ids, self.cols - 1)
        half = int(np.clip(0.45 * (1 - self.marker_ratio) * spacing, 2, 9)) if spacing else 2
        term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 50, 1e-3)
        refined = cv2.cornerSubPix(gray, points[:, None].copy(), (half, half), (-1, -1), term)[:, 0]
        moved = np.linalg.norm(refined - points, axis=1)
        keep = moved < max(2.0, 0.3 * (spacing or 7))
        return ids[keep].astype(int), refined[keep].astype(np.float64)

    def _find(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points, ids, _, _ = self._detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            return np.zeros((0, 2), np.float32), np.zeros(0, int)
        return points.reshape(-1, 2).astype(np.float32), ids.ravel()

    def image(self, pixels_per_square: int = 100) -> np.ndarray:
        size = (self.cols * pixels_per_square, self.rows * pixels_per_square)
        return self._cv.generateImage(size, marginSize=0, borderBits=1)

    def pdf(self, paper: str = "a4") -> bytes:
        """One page in real size, drawn as vectors, with a 100 mm line to check the printer."""
        page = PAPER[paper]
        mm = 72 / 25.4
        cell = 1000 * self.square / 50  # the drawing is made of these small cells
        w, h = self.cols * 50 * cell, self.rows * 50 * cell
        if w > page[0] - 16 or h > page[1] - 32:
            raise ValueError("the board does not fit on the paper")
        x0, y0 = (page[0] - w) / 2, page[1] - 9 - h
        ops = ["0 g"]

        def rect(x: float, y: float, a: float, b: float) -> None:  # millimetres, y from the top of the board
            ops.append(f"{(x0 + x) * mm:.4f} {(y0 + h - y - b) * mm:.4f} {a * mm:.4f} {b * mm:.4f} re")

        side, m = 1000 * self.square, 1000 * self.square * self.marker_ratio
        dictionary, marker = self._cv.getDictionary(), 0
        for r in range(self.rows):
            for c in range(self.cols):
                if (r + c) % 2 == 0:
                    rect(c * side, r * side, side, side)
                    continue
                bits = dictionary.generateImageMarker(marker, 6, borderBits=1) == 0
                marker += 1
                left, top = c * side + (side - m) / 2, r * side + (side - m) / 2
                for i in range(6):
                    j = 0
                    while j < 6:  # one rectangle per run, so that no thin white lines appear
                        n = 0
                        while j + n < 6 and bits[i, j + n]:
                            n += 1
                        if n:
                            rect(left + j * m / 6, top + i * m / 6, n * m / 6, m / 6 + (0.02 if i < 5 else 0))
                        j += max(n, 1)
        ops.append("f")
        lx, ly = (page[0] - 100) / 2, y0 - 9
        for x, y, a, b in ((lx, ly, 100, 0.4), (lx - 0.2, ly - 2, 0.4, 4.4), (lx + 99.8, ly - 2, 0.4, 4.4)):
            ops.append(f"{x * mm:.4f} {y * mm:.4f} {a * mm:.4f} {b * mm:.4f} re f")
        for text, y in (
            ("This line must be 100 mm long. Print at 100 % (actual size), never 'fit to page'.", ly - 6),
            ("Glue the page to something flat and stiff. If the line is not 100 mm, enter its real length in the app.", ly - 10),
        ):
            ops.append(f"BT /F1 8 Tf {20 * mm:.2f} {y * mm:.2f} Td ({text.replace('(', chr(92) + '(').replace(')', chr(92) + ')')}) Tj ET")
        stream = "\n".join(ops).encode("latin-1")
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page[0] * mm:.3f} {page[1] * mm:.3f}] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ]
        out, offsets = bytearray(b"%PDF-1.4\n"), []
        for n, body in enumerate(objects, 1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
        for o in offsets:
            out += b"%010d 00000 n \n" % o
        out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
        return bytes(out)


def _spacing(points: np.ndarray, ids: np.ndarray, per_row: int) -> float | None:
    """Smallest distance in pixels between corners that are neighbours on the board."""
    where = {int(i): p for i, p in zip(ids, points, strict=True)}
    d = [
        float(np.linalg.norm(where[i] - where[j]))
        for i in where
        for j in (i + 1, i + per_row)
        if j in where and not (j == i + 1 and j % per_row == 0)
    ]
    return min(d) if d else None
