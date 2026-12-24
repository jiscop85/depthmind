"""Point cloud export."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def ply(points: np.ndarray, colours: np.ndarray) -> bytes:
    """Binary PLY in metres; x right, y down, z forward. Opens in MeshLab, CloudCompare and Blender."""
    row = np.zeros(len(points), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    row["p"], row["c"] = points, colours
    head = (
        f"ply\nformat binary_little_endian 1.0\ncomment depthmind, metres\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    return head.encode() + row.tobytes()


def write_ply(path: str | Path, points: np.ndarray, colours: np.ndarray) -> None:
    Path(path).write_bytes(ply(points, colours))
