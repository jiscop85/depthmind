"""Figures of the README, from results/summary.json and the samples."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from depthmind.app.server import colour
from depthmind.camera import Camera
from depthmind.depth import reconstruct
from depthmind.experiments import motorcycle_truth
from depthmind.images import load

ROOT = Path(__file__).resolve().parent.parent
INK, GREY, RULE = "#1b2a41", "#66748a", "#dfe5ec"
BLUE, ORANGE, PALE = "#0b7fab", "#d9730d", "#8fc3d8"
plt.rcParams |= {"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                 "axes.edgecolor": RULE, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "savefig.dpi": 160}  # fmt: skip


def motorcycle() -> None:
    folder = ROOT / "samples/motorcycle"
    cams, photos = zip(*[(Camera.load(folder / f"{s}.json"), load(folder / f"{s}.png")) for s in ("left", "right")], strict=True)
    dm, truth = reconstruct(list(photos), list(cams), None, (0.193001, 0.0002)), motorcycle_truth()
    err = 100 * np.abs(dm.depth / truth - 1)
    bad = cv2.applyColorMap(np.clip(255 * np.nan_to_num(err) / 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    bad[~np.isfinite(err)] = 235
    near, far = np.nanpercentile(truth, [1, 99])
    depth = colour(dm.depth, near, far, alpha=False)
    depth[~np.isfinite(dm.depth)] = 235
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    titles = (
        "One of the two photos",
        f"Calculated depth, {near:.1f} m (red) to {far:.1f} m (blue)",
        "Error: black 0 %, bright 3 % or more",
    )
    for ax, img, title in zip(axes, (photos[0].bgr, depth, bad), titles, strict=True):
        ax.imshow(img[:, :, ::-1])
        ax.set_title(title, fontsize=11, loc="left")
        ax.axis("off")
    fig.savefig(ROOT / "docs/motorcycle.png")
    plt.close(fig)


def accuracy(data: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained", width_ratios=[1.25, 1])
    methods = data["simulated"]["methods"]
    for key, c, style in (("two", PALE, "-"), ("three", BLUE, "-"), ("five", INK, "-")):
        rows = methods[key]["by_distance"]
        x, y = [(r["from"] + r["to"]) / 2 for r in rows], [r["mean_abs_pct"] for r in rows]
        a.plot(x, y, style, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.2)
        a.annotate(methods[key]["title"], (x[-1], y[-1]), (10, 0), textcoords="offset points", va="center")
    a.set(xlim=(0.6, 3.6), ylim=(0, 0.52), xlabel="Distance (m)", ylabel="Mean error (%)")
    a.set_xticks([1, 1.5, 2, 2.5, 3])
    a.set_title("Simulated captures: more photos, smaller error", loc="left", fontsize=12, weight="bold")
    a.grid(axis="y", color=RULE, lw=0.8)
    a.set_axisbelow(True)
    m = data["motorcycle"]
    x = np.arange(0, 10.01, 0.25)
    b.plot(x, m["stereo"]["curve"], color=BLUE, lw=2.4)
    b.annotate("Two photos, measured", (3.2, np.interp(3.2, x, m["stereo"]["curve"])), (0, -16), textcoords="offset points")
    if "ai_anchored" in m:
        b.plot(x, m["ai_anchored"]["curve"], color=ORANGE, lw=2.4)
        b.annotate(
            "AI from one photo,\nscale from one known object",
            (4.7, np.interp(4.7, x, m["ai_anchored"]["curve"])),
            (8, -26),
            textcoords="offset points",
        )
    b.set(xlim=(0, 10), ylim=(0, 102), xlabel="Error of the depth (%)", ylabel="Share of the pixels below it (%)")
    b.grid(color=RULE, lw=0.8)
    b.set_axisbelow(True)
    b.set_title("Real scene with measured depth", loc="left", fontsize=12, weight="bold")
    fig.savefig(ROOT / "docs/accuracy.png")
    plt.close(fig)


if __name__ == "__main__":
    motorcycle()
    accuracy(json.loads((ROOT / "results/summary.json").read_text()))
