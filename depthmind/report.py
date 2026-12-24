"""Accuracy table from measurements that were compared with a tape measure."""

from __future__ import annotations

import numpy as np

METHODS = {
    "stereo_m": "Photos from several places",
    "ai_board_m": "AI, one photo, scale from the board",
    "ai_raw_m": "AI, one photo, own scale",
}
BINS = ((0.0, 0.75), (0.75, 1.5), (1.5, 2.5), (2.5, 50.0))


def summarise(rows: list[dict], kind: str | None = None) -> list[dict]:
    """Error of every method. All methods are compared on the same measurements only."""
    rows = [r for r in rows if r["truth_m"] and (kind is None or r["kind"] == kind)]
    present = [m for m in METHODS if any(r[m] is not None for r in rows)]
    common = [r for r in rows if all(r[m] is not None for m in present)]
    out = []
    for m in present:
        if not common:
            break
        t = np.array([r["truth_m"] for r in common])
        e = np.array([r[m] for r in common]) - t
        s = {
            "method": METHODS[m], "key": m, "n": len(e), "bias_pct": float(100 * np.mean(e / t)),
            "mean_abs_pct": float(100 * np.mean(np.abs(e / t))), "mae_cm": float(100 * np.mean(np.abs(e))),
            "rmse_cm": float(100 * np.sqrt(np.mean(e**2))), "worst_pct": float(100 * np.max(np.abs(e / t))),
        }  # fmt: skip
        if m == "stereo_m":
            sigma = np.array([r["stereo_sigma_m"] for r in common])
            s["inside_2_sigma_pct"] = float(100 * np.mean(np.abs(e) < 2 * sigma))
        out.append(s)
    return out


def markdown(rows: list[dict]) -> str:
    lines = []
    for kind, title in (("distance", "Distance from the camera"), ("length", "Length between two points")):
        table = summarise(rows, kind)
        if not table:
            continue
        lines += [
            f"### {title}",
            "",
            "| Method | Measurements | Mean error | Bias | Worst | Mean error (cm) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for s in table:
            lines.append(
                f"| {s['method']} | {s['n']} | {s['mean_abs_pct']:.1f} % | {s['bias_pct']:+.1f} % | {s['worst_pct']:.1f} % | {s['mae_cm']:.1f} |"
            )
        inside = table[0].get("inside_2_sigma_pct")
        if inside is not None:
            lines += ["", f"{inside:.0f} % of the measured values lie within the stated uncertainty (two standard deviations)."]
        lines.append("")
    return "\n".join(lines) or "No measurements with a tape measure yet.\n"
