"""Compare results that were just calculated with the committed ones. Fails if a number became clearly worse."""

import json
import subprocess
import sys
from pathlib import Path

old = json.loads(subprocess.run(["git", "show", "HEAD:results/summary.json"], capture_output=True, check=True).stdout)
new = json.loads(Path("results/summary.json").read_text(encoding="utf-8"))
checks = {
    "motorcycle, median error (%)": (("motorcycle", "stereo", "median_abs_pct"), 0.05),
    "motorcycle, mean error at points (%)": (("motorcycle", "points", "mean_abs_pct"), 0.05),
    "motorcycle, AI with a known object (%)": (("motorcycle", "ai_anchored", "median_abs_pct"), 0.3),
    "camera rig, scatter of the distance (%)": (("opencv_pairs", "baseline_scatter_pct"), 0.1),
}
failed = False
for name, (path, margin) in checks.items():
    a, b = old, new
    for key in path:
        a, b = a[key], b[key]
    bad = b > a + margin
    failed |= bad
    print(f"{'WORSE' if bad else 'ok   '} {name}: published {a:.3f}, now {b:.3f}")
sys.exit(failed)
