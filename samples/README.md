# Samples

Recorded captures, so that everything can be tried without a camera. Choose one in the app under "Sample".

| Folder | What | Origin |
| --- | --- | --- |
| `simulated_desk` | 14 calibration photos and 4 photos of a desk, as a 720p laptop camera would take them, with true positions in `truth.json` | **Simulated.** Rendered by `depthmind/synth.py`, with lens distortion, blur, sensor noise and JPEG |
| `motorcycle` | 2 photos with depth for almost every pixel in `truth_mm.png` | Real, Middlebury 2014 |
| `opencv_stereo` | 13 pairs from two cameras on one rig; used by the experiments | Real, OpenCV |

The absolute size of `motorcycle` is doubtful. With the published distance of the two cameras (193 mm), the wheels of the
motorcycle are 0.92 m apart, where about 1.4 m is usual, and a spray can on the shelf is 15 cm high. A wrong camera distance
scales everything equally, so errors in percent are not affected, but do not take lengths from this sample.

Licences and sources are listed in [THIRD_PARTY.md](../THIRD_PARTY.md). `python tools/make_samples.py` creates the folders again.

## Add your own

Take and calculate a scene in the app, then press "Save this scene as a sample". It is stored here with the calibration of
your camera. The photos are written again from their pixels only, so location, time and device name are gone. What the
picture itself shows is still there: look at it before you publish it.
