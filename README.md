# depthmind

**Measure in 3D with the camera you already have.** Two or more photos from an ordinary webcam or phone, taken from slightly different places, become a depth map in metres, and every measurement comes with its own error estimate.

[![CI](https://github.com/jiscop85/depthmind/actions/workflows/ci.yml/badge.svg)](https://github.com/jiscop85/depthmind/actions/workflows/ci.yml)

![Two photos of a motorcycle become a depth map and then a 3D scene that can be turned](docs/demo.webp)

*Real photos, calculated and shown by this program. Gaps are places that only one photo saw, or that have no texture. They stay empty instead of being guessed.*

## Try it

Windows: [download the repository](https://github.com/jiscop85/depthmind/archive/refs/heads/main.zip), unpack it and double-click `start.bat` (needs [Python](https://www.python.org/downloads/) 3.10 or newer). Linux and macOS: `./start.sh`.

The app opens in the browser. Choose a sample to see it work without a camera, or use your own:

1. **Board.** Print one page and glue it to something flat.
2. **Calibrate.** Move the page in front of the camera. The app says what is still missing and takes the photos itself.
3. **Photos.** Put the page into the scene. Take 3 to 5 photos, moving the camera sideways by about 7 cm per metre of distance.
4. **Measure.** Click one point for its distance, two points for a length. Type in what a tape measure says, and the app keeps an accuracy table.

A phone connects by QR code over the Wi-Fi and needs no installation. Photos stay on your computer. Centimetres or inches, A4 or US Letter, English or [Persian](docs/GUIDE.fa.md): your choice. More help is in the [guide](docs/GUIDE.md).

![The app: lengths of boxes measured in a photo, drawn like dimensions on a technical drawing](docs/app.png)

*The simulated sample. True widths from left to right: 10.7, 8.7, 12.4, 16.3 and 21.9 cm.*

## How accurate is it?

![Left: error over distance for two, three and five simulated photos. Right: on a real scene, 88 % of the pixels have less than 1 % error with two photos, 12 % with AI from one photo](docs/accuracy.png)

**Real photos.** One indoor scene with depth measured by structured light (Middlebury *Motorcycle*). The program gets the two photos, the lens data and the distance between the cameras, but not their orientation.

| | Median error | Mean error | Covered |
| --- | --- | --- | --- |
| Two photos, single pixels | 0.3 % | 0.9 % | 68 % |
| Two photos, clicked points on surfaces (400 random ones) | 0.1 % | 0.2 % | 87 % |
| AI from one photo, scale from one known object | 4.1 % | | 100 % |

The neural network ([Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2)) sees the right shapes but guesses the size of the world: when only the size of its input image changes from 518 to 280 pixels, everything moves 39 % farther away. With one object of known size in the picture, its error is still 15 times larger than that of two photos (both on the same pixels). In exchange it covers the whole picture, while two photos leave out what only one of them sees and what has no texture.

![Photo, calculated depth and error map of the motorcycle](docs/motorcycle.png)

On real pairs from a rig of two cameras, whose distance never changed, the calculated distance scatters by 0.3 % (standard deviation, 12 of 13 pairs, each calculated with a calibration that did not contain it; one pair was refused).

**Simulated captures.** 30 scenes the method had never seen, from 0.5 to 3.2 m, each with a new 720p camera and its own 14 calibration photos. Handheld: the camera turns a little between photos, as it does in reality.

| | Points measured | Mean error (95 % interval) | 95 % of errors below | Length error | Time |
| --- | --- | --- | --- | --- | --- |
| The same two photos, simply assumed to be parallel | 4 % | not usable | | | |
| Two photos, position from the board alone | 70 % | 2.51 % (1.67 to 3.59) | 8.3 % | 64 mm | 2 s |
| **Two photos** | 91 % | 0.29 % (0.27 to 0.31) | 0.8 % | 6 mm | 4 s |
| **Three photos** | 98 % | 0.20 % (0.19 to 0.22) | 0.6 % | 5 mm | 7 s |
| **Five photos** | 99 % | 0.14 % (0.13 to 0.15) | 0.4 % | 3 mm | 16 s |

- **The board alone is not enough.** A page at 1.2 m gives the position of the camera, but its direction only roughly. Features of the whole scene fix the direction, the page fixes the scale, and both are solved together.
- **The error estimate can be trusted.** 97 to 98 % of the true values lie inside the stated ± range (two standard deviations; 95 % would be ideal, so it is rather careful).
- **A phone may focus again** for every photo, which changes its focal length. In 16 captures with changes of up to 1.5 %, solving for the change lowered the mean error from 0.54 % to 0.31 %.

**What this does not show.** Simulated photos have no bent paper, no motion blur and no reflections, so real captures will be less accurate. Results with an ordinary laptop and phone against a tape measure are still missing here. A comparison with a depth camera is missing too.

## How it works

| Step | Method | File |
| --- | --- | --- |
| Calibration | ChArUco board with sub-pixel corners; photos that do not fit are dropped; the focal length is checked by leaving photos out | [`camera.py`](depthmind/camera.py), [`board.py`](depthmind/board.py) |
| Camera positions | SIFT matches with MAGSAC, then bundle adjustment with the board as a rigid object (own solver, Schur complement) | [`poses.py`](depthmind/poses.py) |
| Depth | Rectification for any direction of movement, semi-global matching in both directions, least-squares refinement below one pixel | [`depth.py`](depthmind/depth.py) |
| Fusion | All pairs combined; places where they contradict each other stay empty | [`depth.py`](depthmind/depth.py) |
| Uncertainty | Matching error from the image itself, plus the covariance of positions, scale and focal length | [`measure.py`](depthmind/measure.py) |
| Live view | Depth Anything V2 Small on one camera; the board corrects its scale while it is visible | [`mono.py`](depthmind/mono.py) |

Three mistakes that the tests found, and that are easy to make:

- A calibration from upright photos only looked perfect (0.13 pixels) with a focal length that was 60 % wrong. The formal uncertainty said 0.01 %. Now photos are left out in turn, and such a calibration is refused.
- On a smooth wall, matching found "depth" in pure sensor noise, and both directions agreed. Now the neighbourhoods themselves must correlate, and the wall stays empty.
- The window that refines the board corners touched the printed markers. The board looked 0.17 % too small, and every length with it.

## Limits

- Nothing may move while you take the photos. If only the board moves, and exactly along the direction of the camera, two photos cannot reveal it; three can.
- Smooth, shiny and transparent surfaces stay empty.
- The board must be found: up to about 1.5 m with a 720p webcam and 2 m with a phone. Things behind it can be farther away.
- The live view is an estimate by a neural network, not a measurement. It is shown in orange for that reason.

## Command line and Python

```bash
depthmind board                                            # board.pdf
depthmind calibrate board_photos/*.jpg -o camera.json
depthmind depth a.jpg b.jpg c.jpg -c camera.json -o desk   # desk.ply, desk_depth.png (mm), desk.json
```

```python
from depthmind.board import Board
from depthmind.camera import Camera
from depthmind.depth import reconstruct
from depthmind.images import load
from depthmind.measure import length

dm = reconstruct([load(f) for f in ("a.jpg", "b.jpg", "c.jpg")], Camera.load("camera.json"), Board())
print(length(dm, (412, 300), (655, 310)))  # metres and standard deviation
```

Cameras of a video recorder work for scenes that stand still: give each its own calibration (`-c left.json right.json`). `depthmind grab` saves a frame; put the address of the stream, which contains the password, into the environment variable `DEPTHMIND_STREAM`.

## Repeat the numbers

```bash
pip install -e .[ai,figures,dev]
python -m pytest                          # about two minutes
python -m depthmind.experiments real      # real photos, one minute
python -m depthmind.experiments run       # everything, about 40 minutes on two cores
python tools/figures.py
```

The method was developed on scenes with seeds below 1000; the scenes above start at seed 1000 and were calculated once with the final code. CI runs the tests on Linux and Windows, starts the app the way a Windows user does, and compares the results on real photos with the published ones.

## Licence

MIT. Fonts, photos and the network have their own sources and licences: [THIRD_PARTY.md](THIRD_PARTY.md).

## Who did what

A project by **Arash Javadifar**, built together with **Claude** (Anthropic).

- Arash Javadifar: idea, goals and priorities, decisions, tests with real cameras (planned), owner and maintainer.
- Claude: design of the method, code, tests, experiments and text, written on his instructions.

Every commit names both.
