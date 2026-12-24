from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from depthmind import synth
from depthmind.board import Board
from depthmind.camera import Camera
from depthmind.images import Photo

SMALL = Camera((960, 540), 780.0, 780.0, 484.0, 266.0, [0.05, -0.1, 0.0004, -0.0003, 0.0], sigma_f=0.0005)


@dataclass
class Shot:
    scene: synth.Scene
    camera: Camera
    poses: list
    photos: list[Photo]

    def truth(self, K=None):
        return self.scene.render(self.camera.K if K is None else K, self.camera.size, *self.poses[0])[1]


def shoot(poses, seed=3, camera=SMALL, contrast=26.0, change=None) -> Shot:
    scene, rng = synth.desk(seed, Board(), contrast), np.random.default_rng(seed)
    if change:
        change(scene)
    return Shot(scene, camera, poses, [Photo(scene.photograph(camera, R, t, rng)) for R, t in poses])


def looking(*eyes, target=(0.0, 0.1, 1.5)):
    return [synth.look_at(e, target) for e in eyes]


@pytest.fixture(scope="session")
def board():
    return Board()


@pytest.fixture(scope="session")
def pair():
    return shoot(looking((0, 0, 0), (0.09, 0.005, 0.004)))


@pytest.fixture(scope="session")
def triple():
    return shoot(looking((0, 0, 0), (0.09, 0.005, 0.004), (-0.08, 0.0, -0.003)))


@pytest.fixture(scope="session")
def calibration_photos(board):
    return synth.calibration_photos(SMALL, board, np.random.default_rng(5), 12)


def jpeg(img: np.ndarray, quality: int = 95) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
