"""Synthetic hands for the demo and the tests.

No camera and no photo of a person is involved: the 21 landmarks come from a
hand template with a chosen number of fingers extended. The counting code
treats them exactly like detector output, so the classifier and the renderer
run for real.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

from finger_count.hand_tracker import Hand

Point = Tuple[float, float]

TEMPLATE = {
    0: (0.00, 0.00),
    1: (-0.22, -0.10), 2: (-0.36, -0.24), 3: (-0.46, -0.36), 4: (-0.54, -0.47),
    5: (-0.14, -0.52), 6: (-0.17, -0.74), 7: (-0.18, -0.86), 8: (-0.19, -0.96),
    9: (0.00, -0.57), 10: (0.00, -0.82), 11: (0.00, -0.95), 12: (0.00, -1.05),
    13: (0.14, -0.54), 14: (0.16, -0.78), 15: (0.17, -0.90), 16: (0.18, -0.99),
    17: (0.27, -0.47), 18: (0.30, -0.66), 19: (0.32, -0.76), 20: (0.34, -0.84),
}
FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
ORDER = ("index", "middle", "ring", "pinky")


def hand_template(fingers: int) -> dict:
    """`fingers` counts the thumb too, so 0 is a fist and 5 is an open palm."""
    points = dict(TEMPLATE)
    up = max(0, min(4, fingers - 1)) if fingers > 0 else 0
    for position, name in enumerate(ORDER):
        if position < up:
            continue
        mcp, pip, dip, tip = FINGERS[name]
        x0, y0 = points[mcp]
        points[pip] = (x0 * 0.98, y0 * 0.86)
        points[dip] = (x0 * 0.92, y0 * 0.66)
        points[tip] = (x0 * 0.86, y0 * 0.50)
    if fingers == 0:
        points[2] = (-0.26, -0.20)
        points[3] = (-0.24, -0.30)
        points[4] = (-0.18, -0.36)
    return points


def synthetic_hand(fingers: int = 5, width: int = 420, height: int = 460, size: float = 300.0) -> Tuple[np.ndarray, Hand]:
    image = np.full((height, width, 3), 18, np.uint8)
    template = hand_template(fingers)
    anchor_x, anchor_y = width * 0.5, height * 0.92
    landmarks = []
    for index in range(21):
        lx, ly = template[index]
        px = anchor_x + lx * size
        py = anchor_y + ly * size
        landmarks.append((px / width, py / height, 0.0))
    return image, Hand(landmarks=landmarks, handedness="Right", score=1.0)


def synthetic_sequence(fingers: int = 5, frames: int = 40, width: int = 640, height: int = 480):
    """The same hand, waving gently, for the replay path."""
    for frame_index in range(frames):
        phase = 2 * math.pi * frame_index / frames
        image, hand = synthetic_hand(fingers, width, height)
        shifted = [(x + 0.05 * math.sin(phase), y, z) for x, y, z in hand.landmarks]
        yield image, Hand(landmarks=shifted, handedness=hand.handedness, score=hand.score)
