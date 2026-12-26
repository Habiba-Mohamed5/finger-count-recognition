"""MediaPipe hand tracking, wrapped so the rest of the app never touches the SDK.

Uses the Tasks API (mediapipe >= 0.10.14, including 1.x). The legacy
`mediapipe.solutions.hands` API is gone in current releases, so we depend on
the Tasks API only.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "hand_landmarker.task")

# MediaPipe landmark indices we use in the app.
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class Hand:
    """One detected hand in image-normalised coordinates (0..1)."""

    landmarks: List[Tuple[float, float, float]]
    handedness: str  # "Left" or "Right"
    score: float

    def point(self, index: int, width: int, height: int) -> Tuple[int, int]:
        x, y, _ = self.landmarks[index]
        return int(x * width), int(y * height)

    def as_dict(self) -> dict:
        return {
            "handedness": self.handedness,
            "score": round(self.score, 4),
            "landmarks": [[round(x, 5), round(y, 5), round(z, 5)] for x, y, z in self.landmarks],
        }


def ensure_model(path: str = DEFAULT_MODEL_PATH) -> str:
    """Download the hand landmark model once if it is not in the repo yet."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading hand landmark model -> {path}")
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    def __init__(self, model_path: str | None = None, num_hands: int = 1, min_confidence: float = 0.5):
        model_path = ensure_model(model_path or DEFAULT_MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr) -> List[Hand]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        hands: List[Hand] = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0]
            hands.append(
                Hand(
                    landmarks=[(lm.x, lm.y, lm.z) for lm in landmarks],
                    handedness=label.category_name,
                    score=float(label.score),
                )
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()
