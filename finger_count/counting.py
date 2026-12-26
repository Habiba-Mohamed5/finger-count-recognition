"""Count the fingers a hand is holding up, from 21 landmarks.

The rules are rotation invariant: they compare distances measured in units of
the hand's own size, so a tilted hand still counts correctly.

Finger rule: a finger is extended when its tip is farther from the wrist than
its PIP joint (the middle knuckle).
Thumb rule: the thumb has no comparable PIP joint, so it is judged by how far
its tip travels from the pinky knuckle, relative to the wrist-to-middle-knuckle
distance. The 1.35 threshold was checked on real hand photos (open palm, fist,
peace sign, pointing, thumbs up, OK sign); those photos are not committed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .hand_tracker import (
    INDEX_MCP, INDEX_PIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_TIP, RING_MCP, RING_PIP, RING_TIP,
    THUMB_TIP, WRIST,
)

Point = Tuple[float, float, float]

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class HandCount:
    fingers_up: Dict[str, bool]
    count: int
    gesture: str

    def as_dict(self) -> dict:
        return {"fingers_up": self.fingers_up, "count": self.count, "gesture": self.gesture}


def _dist(a: Point, b: Point) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def hand_scale(landmarks: Sequence[Point]) -> float:
    return max(1e-6, _dist(landmarks[WRIST], landmarks[MIDDLE_MCP]))


def _extended(tip: Point, pip: Point, wrist: Point) -> bool:
    return _dist(tip, wrist) > _dist(pip, wrist) * 1.08


def finger_states(landmarks: Sequence[Point]) -> Dict[str, bool]:
    wrist = landmarks[WRIST]
    states = {
        "index": _extended(landmarks[INDEX_TIP], landmarks[INDEX_PIP], wrist),
        "middle": _extended(landmarks[MIDDLE_TIP], landmarks[MIDDLE_PIP], wrist),
        "ring": _extended(landmarks[RING_TIP], landmarks[RING_PIP], wrist),
        "pinky": _extended(landmarks[PINKY_TIP], landmarks[PINKY_PIP], wrist),
    }
    states["thumb"] = _dist(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) / hand_scale(landmarks) > 1.35
    return {name: states[name] for name in FINGER_NAMES}


def gesture_name(fingers: Dict[str, bool]) -> str:
    thumb, index, middle, ring, pinky = (fingers[name] for name in FINGER_NAMES)
    if all((thumb, index, middle, ring, pinky)):
        return "open palm"
    if not any((thumb, index, middle, ring, pinky)):
        return "fist"
    if thumb and not any((index, middle, ring, pinky)):
        return "thumbs up"
    if index and middle and not ring and not pinky and not thumb:
        return "peace"
    if index and not any((thumb, middle, ring, pinky)):
        return "pointing"
    if thumb and pinky and not any((index, middle, ring)):
        return "call me"
    return "counting"


def count_fingers(landmarks: Sequence[Point]) -> HandCount:
    fingers = finger_states(landmarks)
    return HandCount(fingers_up=fingers, count=sum(fingers.values()), gesture=gesture_name(fingers))


def count_both_hands(landmarks_list: List[Sequence[Point]]) -> List[HandCount]:
    return [count_fingers(landmarks) for landmarks in landmarks_list]
