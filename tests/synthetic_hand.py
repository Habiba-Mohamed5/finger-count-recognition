"""Build fake but geometrically valid hands for unit tests.

The real model is not needed to test the gesture logic: what the logic reads is
relative distances between landmarks, so a hand built from a small skeleton is
enough, and it lets us test every finger combination deterministically.
"""
from __future__ import annotations

from typing import List, Sequence

Point = tuple


def make_hand(extended: Sequence[bool], thumb_extended: bool = False, scale: float = 0.2, rotate: float = 0.0) -> List[Point]:
    """Return 21 landmarks for a hand with the given fingers extended.

    extended is [index, middle, ring, pinky].
    """
    import math

    def rot(x, y):
        c, s = math.cos(rotate), math.sin(rotate)
        return x * c - y * s, x * s + y * c

    pts = [(0.0, 0.0, 0.0)] * 21
    wrist = (0.0, 0.0, 0.0)
    pts[0] = wrist

    # Thumb: 1..4 runs out to the side; the tip decides "extended".
    thumb_dir = (0.55 if thumb_extended else 0.25, -0.15 if thumb_extended else 0.05)
    for i, f in zip(range(1, 5), (0.25, 0.45, 0.7, 1.0)):
        x, y = rot(thumb_dir[0] * f * scale, thumb_dir[1] * f * scale)
        pts[i] = (x, y, 0.0)

    # Four fingers: knuckle, pip, dip, tip at increasing distance from the wrist.
    finger_specs = [(5, 6, 7, 8, -0.30), (9, 10, 11, 12, -0.10), (13, 14, 15, 16, 0.10), (17, 18, 19, 20, 0.30)]
    for (mcp, pip, dip, tip, x_off), is_up in zip(finger_specs, extended):
        pts[mcp] = rot(x_off * scale, -0.45 * scale) + (0.0,)
        if is_up:
            pts[pip] = rot(x_off * scale, -0.75 * scale) + (0.0,)
            pts[dip] = rot(x_off * scale, -0.95 * scale) + (0.0,)
            pts[tip] = rot(x_off * scale, -1.15 * scale) + (0.0,)
        else:
            # Curled: the tip comes back toward the palm, closer to the wrist than the PIP.
            pts[pip] = rot(x_off * scale, -0.70 * scale) + (0.0,)
            pts[dip] = rot(x_off * scale, -0.55 * scale) + (0.0,)
            pts[tip] = rot(x_off * scale, -0.40 * scale) + (0.0,)
    return pts
