import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finger_count.counting import count_fingers, gesture_name  # noqa: E402
from finger_count.synthetic import synthetic_hand  # noqa: E402


@pytest.mark.parametrize('fingers', [0, 1, 2, 3, 4, 5])
def test_counts_every_synthetic_hand(fingers):
    _, hand = synthetic_hand(fingers)
    assert count_fingers(hand.landmarks).count == fingers


def test_gesture_names():
    _, fist = synthetic_hand(0)
    _, palm = synthetic_hand(5)
    assert count_fingers(fist.landmarks).gesture == 'fist'
    assert count_fingers(palm.landmarks).gesture == 'open palm'


def test_rotation_does_not_change_the_count():
    for degrees in (30, 90, 150, 180):
        _, hand = synthetic_hand(3)
        angle = math.radians(degrees)
        rotated = []
        for x, y, z in hand.landmarks:
            cx, cy = x - 0.5, y - 0.5
            rotated.append((0.5 + cx * math.cos(angle) - cy * math.sin(angle),
                            0.5 + cx * math.sin(angle) + cy * math.cos(angle), z))
        assert count_fingers(rotated).count == 3, degrees


def test_fingers_up_flags_match_the_count():
    _, hand = synthetic_hand(2)
    result = count_fingers(hand.landmarks)
    assert result.count == sum(result.fingers_up.values())
    assert result.count == 2
