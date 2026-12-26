#!/usr/bin/env python3
"""Count the fingers a hand is holding up.

    python count_fingers.py --image hand.jpg
    python count_fingers.py --dir photos/ --json out.json
    python count_fingers.py --source 0                # webcam window
    python count_fingers.py --demo                    # synthetic hands, 0 to 5

Every detected hand gets a big count, its gesture name, and a per-finger
skeleton that shows which fingers the classifier thinks are up.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List

import cv2
import numpy as np

from finger_count.counting import FINGER_NAMES, count_fingers
from finger_count.hand_tracker import HAND_CONNECTIONS, Hand, HandTracker
from finger_count.synthetic import synthetic_hand, synthetic_sequence

TIP_INDICES = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}


def draw_hand(frame, hand: Hand, count) -> None:
    height, width = frame.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y, _ in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (240, 240, 240), 2, cv2.LINE_AA)
    for name in FINGER_NAMES:
        tip = points[TIP_INDICES[name]]
        color = (80, 220, 80) if count.fingers_up[name] else (90, 90, 200)
        cv2.circle(frame, tip, 11, color, -1, cv2.LINE_AA)
        cv2.circle(frame, tip, 11, (20, 20, 20), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_badge(frame, count, origin=(24, 90)) -> None:
    text = str(count.count)
    x, y = origin
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 0, 0), 12, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (80, 220, 80), 4, cv2.LINE_AA)
    cv2.putText(frame, count.gesture, (x + 4, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)


def process(image, tracker: HandTracker):
    hands = tracker.detect(image)
    counts = [count_fingers(hand.landmarks) for hand in hands]
    canvas = image.copy()
    for hand, count in zip(hands, counts):
        draw_hand(canvas, hand, count)
    if counts:
        draw_badge(canvas, counts[0])
    total = sum(count.count for count in counts)
    cv2.putText(canvas, f"hands: {len(hands)}  total fingers: {total}", (24, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
    return canvas, hands, counts


def demo_grid(tracker_path: str = "") -> np.ndarray:
    """Six synthetic hands, zero to five fingers, run through the real classifier."""
    tiles = []
    for target in range(6):
        image, hand = synthetic_hand(fingers=target)
        count = count_fingers(hand.landmarks)
        draw_hand(image, hand, count)
        draw_badge(image, count)
        status = "ok" if count.count == target else f"expected {target}"
        cv2.putText(image, status, (24, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (80, 220, 80) if status == "ok" else (90, 90, 200), 2, cv2.LINE_AA)
        tiles.append(image)
    top = np.hstack(tiles[:3])
    bottom = np.hstack(tiles[3:])
    return np.vstack([top, bottom])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="*", default=[])
    ap.add_argument("--dir", default="")
    ap.add_argument("--source", default="")
    ap.add_argument("--demo", action="store_true", help="render synthetic hands 0-5 into demo_output/demo_grid.png")
    ap.add_argument("--out-dir", default="demo_output")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.demo:
        grid = demo_grid()
        path = os.path.join(args.out_dir, "demo_grid.png")
        cv2.imwrite(path, grid)
        print(path)
        return 0

    tracker = HandTracker(num_hands=2)

    if args.source:
        capture = cv2.VideoCapture(int(args.source))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            canvas, _, _ = process(frame, tracker)
            cv2.imshow("finger count - press q", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        capture.release()
        cv2.destroyAllWindows()
        return 0

    paths: List[str] = list(args.image)
    if args.dir:
        paths.extend(sorted(os.path.join(args.dir, name) for name in os.listdir(args.dir)
                            if name.lower().endswith((".jpg", ".jpeg", ".png"))))
    if not paths:
        raise SystemExit("give --image, --dir, --source or --demo")

    report = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            print(f"skipping {path}")
            continue
        canvas, hands, counts = process(image, tracker)
        stem = os.path.splitext(os.path.basename(path))[0]
        output = os.path.join(args.out_dir, f"{stem}_count.png")
        cv2.imwrite(output, canvas)
        report.append({
            "image": path,
            "hands": [count.as_dict() for count in counts],
            "total": sum(count.count for count in counts),
            "output": output,
        })
        summary = ", ".join(f"{c.count} ({c.gesture})" for c in counts) or "no hand"
        print(f"{path}: {summary} -> {output}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
