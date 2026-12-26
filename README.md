# Finger Count Recognition

Count the fingers a hand is holding up, from a webcam or a photo, using
MediaPipe hand landmarks and a small set of geometry rules.

![demo](demo_output/demo_grid.png)

The grid is produced by `python count_fingers.py --demo`: six synthetic hands
(zero to five fingers) run through the real classifier and renderer. Each
fingertip is marked green when the classifier counts it and red when it does
not, so a wrong count is visible instead of hidden. There is no camera and no
photo of a person in that image; the input is a hand template.

## What it does

- Detects up to two hands per frame and counts the fingers on each.
- Names the gesture when it is a common one: fist, thumbs up, peace, pointing,
  call me, open palm, counting.
- Draws the skeleton with per-finger colouring, a large count, and a running
  total for both hands.
- Runs on an image, a folder, a webcam window, or a synthetic demo grid.

## How the count is decided

Every rule is rotation invariant, because a hand in front of a camera is never
upright:

- **Four fingers**: extended when the fingertip is farther from the wrist than
  the PIP joint (the middle knuckle), measured against the hand's own size.
- **Thumb**: no comparable PIP joint, so it is judged by how far its tip travels
  from the pinky knuckle, relative to the wrist-to-middle-knuckle distance. The
  1.35 threshold was checked on 21 real hand photos covering open palm, fist,
  peace sign, pointing, thumbs up and the OK sign. Those photos are not
  committed.

That is the whole model. No training, no dataset, no accuracy claim beyond the
unit tests and those 21 photos.

## Run it

```bash
pip install -r requirements.txt

python count_fingers.py --demo                      # the grid above
python count_fingers.py --image my_hand.jpg         # one photo
python count_fingers.py --dir photos/ --json out.json
python count_fingers.py --source 0                  # webcam window, press q
```

The model file (`models/hand_landmarker.task`, ~7.8 MB) is downloaded on first
use.

### On a phone (Google Colab)

`colab/Finger_Count.ipynb` installs the dependencies, runs the synthetic demo,
lets you upload a photo, and can grab a frame from the browser camera.

## Results and limits

- The six synthetic hands in the grid are all counted correctly (the tests
  assert the same thing, plus rotation invariance).
- Two hands at once are supported, and the total is reported separately from
  each hand's count.
- **The thumb is the weak point.** Foreshortening, a hand at an angle to the
  camera, or a thumb held against the palm can flip it. The 1.35 threshold is a
  single number, not a learned decision boundary.
- **No temporal smoothing.** A live video will flicker on borderline frames; a
  majority vote over recent frames would fix that (the air-canvas repo in this
  account does exactly that).
- **Counting only.** It does not recognise sign language or arbitrary hand
  poses.

## Project layout

```
finger_count/
  hand_tracker.py   MediaPipe Tasks wrapper: model download, detection, Hand dataclass
  counting.py       landmark geometry -> finger states -> count -> gesture name
  synthetic.py      hand template for the demo and the tests (no camera needed)
count_fingers.py    CLI: images, folders, webcam, demo grid
tests/              pytest suite
colab/              Colab notebook
demo_output/        committed demo grid
```

## Tests

```bash
python -m pytest tests -q
```

They check the count for every synthetic hand from zero to five, the gesture
names, and that rotating the same hand by up to 180 degrees does not change the
answer.

## Credit

Hand tracking: [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (Google, Apache 2.0).
