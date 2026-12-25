"""Two-hand Cat's Cradle. T switches to fingertip trail, Q or Esc exits."""
from collections import deque
from pathlib import Path
import sys


import cv2
import numpy as np
from jutsu_models.mp_palmdet import MPPalmDet
from jutsu_models.mp_handpose import MPHandPose

TITLE = "Cat's Cradle"
MODELS = Path(__file__).resolve().parent / "jutsu_models"
TIPS = [4, 8, 12, 16, 20]


def detect(frame, palms, poses):
    hands = []
    for palm in palms.infer(frame)[:2]:
        pose = poses.infer(frame, palm)
        if pose is not None:
            hands.append(pose[4:67].reshape(21, 3)[TIPS, :2])
    return sorted(hands, key=lambda hand: hand[:, 0].mean())


def draw(frame, hands, trail, trail_mode):
    ink = np.zeros_like(frame)
    points = [np.rint(h).astype(np.int32) for h in hands]
    if trail_mode:
        if points:
            trail.append(tuple(points[0][1]))
        else:
            trail.clear()
        for i in range(1, len(trail)):
            cv2.line(ink, trail[i-1], trail[i], (245, 160, 255),
                     1 + i // 4, cv2.LINE_AA)
        if trail:
            cv2.circle(ink, trail[-1], 14, (255, 255, 255), -1, cv2.LINE_AA)
    else:
        if len(points) == 2:
            left, right = points
            for i in range(4):
                for a, b in ((left[i], right[i+1]), (right[i], left[i+1])):
                    cv2.line(ink, a, b, (245, 210, 95), 2, cv2.LINE_AA)
            for i in (0, 4):
                cv2.line(ink, left[i], right[i], (155, 200, 255), 2, cv2.LINE_AA)
        for hand in points:
            for tip in hand:
                cv2.circle(ink, tip, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(ink, tip, 9, (245, 210, 95), 1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(cv2.resize(ink, None, fx=.5, fy=.5), (11, 11), 0)
    cv2.addWeighted(frame, .76, cv2.resize(glow, (frame.shape[1], frame.shape[0])), 1.6, 0, frame)
    cv2.add(frame, ink, frame)
    if len(hands) < (1 if trail_mode else 2):
        hint = "Show one hand" if trail_mode else "Show both palms with fingers spread"
        cv2.putText(frame, hint, (18, 35), 0, .68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "T: switch effect    Q: quit", (18, frame.shape[0]-18),
                0, .52, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    palms = MPPalmDet(str(MODELS / "palm_detection_mediapipe_2023feb.onnx"))
    poses = MPHandPose(str(MODELS / "handpose_estimation_mediapipe_2023feb.onnx"), confThreshold=.6)
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)
    previous, trail, trail_mode = [], deque(maxlen=24), False
    first = True
    try:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Could not read webcam.")
            frame = cv2.flip(frame, 1)
            hands = detect(frame, palms, poses)
            if len(hands) == len(previous):
                hands = [.68*h + .32*p for h, p in zip(hands, previous)]
            previous = hands
            draw(frame, hands, trail, trail_mode)
            cv2.imshow(TITLE, frame)
            if first:
                print("Preview ready", flush=True)
                first = False
            key = cv2.waitKey(1) & 255
            if key in (27, 81, 113) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (84, 116):
                trail_mode = not trail_mode
                trail.clear()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
