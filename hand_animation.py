"""Hand animation demo using webcam hand movement.

This script uses MediaPipe to detect a hand and draws a simple animation
at the tip of the index finger. Move your hand in front of the camera to
see the animated cursor and trail follow your finger.

Install dependencies with:
    pip install opencv-python mediapipe

Run with:
    python hand_animation.py
"""

from collections import deque
import math
import time
from typing import Deque, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

Point = Tuple[int, int]


def draw_animation(frame: "cv2.Mat", point: Optional[Point], frame_idx: int, trail: Deque[Point]) -> None:
    height, width = frame.shape[:2]
    if point is None:
        cv2.putText(
            frame,
            "Show your hand in the camera to animate",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return

    x, y = point
    radius = 24 + int(8 * math.sin(frame_idx * 0.12))
    hue = int((frame_idx * 3) % 180)
    hsv_color = np.uint8([[[hue, 255, 255]]])
    color = tuple(int(c) for c in cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0])

    if len(trail) > 1:
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            start = trail[i - 1]
            end = trail[i]
            trail_color = (
                int(color[0] * alpha + 20 * (1 - alpha)),
                int(color[1] * alpha + 20 * (1 - alpha)),
                int(color[2] * alpha + 20 * (1 - alpha)),
            )
            cv2.line(frame, start, end, trail_color, thickness=6)

    cv2.circle(frame, (x, y), radius, color, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (x, y), radius + 6, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
    cv2.putText(
        frame,
        "Wave your hand to animate",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def get_index_finger_tip(landmarks: "mp.framework.formats.landmark_pb2.NormalizedLandmarkList", width: int, height: int) -> Point:
    index_tip = landmarks.landmark[8]
    return int(index_tip.x * width), int(index_tip.y * height)


def run_hand_animation() -> None:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.5,
    )

    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open webcam. Make sure a camera is connected.")

    trail: Deque[Point] = deque(maxlen=24)
    frame_idx = 0
    last_time = time.time()

    while True:
        success, frame = capture.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        point: Optional[Point] = None
        if results.multi_hand_landmarks:
            point = get_index_finger_tip(results.multi_hand_landmarks[0], frame.shape[1], frame.shape[0])
            trail.append(point)
        elif trail:
            trail.append(trail[-1])

        draw_animation(frame, point, frame_idx, trail)

        fps = 1.0 / (time.time() - last_time) if frame_idx > 0 else 0.0
        last_time = time.time()
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Hand Animation", frame)
        frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_hand_animation()
