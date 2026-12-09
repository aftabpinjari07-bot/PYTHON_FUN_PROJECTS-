
import random
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

try:
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
except ImportError as error:
    print("Library load nahi hui:", error)
    print("Fix: python -m pip install mediapipe")
    sys.exit(1)

FOLDER = Path(__file__).parent
HF = "https://huggingface.co/litert-community/"
GOOGLE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "hand_landmarker.task": [
        HF + "MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task",
        GOOGLE + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"],
    "selfie_segmenter.tflite": [
        HF + "MediaPipe-ImageSegmenter-Selfie-Square/resolve/main/selfie_segmenter.tflite",
        GOOGLE + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"],
}
WINDOW = "Shadow Clone Jutsu"
HOLD_SECONDS = 0.9

# Har clone: (daaye-baaye shift, size, upar shift, kitne frame der se hile)
# Shift screen ki chaudai/oonchai ka hissa hai. Door wale pehle likhe hain.
CLONES = [
    (-0.42, 0.62, 0.13, 12), (0.42, 0.62, 0.13, 14),
    (-0.20, 0.70, 0.12, 9), (0.20, 0.70, 0.12, 10),
    (-0.33, 0.86, 0.03, 5), (0.33, 0.86, 0.03, 6),
]
APPEAR_ORDER = [4, 5, 2, 3, 0, 1]      # paas wale clone pehle aate hain


def model_bytes(name):
    """Model sirf pehli baar download hota hai."""
    path = FOLDER / name
    if not path.exists():
        temporary = path.with_name(name + ".part")
        for url in MODELS[name]:
            try:
                print("Download ho raha hai:", name)
                urllib.request.urlretrieve(url, temporary)
                temporary.replace(path)
                break
            except OSError as error:
                print("Download fail:", error)
        else:
            print("\nBrowser se ye file download karke isi folder mein rakhein:")
            print(MODELS[name][0])
            sys.exit(1)
    return path.read_bytes()


def open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for index in (0, 1):
        for backend in backends:
            camera = cv2.VideoCapture(index, backend)
            if camera.isOpened() and camera.read()[0]:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                return camera
            camera.release()
    print("Camera nahi khula. Doosre camera apps band karein aur permission check karein.")
    sys.exit(1)


def hand_sign(points):
    """'jutsu', 'release' ya None. Ungli seedhi = nok kalai se zyada door."""
    wrist = points[0]

    def extended(tip, joint):
        return np.linalg.norm(points[tip] - wrist) > np.linalg.norm(points[joint] - wrist) * 1.15

    index, middle = extended(8, 6), extended(12, 10)
    ring, pinky = extended(16, 14), extended(20, 18)
    if index and middle and not ring and not pinky:
        return "jutsu"
    if index and middle and ring and pinky:
        return "release"
    return None


def move(image, dx, scale, dy):
    """Tasveer ko chhota karke khiskana (neeche-beech ke point se)."""
    height, width = image.shape[:2]
    matrix = np.float32([
        [scale, 0, width / 2 * (1 - scale) + dx * width],
        [0, scale, height * (1 - scale) - dy * height]])
    return cv2.warpAffine(image, matrix, (width, height))


def paste(background, person, mask):
    """mask 1 = person dikhe, 0 = background dikhe."""
    return cv2.blendLinear(person, background, mask, 1.0 - mask)


def add_smoke(puffs, x, y, size, now):
    for _ in range(14):
        puffs.append((x + random.uniform(-0.6, 0.6) * size,
                      y + random.uniform(-1.0, 1.0) * size,
                      random.uniform(0.35, 0.75) * size,
                      now + random.uniform(0, 0.1)))


def draw_smoke(frame, puffs, now):
    puffs[:] = [p for p in puffs if now - p[3] < 0.8]
    if not puffs:
        return frame
    alpha = np.zeros(frame.shape[:2], np.float32)
    for x, y, radius, born in puffs:
        age = max(0.0, now - born) / 0.8              # 0 = naya, 1 = khatam
        cv2.circle(alpha, (int(x), int(y - 40 * age)), int(radius * (0.6 + age)),
                   float((1 - age) * 0.95), -1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 9)
    smoke = np.full_like(frame, 232)
    return paste(frame, smoke, alpha)


def write(frame, text, position, size=0.7, colour=(255, 255, 255)):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_DUPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_DUPLEX, size, colour, 1, cv2.LINE_AA)


def main():
    hand_options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes("hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    segment_options = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes("selfie_segmenter.tflite")),
        running_mode=vision.RunningMode.VIDEO,
        output_confidence_masks=True, output_category_mask=False)

    camera = open_camera()
    history = deque(maxlen=20)       # purane frames: clones thoda der se hilte hain
    puffs, active, started = [], False, 0.0
    charge, charging_sign, shown = 0.0, None, 0
    start = previous = time.monotonic()
    stamp, wanted = -1, None
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    try:
        with vision.HandLandmarker.create_from_options(hand_options) as hands, \
                vision.ImageSegmenter.create_from_options(segment_options) as segmenter:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Camera se frame nahi mila.")
                    break
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                now = time.monotonic()
                dt, previous = min(now - previous, 0.1), now
                stamp = max(stamp + 1, int((now - start) * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                # 1. Haath ka sign pehchano
                result = hands.detect_for_video(image, stamp)
                signs = [hand_sign(np.array([(p.x * width, p.y * height) for p in hand]))
                         for hand in result.hand_landmarks]
                sign = "jutsu" if "jutsu" in signs else "release" if "release" in signs else None
                if (sign == "jutsu" and active) or (sign == "release" and not active):
                    sign = None
                if sign and sign == charging_sign:
                    charge += dt / HOLD_SECONDS
                else:
                    charge, charging_sign = 0.0, sign
                if charge >= 1:
                    wanted, charge = sign, 0.0

                # 2. Aapko background se alag karo
                masks = segmenter.segment_for_video(image, stamp).confidence_masks
                mask = np.squeeze(masks[-1].numpy_view()).astype(np.float32)
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height))
                mask = np.clip((mask - 0.3) / 0.4, 0, 1)          # saaf kinare
                mask = cv2.GaussianBlur(mask, (5, 5), 0)
                history.append((frame.copy(), mask))

                # 3. Jutsu shuru ya khatam
                if wanted == "jutsu" and not active:
                    active, started, shown = True, now, 0
                elif wanted == "release" and active:
                    for i in APPEAR_ORDER[:shown]:
                        dx, scale, dy, _ = CLONES[i]
                        add_smoke(puffs, width * (0.5 + dx), height * (0.65 - dy),
                                  width * 0.09 * scale, now)
                    active = False
                wanted = None

                # 4. Tasveer banao: background -> clones -> asli aap
                output = frame.copy()
                if active:
                    count = min(len(CLONES), int((now - started) / 0.18) + 1)
                    while shown < count:                           # naya clone = POOF
                        dx, scale, dy, _ = CLONES[APPEAR_ORDER[shown]]
                        add_smoke(puffs, width * (0.5 + dx), height * (0.65 - dy),
                                  width * 0.1 * scale, now)
                        shown += 1
                    visible = set(APPEAR_ORDER[:shown])
                    for i, (dx, scale, dy, delay) in enumerate(CLONES):
                        if i not in visible:
                            continue
                        old_frame, old_mask = history[max(0, len(history) - 1 - delay)]
                        shade = 0.7 + 0.3 * scale                  # door wale thode gehre
                        body = cv2.convertScaleAbs(move(old_frame, dx, scale, dy), alpha=shade)
                        output = paste(output, body, move(old_mask, dx, scale, dy))
                    output = paste(output, frame, mask)
                output = draw_smoke(output, puffs, now)

                # 5. Screen par likhai
                if charge > 0:
                    label = "CHAKRA..." if charging_sign == "jutsu" else "RELEASE..."
                    cv2.rectangle(output, (20, 60), (320, 78), (40, 40, 40), -1)
                    cv2.rectangle(output, (20, 60), (20 + int(300 * min(charge, 1)), 78),
                                  (0, 165, 255), -1)
                    write(output, label, (330, 76))
                if active and now - started < 2:
                    write(output, "KAGE BUNSHIN NO JUTSU!", (width // 2 - 260, 50), 1.2,
                          (0, 190, 255))
                write(output, "Do ungli: jutsu | Khuli hatheli: release | Space/X | S: photo | Q",
                      (15, height - 15), 0.55)
                cv2.imshow(WINDOW, output)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    wanted = "jutsu"
                elif key == ord("x"):
                    wanted = "release"
                elif key == ord("s"):
                    name = f"clone_{int(time.time())}.png"
                    (FOLDER / name).write_bytes(cv2.imencode(".png", output)[1].tobytes())
                    print("Saved:", name)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass