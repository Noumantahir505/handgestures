"""
Required Libraries:
pip install opencv-python mediapipe numpy pycaw==20220416 screen-brightness-control comtypes
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
import screen_brightness_control as sbc

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


# -------------------------
# Initialize Volume Control
# -------------------------
def initialize_volume():
    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(
        IAudioEndpointVolume._iid_,
        CLSCTX_ALL,
        None
    )
    volume = cast(interface, POINTER(IAudioEndpointVolume))
    vol_range = volume.GetVolumeRange()
    min_vol = vol_range[0]
    max_vol = vol_range[1]
    return volume, min_vol, max_vol


# -------------------------
# Finger Detection
# -------------------------
def get_finger_state(landmarks):
    fingers = []

    # Thumb
    if landmarks[4].x < landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    tips = [8, 12, 16, 20]
    for tip in tips:
        if landmarks[tip].y < landmarks[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


# -------------------------
# Draw UI Bar
# -------------------------
def draw_bar(frame, percent, position, color, label):
    x, y = position
    bar_height = 300
    bar_width = 30

    filled = int(np.interp(percent, [0, 100], [bar_height, 0]))

    cv2.rectangle(frame, (x, y),
                  (x + bar_width, y + bar_height),
                  (255, 255, 255), 2)

    cv2.rectangle(frame,
                  (x, y + filled),
                  (x + bar_width, y + bar_height),
                  color, cv2.FILLED)

    cv2.putText(frame, f"{label}: {int(percent)}%",
                (x - 20, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2)


# -------------------------
# Main Program
# -------------------------
def main():

    try:
        volume, min_vol, max_vol = initialize_volume()
    except Exception as e:
        print("Volume initialization error:", e)
        return

    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Webcam not detected.")
            return
    except:
        print("Camera error.")
        return

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1)
    mp_draw = mp.solutions.drawing_utils

    prev_time = 0
    smooth_vol = 0
    smooth_brightness = 0

    lock_mode = False
    lock_start_time = 0
    lock_delay = 3

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            for handLms, handedness in zip(results.multi_hand_landmarks,
                                           results.multi_handedness):

                label = handedness.classification[0].label
                mp_draw.draw_landmarks(frame, handLms,
                                       mp_hands.HAND_CONNECTIONS)

                h, w, c = frame.shape
                landmarks = handLms.landmark

                x1, y1 = int(landmarks[4].x * w), int(landmarks[4].y * h)
                x2, y2 = int(landmarks[8].x * w), int(landmarks[8].y * h)

                cv2.circle(frame, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(frame, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

                distance = math.hypot(x2 - x1, y2 - y1)

                fingers = get_finger_state(landmarks)
                total_fingers = sum(fingers)

                # -------- Lock System --------
                if total_fingers == 0:
                    if lock_start_time == 0:
                        lock_start_time = time.time()
                    elif time.time() - lock_start_time > lock_delay:
                        lock_mode = not lock_mode
                        lock_start_time = 0
                else:
                    lock_start_time = 0

                if lock_mode:
                    cv2.putText(frame, "LOCKED",
                                (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 3)
                else:

                    # -------- Volume (Right Hand) --------
                    if label == "Right":
                        vol_percent = np.interp(distance, [20, 200], [0, 100])
                        vol_percent = np.clip(vol_percent, 0, 100)

                        smooth_vol = smooth_vol * 0.8 + vol_percent * 0.2
                        system_vol = np.interp(
                            smooth_vol, [0, 100], [min_vol, max_vol]
                        )

                        volume.SetMasterVolumeLevel(system_vol, None)

                    # -------- Brightness (Left Hand) --------
                    elif label == "Left":
                        bright_percent = np.interp(distance, [20, 200], [0, 100])
                        bright_percent = np.clip(bright_percent, 0, 100)

                        smooth_brightness = (
                            smooth_brightness * 0.8 + bright_percent * 0.2
                        )

                        try:
                            sbc.set_brightness(int(smooth_brightness))
                        except:
                            pass

                cv2.putText(frame, f"Active Hand: {label}",
                            (350, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 255), 2)

        # -------- Draw Bars --------
        draw_bar(frame, smooth_vol, (50, 150),
                 (0, 255, 0), "Volume")
        draw_bar(frame, smooth_brightness, (120, 150),
                 (255, 255, 0), "Brightness")

        # -------- FPS --------
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {int(fps)}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)

        cv2.imshow("Hand Gesture Controller", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
