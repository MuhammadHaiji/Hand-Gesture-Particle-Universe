"""
hand_tracker.py
Deteksi tangan pakai MediaPipe Tasks API (HandLandmarker) — API baru,
karena API lama `mp.solutions.hands` sudah dihapus di mediapipe versi baru.

Model detector (hand_landmarker.task) otomatis didownload sekali saja
saat pertama kali dijalankan, lalu disimpan di folder project ini.

Modes:
    fist   -> love (tulisan "I LOVE YOU")
    index  -> saturn
    peace  -> cloud (awan partikel biru)
    open   -> heart
"""

import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# Pasangan index landmark (0-20) yang digambar sebagai garis rangka tangan
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # jempol
    (0, 5), (5, 6), (6, 7), (7, 8),          # telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),     # tengah
    (9, 13), (13, 14), (14, 15), (15, 16),   # manis
    (13, 17), (17, 18), (18, 19), (19, 20),  # kelingking
    (0, 17),                                  # telapak
]


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model hand_landmarker.task (sekali saja, ~10MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Selesai mengunduh model.")


class HandTracker:
    SHAPE_CLOUD = "cloud"
    SHAPE_SATURN = "saturn"
    SHAPE_LOVE = "love"
    SHAPE_GALAXY = "galaxy"
    SHAPE_HEART = "heart"

    def __init__(self, num_hands=1, detection_conf=0.6, tracking_conf=0.6):
        _ensure_model()
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def _finger_states(self, landmarks, handedness_label):
        """Return [thumb, index, middle, ring, pinky] as 1 (extended) or 0 (folded)."""
        fingers = []

        if handedness_label == "Right":
            fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
        else:
            fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

        for tip_id in (8, 12, 16, 20):
            fingers.append(1 if landmarks[tip_id].y < landmarks[tip_id - 2].y else 0)

        return fingers

    def _draw_landmarks(self, frame, landmarks):
        h, w = frame.shape[:2]
        pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        for x, y in pts:
            cv2.circle(frame, (x, y), 4, (0, 100, 255), -1)

    def process(self, frame):
        """
        frame: BGR image dari cv2.VideoCapture (sudah di-flip untuk selfie view).
        Return (mode_or_None, frame_dengan_landmark_digambar).
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp_ms += 33  # asumsi ~30fps antar frame
        result = self.detector.detect_for_video(mp_image, self._timestamp_ms)

        mode = None

        if result.hand_landmarks:
            for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                self._draw_landmarks(frame, landmarks)

                label = handedness[0].category_name  # "Left" / "Right"
                thumb, index, middle, ring, pinky = self._finger_states(landmarks, label)
                total = thumb + index + middle + ring + pinky

                # Jempol paling gampang salah deteksi, jadi 4 jari lain yang
                # jadi penentu utama mode; jempol cuma dipakai untuk "open".
                if index == 0 and middle == 0 and ring == 0 and pinky == 0:
                    mode = self.SHAPE_LOVE      # kepal -> love
                elif index == 1 and middle == 0 and ring == 0 and pinky == 0:
                    mode = self.SHAPE_SATURN
                elif index == 1 and middle == 1 and ring == 0 and pinky == 0:
                    mode = self.SHAPE_CLOUD     # peace -> cloud
                elif total >= 4:
                    mode = self.SHAPE_HEART    # telapak terbuka -> heart

        return mode, frame

    def close(self):
        self.detector.close()
