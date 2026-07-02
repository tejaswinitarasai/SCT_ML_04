import json
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands

GESTURE_CLASSES = [
    "thumbs_up",
    "thumbs_down",
    "peace",
    "fist",
    "open_hand",
    "point_up",
    "ok",
    "rock"
]

NUM_LANDMARKS = 21
NUM_COORDS = 3
FEATURE_SIZE = NUM_LANDMARKS * NUM_COORDS  # 63


def extract_landmarks(image_rgb, hands_detector):
    results = hands_detector.process(image_rgb)

    if not results.multi_hand_landmarks:
        return None

    hand = results.multi_hand_landmarks[0]

    coords = []
    for lm in hand.landmark:
        coords.extend([lm.x, lm.y, lm.z])

    return np.array(coords, dtype=np.float32)


def normalize_landmarks(landmarks):
    coords = landmarks.reshape(NUM_LANDMARKS, NUM_COORDS).copy()

    # Wrist as origin
    origin = coords[0].copy()
    coords -= origin

    # Scale
    scale = np.max(np.abs(coords))
    if scale > 0:
        coords /= scale

    return coords.flatten()


def class_index(label):
    return GESTURE_CLASSES.index(label)


def class_label(index):
    return GESTURE_CLASSES[index]


def save_label_map(path):
    label_map = {i: label for i, label in enumerate(GESTURE_CLASSES)}
    with open(path, "w") as f:
        json.dump(label_map, f, indent=2)


def load_label_map(path):
    with open(path, "r") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def build_hands_detector(static_mode=True, max_hands=1, min_detection_confidence=0.5):
    return mp_hands.Hands(
        static_image_mode=static_mode,
        max_num_hands=max_hands,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=0.5
    )