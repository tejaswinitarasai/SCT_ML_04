"""
inference_video.py — Real-time hand gesture recognition on webcam or video file.

Usage:
    # Webcam (default)
    python src/inference_video.py --model models/gesture_model.keras

    # Video file
    python src/inference_video.py --source path/to/video.mp4 --model models/gesture_model.keras

    # Save output video
    python src/inference_video.py --model models/gesture_model.keras --output out.mp4

Controls:
    Q  — quit
    S  — save screenshot
    R  — toggle recording on/off
"""

import argparse
import os
import time
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

from utils import (
    extract_landmarks,
    normalize_landmarks,
    load_label_map,
    build_hands_detector,
    GESTURE_CLASSES,
)


SMOOTHING_WINDOW = 10
CONFIDENCE_THRESHOLD = 0.65


def load_model(model_path: str):
    if model_path.endswith(".tflite"):
        interp = tf.lite.Interpreter(model_path=model_path)
        interp.allocate_tensors()
        return ("tflite", interp)
    return ("keras", tf.keras.models.load_model(model_path))


def predict_probs(model_obj, features: np.ndarray) -> np.ndarray:
    kind, model = model_obj
    if kind == "tflite":
        inp = model.get_input_details()
        out = model.get_output_details()
        model.set_tensor(inp[0]["index"], features[np.newaxis].astype(np.float32))
        model.invoke()
        return model.get_tensor(out[0]["index"])[0]
    return model.predict(features[np.newaxis], verbose=0)[0]


def draw_overlay(frame, label: str, confidence: float, fps: float,
                 history: list, hand_landmarks=None):
    h, w = frame.shape[:2]

    # Draw landmarks
    if hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Gesture label + confidence
    color = (0, 220, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 140, 255)
    cv2.putText(frame, f"{label}", (15, 42),
                cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
    conf_text = f"{confidence:.0%}"
    cv2.putText(frame, conf_text, (w - 90, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    # Confidence bar
    bar_x, bar_y, bar_w, bar_h = w - 200, 20, 100, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill = int(bar_w * confidence)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), color, -1)

    # Controls hint
    cv2.putText(frame, "Q=quit  S=screenshot  R=record", (w - 320, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    return frame


def run(source, model_path: str, label_map_path: str, output_path: str | None):
    label_map = load_label_map(label_map_path)
    model_obj = load_model(model_path)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    prob_buffer = deque(maxlen=SMOOTHING_WINDOW)
    label, confidence = "Initializing...", 0.0

    prev_time = time.time()
    screenshot_idx = 0
    recording = output_path is not None

    with build_hands_detector(static_mode=False, max_hands=1,
                               min_detection_confidence=0.6) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if isinstance(source, int):
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            detected_lm = None
            if results.multi_hand_landmarks:
                landmarks = extract_landmarks(rgb, hands)
                if landmarks is not None:
                    features = normalize_landmarks(landmarks)
                    probs = predict_probs(model_obj, features)
                    prob_buffer.append(probs)
                    smoothed = np.mean(prob_buffer, axis=0)
                    idx = int(np.argmax(smoothed))
                    confidence = float(smoothed[idx])
                    label = label_map.get(idx, str(idx))
                    detected_lm = results.multi_hand_landmarks[0]
            else:
                prob_buffer.clear()
                label = "No hand"
                confidence = 0.0

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            frame = draw_overlay(frame, label, confidence, fps, [],
                                 hand_landmarks=detected_lm)

            if recording and writer:
                writer.write(frame)

            if recording:
                cv2.putText(frame, "● REC", (width - 80, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            cv2.imshow("Hand Gesture Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("s"):
                ss_path = f"screenshot_{screenshot_idx:03d}.jpg"
                cv2.imwrite(ss_path, frame)
                print(f"[INFO] Screenshot saved → {ss_path}")
                screenshot_idx += 1
            elif key == ord("r"):
                if writer is None:
                    rec_path = f"recording_{int(time.time())}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(rec_path, fourcc, fps_in, (width, height))
                    recording = True
                    print(f"[INFO] Recording started → {rec_path}")
                else:
                    recording = not recording
                    print(f"[INFO] Recording {'ON' if recording else 'PAUSED'}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[DONE] Video inference complete.")


def main():
    parser = argparse.ArgumentParser(description="Real-time hand gesture recognition.")
    parser.add_argument("--source", default=0,
                        help="Video source: 0 for webcam (default), or path to video file")
    parser.add_argument("--model", default="models/gesture_model.keras")
    parser.add_argument("--label_map", default="data/label_map.json")
    parser.add_argument("--output", help="Save annotated output video to this path")
    args = parser.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    run(source, args.model, args.label_map, args.output)


if __name__ == "__main__":
    main()