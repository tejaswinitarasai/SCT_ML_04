"""
predict.py — Run inference on a single image or a folder of images.

Usage:
    # Single image
    python src/predict.py --image path/to/hand.jpg --model models/gesture_model.keras

    # Batch folder
    python src/predict.py --image_dir path/to/folder/ --model models/gesture_model.keras
"""

import argparse
import os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

from utils import (
    extract_landmarks,
    normalize_landmarks,
    load_label_map,
    build_hands_detector,
    GESTURE_CLASSES,
)


def load_model(model_path: str):
    if model_path.endswith(".tflite"):
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return ("tflite", interpreter)
    else:
        model = tf.keras.models.load_model(model_path)
        return ("keras", model)


def predict_landmarks(model_obj, features: np.ndarray):
    kind, model = model_obj
    if kind == "tflite":
        input_details = model.get_input_details()
        output_details = model.get_output_details()
        model.set_tensor(input_details[0]["index"], features[np.newaxis].astype(np.float32))
        model.invoke()
        probs = model.get_tensor(output_details[0]["index"])[0]
    else:
        probs = model.predict(features[np.newaxis], verbose=0)[0]
    return probs


def predict_image(image_bgr, model_obj, hands_detector, label_map: dict, visualise: bool = True):
    """
    Predict gesture from a BGR image array.

    Returns:
        label (str), confidence (float), annotated image (np.ndarray or None)
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    landmarks = extract_landmarks(image_rgb, hands_detector)

    if landmarks is None:
        return None, 0.0, image_bgr

    features = normalize_landmarks(landmarks)
    probs = predict_landmarks(model_obj, features)
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    label = label_map.get(idx, str(idx))

    if visualise:
        vis = image_bgr.copy()
        results = hands_detector.process(image_rgb)
        if results.multi_hand_landmarks:
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(vis, hl, mp_hands.HAND_CONNECTIONS)

        text = f"{label}: {confidence:.2%}"
        color = (0, 200, 0) if confidence > 0.7 else (0, 165, 255)
        cv2.rectangle(vis, (5, 5), (len(text) * 13 + 10, 40), (0, 0, 0), -1)
        cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return label, confidence, vis

    return label, confidence, None


def run_single(image_path: str, model_path: str, label_map_path: str,
               output_path: str | None = None):
    label_map = load_label_map(label_map_path)
    model_obj = load_model(model_path)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    with build_hands_detector(static_mode=True) as detector:
        label, conf, vis = predict_image(img, model_obj, detector, label_map)

    if label is None:
        print("[RESULT] No hand detected in the image.")
        return

    print(f"[RESULT] Gesture: {label}  |  Confidence: {conf:.2%}")

    if vis is not None:
        if output_path:
            cv2.imwrite(output_path, vis)
            print(f"[INFO] Annotated image saved → {output_path}")
        else:
            cv2.imshow("Prediction", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def run_batch(image_dir: str, model_path: str, label_map_path: str):
    label_map = load_label_map(label_map_path)
    model_obj = load_model(model_path)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [f for f in os.listdir(image_dir) if os.path.splitext(f)[1].lower() in exts]

    correct = total = 0

    with build_hands_detector(static_mode=True) as detector:
        for fname in sorted(images):
            fpath = os.path.join(image_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            label, conf, _ = predict_image(img, model_obj, detector, label_map, visualise=False)
            total += 1
            print(f"{fname:40s}  →  {str(label):15s}  ({conf:.2%})")

    print(f"\n[DONE] Processed {total} images.")


def main():
    parser = argparse.ArgumentParser(description="Predict hand gestures from images.")
    parser.add_argument("--image", help="Path to a single image")
    parser.add_argument("--image_dir", help="Directory of images for batch prediction")
    parser.add_argument("--model", default="models/gesture_model.keras")
    parser.add_argument("--label_map", default="data/label_map.json")
    parser.add_argument("--output", help="Save annotated image to this path (single image only)")
    args = parser.parse_args()

    if args.image:
        run_single(args.image, args.model, args.label_map, args.output)
    elif args.image_dir:
        run_batch(args.image_dir, args.model, args.label_map)
    else:
        parser.error("Provide --image or --image_dir")


if __name__ == "__main__":
    main()