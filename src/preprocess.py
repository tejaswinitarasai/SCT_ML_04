"""
preprocess.py — Extract MediaPipe landmarks from all collected images
                and save a ready-to-train .npz dataset.

Usage:
    python src/preprocess.py --data_dir data/gestures --output data/dataset.npz

Output:
    data/dataset.npz  containing arrays:
        X  — shape (N, 63)  normalised landmark features
        y  — shape (N,)     integer class labels
    data/label_map.json — mapping from int → gesture name
"""

import argparse
import os
import cv2
import numpy as np
from tqdm import tqdm

from utils import (
    extract_landmarks,
    normalize_landmarks,
    class_index,
    save_label_map,
    build_hands_detector,
    GESTURE_CLASSES,
)


def process_directory(data_dir: str, output_path: str):
    label_map_path = os.path.join(os.path.dirname(output_path), "label_map.json")

    all_X, all_y = [], []
    skipped = 0
    total = 0

    with build_hands_detector(static_mode=True) as detector:
        for gesture in GESTURE_CLASSES:
            gesture_dir = os.path.join(data_dir, gesture)
            if not os.path.isdir(gesture_dir):
                print(f"[WARN] No directory for gesture '{gesture}', skipping.")
                continue

            images = [f for f in os.listdir(gesture_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if not images:
                print(f"[WARN] No images found in {gesture_dir}, skipping.")
                continue

            label_idx = class_index(gesture)
            print(f"[INFO] Processing '{gesture}' — {len(images)} images ...")

            for fname in tqdm(images, desc=gesture, leave=False):
                fpath = os.path.join(gesture_dir, fname)
                img_bgr = cv2.imread(fpath)
                if img_bgr is None:
                    skipped += 1
                    continue

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                landmarks = extract_landmarks(img_rgb, detector)
                if landmarks is None:
                    skipped += 1
                    continue

                features = normalize_landmarks(landmarks)
                all_X.append(features)
                all_y.append(label_idx)
                total += 1

    if not all_X:
        raise RuntimeError(
            "No landmarks could be extracted. "
            "Check that your data/gestures/ directories contain valid images."
        )

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)

    np.savez_compressed(output_path, X=X, y=y)
    save_label_map(label_map_path)

    print(f"\n[DONE] Dataset saved → {output_path}")
    print(f"       Total samples : {total}")
    print(f"       Skipped       : {skipped}")
    print(f"       Feature shape : {X.shape}")
    print(f"       Classes       : {np.unique(y)}")


def main():
    parser = argparse.ArgumentParser(description="Extract landmark features from collected images.")
    parser.add_argument("--data_dir", default="data/gestures",
                        help="Root folder containing one subfolder per gesture")
    parser.add_argument("--output", default="data/dataset.npz",
                        help="Path to save the processed dataset")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    process_directory(args.data_dir, args.output)


if __name__ == "__main__":
    main()
