"""
generate_synthetic_data.py — Generate synthetic landmark data for quick testing.

This script creates a small synthetic dataset (no webcam or images required)
so you can verify the full pipeline works before collecting real data.

Usage:
    python src/generate_synthetic_data.py --samples_per_class 100 --output data/dataset.npz
"""

import argparse
import os
import numpy as np
from utils import GESTURE_CLASSES, FEATURE_SIZE, save_label_map


def make_gesture_prototype(gesture_idx: int) -> np.ndarray:
    """
    Return a rough normalised landmark vector for each gesture class.
    These are heuristic prototypes — real variability is added on top.
    """
    base = np.zeros(FEATURE_SIZE)

    if gesture_idx == 0:  # thumbs_up — thumb extended upward
        base[3 * 4] = 0.0
        base[3 * 4 + 1] = -0.8
    elif gesture_idx == 1:  # thumbs_down — thumb extended downward
        base[3 * 4] = 0.0
        base[3 * 4 + 1] = 0.8
    elif gesture_idx == 2:  # peace — index + middle extended
        base[3 * 8 + 1] = -0.7
        base[3 * 12 + 1] = -0.7
    elif gesture_idx == 3:  # fist — all fingers curled (near origin)
        pass  # all close to zero
    elif gesture_idx == 4:  # open_hand — all five tips spread
        for tip in [4, 8, 12, 16, 20]:
            base[3 * tip + 1] = -0.7 + (tip - 4) * 0.05
    elif gesture_idx == 5:  # point_up — only index extended
        base[3 * 8 + 1] = -0.8
    elif gesture_idx == 6:  # ok — thumb + index form circle
        base[3 * 4] = 0.3
        base[3 * 4 + 1] = -0.3
        base[3 * 8] = 0.3
        base[3 * 8 + 1] = -0.3
    elif gesture_idx == 7:  # rock — index + pinky extended
        base[3 * 8 + 1] = -0.7
        base[3 * 20 + 1] = -0.7

    return base


def generate(samples_per_class: int, output_path: str, noise_std: float = 0.08, seed: int = 42):
    rng = np.random.default_rng(seed)
    all_X, all_y = [], []

    for idx, gesture in enumerate(GESTURE_CLASSES):
        proto = make_gesture_prototype(idx)
        samples = proto + rng.normal(0, noise_std, size=(samples_per_class, FEATURE_SIZE))
        all_X.append(samples.astype(np.float32))
        all_y.extend([idx] * samples_per_class)
        print(f"  Generated {samples_per_class} samples for '{gesture}'")

    X = np.vstack(all_X)
    y = np.array(all_y, dtype=np.int32)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(output_path, X=X, y=y)

    label_map_path = os.path.join(os.path.dirname(output_path), "label_map.json")
    save_label_map(label_map_path)

    print(f"\n[DONE] Synthetic dataset saved → {output_path}")
    print(f"       Total samples: {len(y)}  |  Classes: {len(GESTURE_CLASSES)}")
    print(f"       Feature size : {X.shape[1]}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic hand gesture data.")
    parser.add_argument("--samples_per_class", type=int, default=200)
    parser.add_argument("--output", default="data/dataset.npz")
    parser.add_argument("--noise_std", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate(args.samples_per_class, args.output, args.noise_std, args.seed)


if __name__ == "__main__":
    main()