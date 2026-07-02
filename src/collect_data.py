"""
collect_data.py — Interactive webcam-based dataset collection tool.

Usage:
    python src/collect_data.py --gesture thumbs_up --samples 200

This script opens your webcam, detects your hand with MediaPipe, and saves
a cropped hand image each time you press SPACE. Press Q to quit.

Collected images are saved to:  data/gestures/<gesture_name>/XXXX.jpg
"""

import argparse
import os
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def collect(gesture_name: str, num_samples: int, output_dir: str):
    save_dir = os.path.join(output_dir, gesture_name)
    os.makedirs(save_dir, exist_ok=True)

    existing = len([f for f in os.listdir(save_dir) if f.endswith(".jpg")])
    count = existing
    target = existing + num_samples

    print(f"\n[INFO] Collecting '{gesture_name}' — need {num_samples} more samples (total target: {target})")
    print("[INFO] Press SPACE to capture | Press Q to quit\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Check your camera connection.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:
        while count < target:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            display = frame.copy()
            hand_detected = False

            if results.multi_hand_landmarks:
                hand_detected = True
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        display, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

            status_color = (0, 200, 0) if hand_detected else (0, 0, 200)
            status_text = "Hand detected" if hand_detected else "No hand"
            cv2.putText(display, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
            cv2.putText(display, f"Gesture: {gesture_name}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.putText(display, f"Captured: {count - existing} / {num_samples}", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(display, "SPACE=capture  Q=quit", (10, display.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Hand Gesture Data Collection", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("[INFO] Quit early.")
                break
            elif key == ord(" ") and hand_detected:
                fname = os.path.join(save_dir, f"{count:04d}.jpg")
                cv2.imwrite(fname, frame)
                count += 1
                print(f"  Saved {fname}  [{count - existing}/{num_samples}]")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Collected {count - existing} images for '{gesture_name}' → {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Collect hand gesture images from webcam.")
    parser.add_argument("--gesture", required=True,
                        help="Gesture label (e.g. thumbs_up, peace, fist)")
    parser.add_argument("--samples", type=int, default=200,
                        help="Number of new samples to capture (default: 200)")
    parser.add_argument("--output_dir", default="data/gestures",
                        help="Root directory for images (default: data/gestures)")
    args = parser.parse_args()

    collect(args.gesture, args.samples, args.output_dir)


if __name__ == "__main__":
    main()