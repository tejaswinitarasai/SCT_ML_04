import argparse
import os
import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from model import build_mlp, compile_model
from utils import GESTURE_CLASSES

keras = tf.keras


def load_dataset(path):
    data = np.load(path)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int32)

    print(f"[INFO] Dataset loaded: X={X.shape}, y={y.shape}")
    return X, y


def train(dataset_path, model_dir, epochs, batch_size, val_split):
    os.makedirs(model_dir, exist_ok=True)

    X, y = load_dataset(dataset_path)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_split,
        random_state=42,
        stratify=y
    )

    print(f"[INFO] Train: {len(X_train)} | Val: {len(X_val)}")

    model = build_mlp()
    model = compile_model(model)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(model_dir, "gesture_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    print("\n[RESULT] Training finished")
    print("Best Val Accuracy:", max(history.history["val_accuracy"]))

    y_pred = np.argmax(model.predict(X_val), axis=1)

    print("\nCONFUSION MATRIX:")
    print(confusion_matrix(y_val, y_pred))

    present_classes = sorted(set(y_val) | set(y_pred))
    present_labels = [GESTURE_CLASSES[i] for i in present_classes]

    report = classification_report(
        y_val,
        y_pred,
        labels=present_classes,
        target_names=present_labels,
        output_dict=True
    )

    report_path = os.path.join(model_dir, "classification_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        y_val,
        y_pred,
        labels=present_classes,
        target_names=present_labels
    ))

    print("\n[DONE] Model saved successfully!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset.npz")
    parser.add_argument("--model_dir", default="models/")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_split", type=float, default=0.2)

    args = parser.parse_args()

    train(
        args.dataset,
        args.model_dir,
        args.epochs,
        args.batch_size,
        args.val_split
    )


if __name__ == "__main__":
    main()