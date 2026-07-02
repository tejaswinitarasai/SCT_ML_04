"""
model.py — MLP classifier architecture for hand gesture recognition.

The model takes a 63-dimensional landmark vector (21 keypoints × x,y,z)
and outputs a softmax probability over NUM_CLASSES gesture categories.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from utils import GESTURE_CLASSES, FEATURE_SIZE

NUM_CLASSES = len(GESTURE_CLASSES)


def build_mlp(
    input_size: int = FEATURE_SIZE,
    num_classes: int = NUM_CLASSES,
    hidden_units: tuple = (256, 128, 64),
    dropout_rate: float = 0.4,
    l2_reg: float = 1e-4,
) -> keras.Model:
    """
    Build a feed-forward MLP for gesture classification.

    Architecture:
        Input(63) → Dense(256) → BN → ReLU → Dropout
                  → Dense(128) → BN → ReLU → Dropout
                  → Dense(64)  → BN → ReLU → Dropout
                  → Dense(num_classes) → Softmax
    """
    inputs = keras.Input(shape=(input_size,), name="landmarks")
    x = inputs
    for units in hidden_units:
        x = layers.Dense(
            units,
            kernel_regularizer=regularizers.l2(l2_reg),
            use_bias=False,
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="gesture_mlp")
    return model


def build_lstm_model(
    input_size: int = FEATURE_SIZE,
    num_classes: int = NUM_CLASSES,
    sequence_length: int = 30,
    lstm_units: tuple = (128, 64),
    dropout_rate: float = 0.3,
) -> keras.Model:
    """
    LSTM model for sequence-based gesture recognition (video streams).

    Input shape: (batch, sequence_length, feature_size)
    """
    inputs = keras.Input(shape=(sequence_length, input_size), name="landmark_sequence")
    x = inputs
    for i, units in enumerate(lstm_units):
        return_seq = i < len(lstm_units) - 1
        x = layers.LSTM(units, return_sequences=return_seq, dropout=dropout_rate)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="gesture_lstm")
    return model


def compile_model(model: keras.Model, learning_rate: float = 1e-3) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model