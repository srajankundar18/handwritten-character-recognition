
"""
Convolutional Neural Network (CNN) architecture builder.

Reusable for MNIST (10 classes) and EMNIST (47 classes).
"""

import tensorflow as tf


def build_cnn_model(
    input_shape: tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 10,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Build and compile a 2-block CNN for handwritten character recognition.
    """

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape, name="input_image"),

            # Feature Extraction Block 1
            tf.keras.layers.Conv2D(
                filters=32,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_1",
            ),
            tf.keras.layers.BatchNormalization(name="bn_1"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_1"),

            # Feature Extraction Block 2
            tf.keras.layers.Conv2D(
                filters=64,
                kernel_size=(3, 3),
                padding="same",
                activation="relu",
                name="conv_2",
            ),
            tf.keras.layers.BatchNormalization(name="bn_2"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_2"),
            tf.keras.layers.Dropout(0.25, name="dropout_conv"),

            # Classification Head
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(128, activation="relu", name="dense_1"),
            tf.keras.layers.Dropout(0.4, name="dropout_dense"),
            tf.keras.layers.Dense(
                num_classes,
                activation="softmax",
                name="output_softmax",
            ),
        ],
        name=f"handwriting_cnn_{num_classes}cls",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
