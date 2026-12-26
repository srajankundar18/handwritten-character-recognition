"""
Model training pipeline for Handwritten Character Recognition.

Trains the modular CNN from src/cnn_model.py on EMNIST Balanced (47 classes:
0-9, A-Z, and 11 visually distinct lowercase letters a, b, d, e, f, g, h, n, q, r, t)
or MNIST (10 digit classes), and saves:
- Trained Keras model (.keras)
- Integer-to-character label mapping (.json)
- Epoch-by-epoch training history (.json)
"""

import argparse
import json
from pathlib import Path
import sys
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn_model import build_cnn_model
from src.data_loader import (
    load_emnist,
    load_mnist,
    normalize_and_reshape,
    stratified_train_val_split,
)

MODELS_DIR = PROJECT_ROOT / "models"


def save_label_map(label_map: dict[int, str], path: Path) -> None:
    """Save {class_id: character} mapping as JSON for inference & UI decoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {str(k): v for k, v in sorted(label_map.items())}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def train_model(
    dataset: str = "emnist",
    epochs: int = 15,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    seed: int = 42,
) -> tuple[tf.keras.Model, dict[str, list[float]], dict[int, str], Path]:
    """
    Train the CNN on the chosen dataset ('emnist' or 'mnist') and persist artifacts.

    Returns:
        (trained_model, history_dict, label_map, saved_model_path)
    """
    tf.keras.utils.set_random_seed(seed)

    if dataset == "emnist":
        (x_train_raw, y_train_raw), (x_test_raw, y_test), label_map = load_emnist("balanced")
        model_filename = "emnist_cnn.keras"
        label_map_filename = "emnist_label_map.json"
        history_filename = "emnist_training_history.json"
    elif dataset == "mnist":
        (x_train_raw, y_train_raw), (x_test_raw, y_test), label_map = load_mnist()
        model_filename = "mnist_cnn.keras"
        label_map_filename = "mnist_label_map.json"
        history_filename = "mnist_training_history.json"
    else:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choose 'emnist' or 'mnist'.")

    num_classes = len(label_map)
    x_full = normalize_and_reshape(x_train_raw, add_channel_dim=True)
    x_test = normalize_and_reshape(x_test_raw, add_channel_dim=True)
    x_train, x_val, y_train, y_val = stratified_train_val_split(
        x_full, y_train_raw, val_ratio=0.15, seed=seed
    )

    print(f"=== Training CNN on {dataset.upper()} ({num_classes} classes) ===")
    print(f"Train: {x_train.shape} | Val: {x_val.shape} | Test: {x_test.shape}")

    model = build_cnn_model(
        input_shape=(28, 28, 1),
        num_classes=num_classes,
        learning_rate=learning_rate,
    )
    model.summary()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / model_filename
    label_map_path = MODELS_DIR / label_map_filename
    history_path = MODELS_DIR / history_filename

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    # Ensure final best model, label mapping, and history are saved
    model.save(model_path)
    save_label_map(label_map, label_map_path)

    serializable_history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(serializable_history, f, indent=2)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}")
    print(f"Saved model     -> {model_path}")
    print(f"Saved label map -> {label_map_path}")
    print(f"Saved history   -> {history_path}")

    return model, serializable_history, label_map, model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN for Handwritten Character Recognition.")
    parser.add_argument("--dataset", choices=["emnist", "mnist"], default="emnist")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    train_model(
        dataset=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()
