"""
Phase 4: Artificial Neural Network (ANN / Multi-Layer Perceptron) on MNIST

Demonstrates:
1. Building a multi-layer ANN with Input, Flatten, Dense (ReLU), Dropout, and Softmax layers.
2. Inspecting neurons, weights (W), and biases (b) inside Dense layers.
3. Training with backpropagation + Adam optimizer and monitoring Train vs. Val Accuracy/Loss.
4. Evaluating final Test Accuracy/Loss and comparing against Phase 3's 92.07% linear baseline.
5. Testing Top-3 predictions on unseen MNIST test images.
"""

from pathlib import Path
import sys
import matplotlib
import numpy as np
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_mnist, normalize_and_reshape, stratified_train_val_split
from src.evaluate import (
    classification_report_df,
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_training_history,
)

OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"


def build_ann_model(input_shape: tuple[int, int, int] = (28, 28, 1), num_classes: int = 10) -> tf.keras.Model:
    """
    Build a 2-hidden-layer Artificial Neural Network (MLP).

    Architecture:
      Input(28, 28, 1) -> Flatten(784)
      -> Dense(256, relu) -> Dropout(0.2)
      -> Dense(128, relu) -> Dropout(0.2)
      -> Dense(10, softmax)
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(256, activation="relu", name="hidden_1"),
            tf.keras.layers.Dropout(0.2, name="dropout_1"),
            tf.keras.layers.Dense(128, activation="relu", name="hidden_2"),
            tf.keras.layers.Dropout(0.2, name="dropout_2"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="output_softmax"),
        ],
        name="mnist_ann",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def inspect_weights_and_biases(model: tf.keras.Model) -> None:
    """Print weight matrix and bias vector shapes for each Dense layer."""
    print("\n=== Inside Layers: Weights (W) & Biases (b) ===")
    for layer in model.layers:
        weights = layer.get_weights()
        if len(weights) == 2:
            w, b = weights
            print(
                f"  Layer '{layer.name}': W shape={w.shape}, b shape={b.shape} "
                f"(params={w.size + b.size:,}) | W mean={w.mean():.5f}, std={w.std():.5f}"
            )


def save_sample_predictions(
    images: np.ndarray,
    y_true: np.ndarray,
    y_probs: np.ndarray,
    label_map: dict[int, str],
    save_path: Path,
    num_samples: int = 10,
) -> None:
    """Test the ANN on unseen test images and display Top-3 predicted classes & confidences."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    chosen = rng.choice(len(images), size=num_samples, replace=False)

    cols = 5
    rows = int(np.ceil(num_samples / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * 3.0))

    print("\n=== Sample Predictions on Unseen Test Images ===")
    for ax, idx in zip(axes.flat, chosen):
        probs = y_probs[idx]
        top3_idx = np.argsort(probs)[::-1][:3]
        top3_str = "\n".join(
            f"#{rank + 1}: {label_map[int(c)]} ({probs[c] * 100:.1f}%)"
            for rank, c in enumerate(top3_idx)
        )
        true_lbl = label_map[int(y_true[idx])]
        pred_lbl = label_map[int(top3_idx[0])]
        is_correct = pred_lbl == true_lbl

        print(
            f"  Test idx={idx:4d} | True={true_lbl} | "
            + ", ".join(f"{label_map[int(c)]}:{probs[c]*100:.1f}%" for c in top3_idx)
        )

        ax.imshow(images[idx, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
        color = "#15803d" if is_correct else "#b91c1c"
        ax.set_title(f"True: {true_lbl} | Pred: {pred_lbl}\n{top3_str}", fontsize=8.5, color=color)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Phase 4 ANN - Top-3 Predictions on Unseen Test Images", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    tf.keras.utils.set_random_seed(42)

    # 1. Load & prepare MNIST splits
    (x_train_raw, y_train_raw), (x_test_raw, y_test), label_map = load_mnist()
    x_full = normalize_and_reshape(x_train_raw, add_channel_dim=True)
    x_test = normalize_and_reshape(x_test_raw, add_channel_dim=True)
    x_train, x_val, y_train, y_val = stratified_train_val_split(
        x_full, y_train_raw, val_ratio=0.15, seed=42
    )

    # 2. Build ANN & inspect architecture
    model = build_ann_model()
    print("=== Phase 4 ANN Architecture ===")
    model.summary()
    inspect_weights_and_biases(model)

    # 3. Train with EarlyStopping so we automatically keep the best validation weights
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )

    print("\n=== Training ANN on MNIST ===")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=15,
        batch_size=128,
        callbacks=[early_stop],
        verbose=2,
    )

    # 4. Evaluate on unseen Test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    best_val_acc = float(history.history["val_accuracy"][best_epoch - 1])
    best_val_loss = float(history.history["val_loss"][best_epoch - 1])

    print("\n=== Phase 4 Evaluation Results (MNIST) ===")
    print(f"Best Epoch (lowest val_loss) : {best_epoch}")
    print(f"Val  Accuracy / Loss         : {best_val_acc * 100:.2f}% / {best_val_loss:.4f}")
    print(f"Test Accuracy / Loss         : {test_acc * 100:.2f}% / {test_loss:.4f}")
    print(f"Improvement over Phase 3 Linear Baseline (92.07%): +{(test_acc * 100) - 92.07:.2f}%")

    # 5. Per-class report & confusion matrix
    y_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    cm = compute_confusion_matrix(y_test, y_pred, num_classes=10)
    report_df = classification_report_df(cm, label_map)
    print("\n=== Per-Class Test Metrics ===")
    print(report_df.to_string(index=False))

    # 6. Save model & plots
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "mnist_ann.keras"
    model.save(model_path)

    curves_path = OUTPUT_DIR / "phase4_ann_training_curves.png"
    cm_path = OUTPUT_DIR / "phase4_ann_confusion_matrix.png"
    preds_path = OUTPUT_DIR / "phase4_ann_predictions.png"

    plot_training_history(history.history, "Phase 4 ANN - MNIST Training & Validation Curves", curves_path)
    plot_confusion_matrix(cm, label_map, "Phase 4 ANN - MNIST Confusion Matrix", cm_path)
    save_sample_predictions(x_test, y_test, y_probs, label_map, preds_path)

    print(f"\nSaved model to: {model_path}")
    print(f"Saved plots:\n  - {curves_path}\n  - {cm_path}\n  - {preds_path}")


if __name__ == "__main__":
    main()