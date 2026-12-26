"""
Phase 5: Convolutional Neural Network (CNN) Training & ANN Comparison on MNIST

Reuses:
- src/data_loader.py : MNIST loading, normalization, and stratified train/val split.
- src/cnn_model.py   : Modular 2-block CNN builder.
- src/evaluate.py    : Training curves, confusion matrix, per-class metrics, error grid.
- models/mnist_ann.keras : Saved Phase 4 ANN model for direct test-set comparison.
"""

from pathlib import Path
import sys
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cnn_model import build_cnn_model
from src.data_loader import load_mnist, normalize_and_reshape, stratified_train_val_split
from src.evaluate import (
    classification_report_df,
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_misclassified_examples,
    plot_training_history,
)

OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"


def plot_ann_vs_cnn_comparison(
    comparison_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Save a side-by-side bar chart comparing Phase 4 ANN and Phase 5 CNN."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    models = comparison_df["model"].tolist()
    colors = ["#64748b", "#2563eb"]

    # Panel 1: Test Accuracy (%)
    accs = comparison_df["test_accuracy_pct"].tolist()
    bars1 = axes[0].bar(models, accs, color=colors, width=0.5)
    axes[0].set_ylim(min(accs) - 2.0, 100.2)
    axes[0].set_title("Test Accuracy (%) - Higher is Better")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}%", ha="center", fontweight="bold")

    # Panel 2: Test Errors out of 10,000
    errors = comparison_df["test_errors"].tolist()
    bars2 = axes[1].bar(models, errors, color=colors, width=0.5)
    axes[1].set_ylim(0, max(errors) * 1.2)
    axes[1].set_title("Misclassified Test Digits (out of 10,000) - Lower is Better")
    axes[1].set_ylabel("Error Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, errors):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 4, str(val), ha="center", fontweight="bold")

    fig.suptitle("Phase 5: ANN vs. CNN Performance on Unseen MNIST Test Set", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def compare_with_ann(
    cnn_model: tf.keras.Model,
    cnn_test_acc: float,
    cnn_test_loss: float,
    cnn_y_pred: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame | None:
    """Load Phase 4's saved ANN model and compare both models on the exact same test set."""
    ann_path = MODELS_DIR / "mnist_ann.keras"
    if not ann_path.exists():
        print(f"\nNote: {ann_path} not found; skipping ANN vs. CNN comparison.")
        return None

    ann_model = tf.keras.models.load_model(ann_path)
    ann_loss, ann_acc = ann_model.evaluate(x_test, y_test, verbose=0)
    ann_pred = np.argmax(ann_model.predict(x_test, verbose=0), axis=1)

    rows = [
        {
            "model": "Phase 4 ANN",
            "params": int(ann_model.count_params()),
            "test_accuracy_pct": round(float(ann_acc) * 100.0, 2),
            "test_loss": round(float(ann_loss), 4),
            "test_errors": int(np.sum(ann_pred != y_test)),
        },
        {
            "model": "Phase 5 CNN",
            "params": int(cnn_model.count_params()),
            "test_accuracy_pct": round(float(cnn_test_acc) * 100.0, 2),
            "test_loss": round(float(cnn_test_loss), 4),
            "test_errors": int(np.sum(cnn_y_pred != y_test)),
        },
    ]
    df = pd.DataFrame(rows)
    print("\n=== ANN vs. CNN Comparison (MNIST Test Set: 10,000 images) ===")
    print(df.to_string(index=False))
    return df


def main() -> None:
    tf.keras.utils.set_random_seed(42)

    # 1. Load & prepare MNIST (reusing Phase 2 pipeline)
    (x_train_raw, y_train_raw), (x_test_raw, y_test), label_map = load_mnist()
    x_full = normalize_and_reshape(x_train_raw, add_channel_dim=True)
    x_test = normalize_and_reshape(x_test_raw, add_channel_dim=True)
    x_train, x_val, y_train, y_val = stratified_train_val_split(
        x_full, y_train_raw, val_ratio=0.15, seed=42
    )

    # 2. Build CNN (reusing src/cnn_model.py)
    cnn_model = build_cnn_model(input_shape=(28, 28, 1), num_classes=10, learning_rate=0.001)
    print("=== Phase 5 CNN Architecture ===")
    cnn_model.summary()

    # 3. Callbacks: stop when val_loss stops improving, and halve LR on plateau
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print("\n=== Training CNN on MNIST ===")
    history = cnn_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=15,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )

    # 4. Evaluate CNN on unseen Test set
    test_loss, test_acc = cnn_model.evaluate(x_test, y_test, verbose=0)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    best_val_acc = float(history.history["val_accuracy"][best_epoch - 1])
    best_val_loss = float(history.history["val_loss"][best_epoch - 1])

    print("\n=== Phase 5 Evaluation Results (MNIST) ===")
    print(f"Best Epoch (lowest val_loss) : {best_epoch}")
    print(f"Val  Accuracy / Loss         : {best_val_acc * 100:.2f}% / {best_val_loss:.4f}")
    print(f"Test Accuracy / Loss         : {test_acc * 100:.2f}% / {test_loss:.4f}")

    # 5. Confusion matrix & per-class metrics (reusing src/evaluate.py)
    y_probs = cnn_model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    cm = compute_confusion_matrix(y_test, y_pred, num_classes=10)
    report_df = classification_report_df(cm, label_map)
    print("\n=== Per-Class Test Metrics ===")
    print(report_df.to_string(index=False))

    # 6. Compare against Phase 4 ANN
    comparison_df = compare_with_ann(cnn_model, test_acc, test_loss, y_pred, x_test, y_test)

    # 7. Save model & plots
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cnn_path = MODELS_DIR / "mnist_cnn.keras"
    cnn_model.save(cnn_path)

    curves_path = OUTPUT_DIR / "phase5_cnn_training_curves.png"
    cm_path = OUTPUT_DIR / "phase5_cnn_confusion_matrix.png"
    err_path = OUTPUT_DIR / "phase5_cnn_misclassified.png"

    plot_training_history(history.history, "Phase 5 CNN - MNIST Training & Validation Curves", curves_path)
    plot_confusion_matrix(cm, label_map, "Phase 5 CNN - MNIST Confusion Matrix", cm_path)
    plot_misclassified_examples(
        x_test, y_test, y_pred, y_probs, label_map,
        "Phase 5 CNN - Misclassified Test Digits", err_path,
    )

    print(f"\nSaved CNN model to: {cnn_path}")
    print("Saved plots:")
    print(f"  - {curves_path}")
    print(f"  - {cm_path}")
    print(f"  - {err_path}")

    if comparison_df is not None:
        cmp_path = OUTPUT_DIR / "phase5_ann_vs_cnn_comparison.png"
        plot_ann_vs_cnn_comparison(comparison_df, cmp_path)
        print(f"  - {cmp_path}")


if __name__ == "__main__":
    main()
