"""
Phase 3: Machine Learning Fundamentals (Baseline Linear Classifier)

Demonstrates core supervised classification concepts on MNIST:
1. Features (X): Flattening each 28x28 image into a 784-element 1D feature vector.
2. Labels (y): Integer digit class (0-9).
3. Training, Validation, and Test separation:
   - Train set adjusts model weights.
   - Validation set monitors generalization after each epoch.
   - Test set is evaluated ONLY once at the end for an unbiased score.
4. Baseline Model: Multinomial Logistic Regression (single linear Dense + Softmax layer,
   zero hidden layers) so we can compare it against an ANN (Phase 4) and CNN (Phase 5).
5. Performance Evaluation: Accuracy, per-class Precision/Recall/F1, Confusion Matrix,
   and inspection of real misclassified digits.
"""

from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_mnist, normalize_and_reshape, stratified_train_val_split
from src.evaluate import (
    classification_report_df,
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_misclassified_examples,
)

OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"


def prepare_flat_features(images: np.ndarray) -> np.ndarray:
    """
    Flatten 2D images of shape (N, 28, 28, 1) into 1D feature vectors of shape (N, 784).

    Each of the 784 columns represents one pixel intensity feature in [0.0, 1.0].
    """
    return images.reshape(images.shape[0], -1)


def build_linear_classifier(num_features: int = 784, num_classes: int = 10) -> tf.keras.Model:
    """
    Build a baseline linear classifier (Multinomial Logistic Regression).

    Architecture:
      Input(784) -> Dense(10, softmax)
    Total parameters = 784 * 10 weights + 10 biases = 7,850.
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(num_features,)),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="linear_softmax"),
        ],
        name="baseline_logistic_regression",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    tf.keras.utils.set_random_seed(42)

    # 1. Load & prepare MNIST splits (Phase 2 pipeline)
    (x_train_raw, y_train_raw), (x_test_raw, y_test), label_map = load_mnist()
    x_full = normalize_and_reshape(x_train_raw, add_channel_dim=True)
    x_test_img = normalize_and_reshape(x_test_raw, add_channel_dim=True)
    x_train_img, x_val_img, y_train, y_val = stratified_train_val_split(
        x_full, y_train_raw, val_ratio=0.15, seed=42
    )

    # 2. Convert images into flat 784-feature vectors for traditional tabular/linear ML
    x_train_flat = prepare_flat_features(x_train_img)
    x_val_flat = prepare_flat_features(x_val_img)
    x_test_flat = prepare_flat_features(x_test_img)

    print("=== Features (X) and Labels (y) ===")
    print(f"x_train_flat shape: {x_train_flat.shape}  (51,000 samples x 784 pixel features)")
    print(f"y_train      shape: {y_train.shape}       (51,000 integer class labels 0..9)")
    print(f"x_val_flat   shape: {x_val_flat.shape}")
    print(f"x_test_flat  shape: {x_test_flat.shape}")

    # 3. Build & inspect the baseline model
    model = build_linear_classifier(num_features=784, num_classes=10)
    print("\n=== Baseline Model Summary ===")
    model.summary()

    # 4. Train using Train set and monitor on Validation set
    print("\n=== Training Baseline Linear Classifier (10 Epochs) ===")
    history = model.fit(
        x_train_flat,
        y_train,
        validation_data=(x_val_flat, y_val),
        epochs=10,
        batch_size=128,
        verbose=2,
    )

    # 5. Final evaluation on unseen Test set
    test_loss, test_acc = model.evaluate(x_test_flat, y_test, verbose=0)
    train_acc = float(history.history["accuracy"][-1])
    val_acc = float(history.history["val_accuracy"][-1])

    print("\n=== Phase 3 Evaluation Results (MNIST) ===")
    print(f"Final Train Accuracy : {train_acc * 100:.2f}%")
    print(f"Final Val   Accuracy : {val_acc * 100:.2f}%")
    print(f"Final Test  Accuracy : {test_acc * 100:.2f}%  (Test Loss: {test_loss:.4f})")

    # 6. Confusion matrix & per-class metrics
    y_probs = model.predict(x_test_flat, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    cm = compute_confusion_matrix(y_test, y_pred, num_classes=10)
    report_df = classification_report_df(cm, label_map)
    print("\n=== Per-Class Test Metrics ===")
    print(report_df.to_string(index=False))

    # Identify top 3 most confused (True -> Predicted) pairs
    cm_errors = cm.copy()
    np.fill_diagonal(cm_errors, 0)
    flat_top = np.argsort(cm_errors.ravel())[::-1][:3]
    print("\n=== Top 3 Most Frequent Confusions on Test Set ===")
    for idx in flat_top:
        t_cls, p_cls = divmod(int(idx), 10)
        print(f"  True '{t_cls}' predicted as '{p_cls}': {cm_errors[t_cls, p_cls]} times")

    # 7. Save confusion matrix & misclassified digit plots
    cm_path = OUTPUT_DIR / "phase3_confusion_matrix.png"
    err_path = OUTPUT_DIR / "phase3_misclassified.png"
    plot_confusion_matrix(cm, label_map, "Phase 3 Linear Baseline - MNIST Confusion Matrix", cm_path)
    plot_misclassified_examples(
        x_test_img, y_test, y_pred, y_probs, label_map,
        "Phase 3 Linear Baseline - Misclassified Test Digits", err_path
    )
    print(f"\nSaved plots:\n  - {cm_path}\n  - {err_path}")


if __name__ == "__main__":
    main()
