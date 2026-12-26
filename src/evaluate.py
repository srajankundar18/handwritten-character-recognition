"""
Reusable classification evaluation and visualization utilities.

Computes confusion matrices, per-class precision/recall/F1 metrics (using NumPy & Pandas),
and saves diagnostic plots (confusion matrix heatmaps and misclassified sample grids).
"""

from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Build a (num_classes, num_classes) confusion matrix where rows are true labels
    and columns are predicted labels.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true.astype(np.int64), y_pred.astype(np.int64)), 1)
    return cm


def classification_report_df(
    conf_matrix: np.ndarray,
    label_map: dict[int, str],
) -> pd.DataFrame:
    """Compute per-class Precision, Recall, F1-score, and Support from a confusion matrix."""
    num_classes = conf_matrix.shape[0]
    rows = []

    for cls_id in range(num_classes):
        tp = int(conf_matrix[cls_id, cls_id])
        fp = int(conf_matrix[:, cls_id].sum() - tp)
        fn = int(conf_matrix[cls_id, :].sum() - tp)
        support = int(conf_matrix[cls_id, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        rows.append(
            {
                "class_id": cls_id,
                "character": label_map[cls_id],
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "support": support,
            }
        )

    return pd.DataFrame(rows)


def plot_confusion_matrix(
    conf_matrix: np.ndarray,
    label_map: dict[int, str],
    title: str,
    save_path: Path,
) -> None:
    """Save a heatmap visualization of the confusion matrix."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    num_classes = conf_matrix.shape[0]
    labels = [label_map[i] for i in range(num_classes)]

    fig_size = 8 if num_classes <= 12 else 14
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(conf_matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(labels, fontsize=8 if num_classes > 12 else 10)
    ax.set_yticklabels(labels, fontsize=8 if num_classes > 12 else 10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")

    # Annotate counts directly inside cells for compact matrices (e.g. 10x10 MNIST)
    if num_classes <= 12:
        thresh = conf_matrix.max() / 2.0
        for i in range(num_classes):
            for j in range(num_classes):
                color = "white" if conf_matrix[i, j] > thresh else "black"
                ax.text(j, i, str(conf_matrix[i, j]), ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_misclassified_examples(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    label_map: dict[int, str],
    title: str,
    save_path: Path,
    max_samples: int = 12,
) -> None:
    """Save a grid of misclassified test images showing True vs Predicted + confidence."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        return

    rng = np.random.default_rng(42)
    chosen = rng.choice(wrong_indices, size=min(max_samples, len(wrong_indices)), replace=False)

    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.5))

    for ax in np.asarray(axes).flat:
        ax.axis("off")

    for ax, idx in zip(np.asarray(axes).flat, chosen):
        img = images[idx]
        if img.ndim == 3:
            img = img[:, :, 0]
        true_lbl = label_map[int(y_true[idx])]
        pred_lbl = label_map[int(y_pred[idx])]
        conf = float(y_probs[idx, int(y_pred[idx])]) * 100.0

        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"True: {true_lbl} | Pred: {pred_lbl} ({conf:.1f}%)", fontsize=9, color="#b91c1c")
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_history(
    history_dict: dict[str, list[float]],
    title: str,
    save_path: Path,
) -> None:
    """Save side-by-side Accuracy and Loss curves for training vs. validation."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Accuracy curve
    axes[0].plot(epochs, history_dict["accuracy"], marker="o", label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[0].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    axes[0].set_title("Accuracy over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Loss curve
    axes[1].plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[1].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    axes[1].set_title("Loss over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

