"""
Phase 6: English Character Recognition Evaluation (EMNIST Balanced - 47 Classes)

Reuses src/train.py, src/data_loader.py, and src/evaluate.py to:
1. Train (or load if already trained) the 47-class EMNIST CNN.
2. Verify class-label mapping (0-9, A-Z, and 11 distinct lowercase a-z).
3. Evaluate overall Test Accuracy/Loss and per-class Precision, Recall, F1.
4. Identify the easiest classes, hardest classes, and top 10 most confused character pairs.
5. Test predictions across diverse handwriting styles for tricky characters.
"""

import json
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

from src.data_loader import load_emnist, normalize_and_reshape
from src.evaluate import (
    classification_report_df,
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_training_history,
)
from src.train import MODELS_DIR, train_model

OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"


def find_top_confusions(
    cm: np.ndarray,
    label_map: dict[int, str],
    top_n: int = 12,
) -> pd.DataFrame:
    """Extract the most frequent off-diagonal (True -> Predicted) mistakes."""
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_indices = np.argsort(cm_off.ravel())[::-1][:top_n]
    num_classes = cm.shape[0]

    rows = []
    for flat_idx in flat_indices:
        t_id, p_id = divmod(int(flat_idx), num_classes)
        count = int(cm_off[t_id, p_id])
        if count == 0:
            break
        total_true = int(cm[t_id, :].sum())
        rows.append(
            {
                "true_char": label_map[t_id],
                "pred_char": label_map[p_id],
                "pair": f"{label_map[t_id]} -> {label_map[p_id]}",
                "count": count,
                "pct_of_true_class": round(count * 100.0 / total_true, 2),
            }
        )
    return pd.DataFrame(rows)


def plot_top_confusions(confusions_df: pd.DataFrame, save_path: Path) -> None:
    """Save a horizontal bar chart of the top confused character pairs."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df_sorted = confusions_df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(df_sorted["pair"], df_sorted["count"], color="#ef4444")
    ax.set_xlabel("Misclassification Count (out of 400 test samples per class)")
    ax.set_title("Phase 6 EMNIST - Top Confused Character Pairs (True -> Predicted)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, count, pct in zip(bars, df_sorted["count"], df_sorted["pct_of_true_class"]):
        ax.text(count + 1.5, bar.get_y() + bar.get_height() / 2, f"{count} ({pct:.1f}%)", va="center", fontsize=9)

    ax.set_xlim(0, confusions_df["count"].max() * 1.22)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def test_handwriting_styles(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_probs: np.ndarray,
    label_map: dict[int, str],
    save_path: Path,
) -> None:
    """
    Sample varied handwriting styles across digits, uppercase, and lowercase letters
    and display the model's Top-3 predictions.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    char_to_id = {ch: cid for cid, ch in label_map.items()}

    # Showcase 3 handwriting variations each for 5 representative characters (15 total)
    target_chars = ["A", "g", "Q", "0", "O"]
    rng = np.random.default_rng(21)

    rows = len(target_chars)
    cols = 3
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 2.5))

    print("\n=== Testing Different Handwriting Styles (Unseen EMNIST Test Samples) ===")
    for r, ch in enumerate(target_chars):
        cid = char_to_id[ch]
        matching = np.where(y_test == cid)[0]
        picked = rng.choice(matching, size=cols, replace=False)

        for c, idx in enumerate(picked):
            ax = axes[r, c]
            probs = y_probs[idx]
            top3 = np.argsort(probs)[::-1][:3]
            pred_ch = label_map[int(top3[0])]
            is_ok = pred_ch == ch

            top3_line = " | ".join(f"{label_map[int(k)]}:{probs[k]*100:.0f}%" for k in top3)
            print(f"  Char '{ch}' (idx={idx:5d}) -> {top3_line}")

            ax.imshow(x_test[idx, :, :, 0], cmap="gray", vmin=0.0, vmax=1.0)
            color = "#15803d" if is_ok else "#b91c1c"
            ax.set_title(f"True: '{ch}' | Pred: '{pred_ch}'\n{top3_line}", fontsize=8.5, color=color)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Phase 6 EMNIST - Predictions Across Diverse Handwriting Styles", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    model_path = MODELS_DIR / "emnist_cnn.keras"
    label_map_path = MODELS_DIR / "emnist_label_map.json"
    history_path = MODELS_DIR / "emnist_training_history.json"

    if model_path.exists() and label_map_path.exists() and history_path.exists():
        print(f"Loading existing EMNIST model from {model_path}...")
        model = tf.keras.models.load_model(model_path)
        with open(label_map_path, "r", encoding="utf-8") as f:
            label_map = {int(k): v for k, v in json.load(f).items()}
        with open(history_path, "r", encoding="utf-8") as f:
            history_dict = json.load(f)
    else:
        model, history_dict, label_map, _ = train_model(dataset="emnist", epochs=15, batch_size=256)

    # Load EMNIST test split for full diagnostics
    _, (x_test_raw, y_test), _ = load_emnist("balanced")
    x_test = normalize_and_reshape(x_test_raw, add_channel_dim=True)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    print("\n=== Phase 6 EMNIST Balanced Final Results (47 Classes) ===")
    print(f"Best Epoch (lowest val_loss) : {best_epoch}")
    print(f"Val  Accuracy / Loss         : {history_dict['val_accuracy'][best_epoch - 1] * 100:.2f}% / {history_dict['val_loss'][best_epoch - 1]:.4f}")
    print(f"Test Accuracy / Loss         : {test_acc * 100:.2f}% / {test_loss:.4f}")

    # Per-class metrics
    y_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    cm = compute_confusion_matrix(y_test, y_pred, num_classes=len(label_map))
    report_df = classification_report_df(cm, label_map)

    print("\n=== 5 Best-Performing Classes (by F1-score) ===")
    print(report_df.sort_values("f1_score", ascending=False).head(5).to_string(index=False))

    print("\n=== 5 Most Challenging Classes (by F1-score) ===")
    print(report_df.sort_values("f1_score", ascending=True).head(5).to_string(index=False))

    # Top confusions
    confusions_df = find_top_confusions(cm, label_map, top_n=12)
    print("\n=== Top 12 Most Confused Character Pairs ===")
    print(confusions_df.to_string(index=False))

    # Save visualizations
    curves_path = OUTPUT_DIR / "phase6_emnist_training_curves.png"
    cm_path = OUTPUT_DIR / "phase6_emnist_confusion_matrix.png"
    conf_path = OUTPUT_DIR / "phase6_emnist_top_confusions.png"
    styles_path = OUTPUT_DIR / "phase6_handwriting_styles_test.png"

    plot_training_history(history_dict, "Phase 6 EMNIST CNN - Training & Validation Curves", curves_path)
    plot_confusion_matrix(cm, label_map, "Phase 6 EMNIST CNN (47 Classes) - Confusion Matrix", cm_path)
    plot_top_confusions(confusions_df, conf_path)
    test_handwriting_styles(x_test, y_test, y_probs, label_map, styles_path)

    print("\nSaved Phase 6 visualizations:")
    print(f"  - {curves_path}")
    print(f"  - {cm_path}")
    print(f"  - {conf_path}")
    print(f"  - {styles_path}")


if __name__ == "__main__":
    main()
