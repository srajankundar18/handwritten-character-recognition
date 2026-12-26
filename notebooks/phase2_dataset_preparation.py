"""
Phase 2: Dataset Preparation & Exploration (MNIST & EMNIST)

This script:
1. Loads MNIST (0-9 digits) and EMNIST Balanced (47 classes: 0-9, A-Z, and 11 distinct a-z).
2. Inspects dataset shapes, data types, pixel value ranges, and class-label mappings.
3. Uses Pandas to summarize class counts and verify class balance across splits.
4. Normalizes pixel values from [0, 255] uint8 to [0.0, 1.0] float32 and prepares
   stratified Training, Validation, and Test sets.
5. Saves visual grids of sample images and class distribution charts.
"""

from pathlib import Path
import sys
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    load_emnist,
    load_mnist,
    normalize_and_reshape,
    stratified_train_val_split,
)

OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"


def summarize_dataset(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    label_map: dict[int, str],
) -> pd.DataFrame:
    """Print structural details and build a Pandas class-distribution DataFrame."""
    print(f"\n==================== {name} ====================")
    print(f"Train shape : {x_train.shape}, dtype={x_train.dtype}, range=[{x_train.min():.2f}, {x_train.max():.2f}]")
    print(f"Val   shape : {x_val.shape}, dtype={x_val.dtype}, range=[{x_val.min():.2f}, {x_val.max():.2f}]")
    print(f"Test  shape : {x_test.shape}, dtype={x_test.dtype}, range=[{x_test.min():.2f}, {x_test.max():.2f}]")
    print(f"Num classes : {len(label_map)}")
    print(f"Labels      : {' '.join(label_map[k] for k in sorted(label_map))}")

    train_counts = pd.Series(y_train).value_counts()
    val_counts = pd.Series(y_val).value_counts()
    test_counts = pd.Series(y_test).value_counts()

    df = pd.DataFrame(
        {
            "class_id": sorted(label_map),
            "character": [label_map[k] for k in sorted(label_map)],
            "train_count": [int(train_counts.get(k, 0)) for k in sorted(label_map)],
            "val_count": [int(val_counts.get(k, 0)) for k in sorted(label_map)],
            "test_count": [int(test_counts.get(k, 0)) for k in sorted(label_map)],
        }
    )
    print("\nClass distribution summary (first 10 classes):")
    print(df.head(10).to_string(index=False))
    print(
        f"Samples per class -> train: [{df['train_count'].min()}, {df['train_count'].max()}], "
        f"val: [{df['val_count'].min()}, {df['val_count'].max()}], "
        f"test: [{df['test_count'].min()}, {df['test_count'].max()}]"
    )
    return df


def save_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    label_map: dict[int, str],
    title: str,
    save_path: Path,
    rows: int = 3,
    cols: int = 8,
) -> None:
    """Save a grid of sample handwritten images with their decoded labels."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.6))

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(images), size=rows * cols, replace=False)

    for ax, idx in zip(axes.flat, sample_indices):
        img = images[idx]
        if img.ndim == 3:
            img = img[:, :, 0]
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        cls_id = int(labels[idx])
        ax.set_title(f"{label_map[cls_id]} (id:{cls_id})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_distribution_chart(
    mnist_df: pd.DataFrame,
    emnist_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Save bar charts comparing class sample counts in MNIST and EMNIST Balanced."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))

    axes[0].bar(mnist_df["character"], mnist_df["train_count"], color="#3b82f6", label="Train")
    axes[0].bar(mnist_df["character"], mnist_df["val_count"], bottom=mnist_df["train_count"], color="#f59e0b", label="Val")
    axes[0].set_title("MNIST Class Distribution (10 Digit Classes)")
    axes[0].set_ylabel("Samples")
    axes[0].legend()

    axes[1].bar(emnist_df["character"], emnist_df["train_count"], color="#10b981", label="Train")
    axes[1].bar(emnist_df["character"], emnist_df["val_count"], bottom=emnist_df["train_count"], color="#f59e0b", label="Val")
    axes[1].set_title("EMNIST Balanced Class Distribution (47 Classes: 0-9, A-Z, 11 distinct a-z)")
    axes[1].set_ylabel("Samples")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    # 1. Load raw MNIST (uint8, 0..255)
    (m_x_train_raw, m_y_train_raw), (m_x_test_raw, m_y_test_raw), m_map = load_mnist()
    print(f"Raw MNIST pixel stats -> dtype={m_x_train_raw.dtype}, min={m_x_train_raw.min()}, max={m_x_train_raw.max()}")

    # Normalize & reshape to (N, 28, 28, 1) float32 [0.0, 1.0]
    m_x_full = normalize_and_reshape(m_x_train_raw, add_channel_dim=True)
    m_x_test = normalize_and_reshape(m_x_test_raw, add_channel_dim=True)
    m_x_train, m_x_val, m_y_train, m_y_val = stratified_train_val_split(
        m_x_full, m_y_train_raw, val_ratio=0.15, seed=42
    )
    mnist_df = summarize_dataset(
        "MNIST (Digits 0-9)",
        m_x_train, m_y_train, m_x_val, m_y_val, m_x_test, m_y_test_raw, m_map,
    )

    # 2. Load raw EMNIST Balanced (uint8, 0..255, upright-transposed)
    (e_x_train_raw, e_y_train_raw), (e_x_test_raw, e_y_test_raw), e_map = load_emnist("balanced")
    print(f"\nRaw EMNIST pixel stats -> dtype={e_x_train_raw.dtype}, min={e_x_train_raw.min()}, max={e_x_train_raw.max()}")

    e_x_full = normalize_and_reshape(e_x_train_raw, add_channel_dim=True)
    e_x_test = normalize_and_reshape(e_x_test_raw, add_channel_dim=True)
    e_x_train, e_x_val, e_y_train, e_y_val = stratified_train_val_split(
        e_x_full, e_y_train_raw, val_ratio=0.15, seed=42
    )
    emnist_df = summarize_dataset(
        "EMNIST Balanced (47 Classes)",
        e_x_train, e_y_train, e_x_val, e_y_val, e_x_test, e_y_test_raw, e_map,
    )

    # 3. Save sample visualizations and distribution charts
    mnist_grid_path = OUTPUT_DIR / "phase2_mnist_samples.png"
    emnist_grid_path = OUTPUT_DIR / "phase2_emnist_samples.png"
    dist_chart_path = OUTPUT_DIR / "phase2_class_distributions.png"

    save_sample_grid(m_x_train, m_y_train, m_map, "MNIST Sample Digits (Normalized 28x28)", mnist_grid_path)
    save_sample_grid(e_x_train, e_y_train, e_map, "EMNIST Balanced Sample Characters (Upright 28x28)", emnist_grid_path)
    save_distribution_chart(mnist_df, emnist_df, dist_chart_path)

    print("\nSaved Phase 2 visualizations:")
    print(f"  - {mnist_grid_path}")
    print(f"  - {emnist_grid_path}")
    print(f"  - {dist_chart_path}")


if __name__ == "__main__":
    main()
