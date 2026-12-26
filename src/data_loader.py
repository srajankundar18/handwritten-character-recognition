"""
Dataset loading, preparation, and splitting utilities for MNIST and EMNIST.

Handles:
1. Loading MNIST directly from Keras datasets.
2. Downloading and caching the official NIST EMNIST archive (gzip.zip) into dataset/emnist/.
3. Parsing IDX binary files (.gz) and official ASCII label mapping files.
4. Correcting EMNIST image orientation (transposing rows/cols to upright alignment).
5. Pixel normalization ([0, 255] uint8 -> [0.0, 1.0] float32) and CNN channel reshaping.
6. Deterministic stratified train/validation splitting.
"""

from pathlib import Path
import gzip
import struct
import zipfile
import numpy as np
import requests
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
EMNIST_DIR = DATASET_DIR / "emnist"
EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], dict[int, str]]:
    """
    Load the MNIST handwritten digits dataset (0-9).

    Returns:
        (x_train, y_train), (x_test, y_test), label_map
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    label_map = {i: str(i) for i in range(10)}
    return (x_train, y_train), (x_test, y_test), label_map


def download_emnist(target_dir: Path = EMNIST_DIR) -> Path:
    """Download and extract the official EMNIST gzip.zip archive if not already present."""
    target_dir.mkdir(parents=True, exist_ok=True)
    gzip_subdir = target_dir / "gzip"
    marker_file = gzip_subdir / "emnist-balanced-mapping.txt"

    if marker_file.exists():
        return gzip_subdir

    zip_path = target_dir / "emnist_gzip.zip"
    if not zip_path.exists():
        print(f"Downloading EMNIST archive from {EMNIST_URL} (this may take a moment)...")
        response = requests.get(EMNIST_URL, stream=True, timeout=60)
        response.raise_for_status()

        total_bytes = int(response.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = downloaded * 100 / total_bytes
                        print(f"\r  Downloaded {downloaded / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MB ({pct:.1f}%)", end="", flush=True)
        print()

    print(f"Extracting EMNIST archive into {target_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    return gzip_subdir


def _read_idx_images(gz_path: Path) -> np.ndarray:
    """Parse an IDX3 gzipped image file into a uint8 NumPy array of shape (N, rows, cols)."""
    with gzip.open(gz_path, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX3 image magic number {magic} in {gz_path}")
        raw_bytes = f.read()
    return np.frombuffer(raw_bytes, dtype=np.uint8).reshape(num_images, rows, cols)


def _read_idx_labels(gz_path: Path) -> np.ndarray:
    """Parse an IDX1 gzipped label file into a uint8 NumPy array of shape (N,)."""
    with gzip.open(gz_path, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX1 label magic number {magic} in {gz_path}")
        raw_bytes = f.read()
    return np.frombuffer(raw_bytes, dtype=np.uint8)


def _read_emnist_mapping(mapping_path: Path) -> dict[int, str]:
    """Read an EMNIST mapping file (<class_id> <ascii_code>) into {class_id: character}."""
    label_map: dict[int, str] = {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_idx_str, ascii_code_str = line.split()
            label_map[int(class_idx_str)] = chr(int(ascii_code_str))
    return label_map


def load_emnist(split_name: str = "balanced") -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], dict[int, str]]:
    """
    Load an EMNIST split (e.g., 'balanced', 'byclass', 'letters', 'digits').

    EMNIST images are stored transposed in the raw archive (rotated/mirrored relative
    to standard reading orientation), so this function transposes (H, W) -> (W, H)
    to make every character upright.

    Returns:
        (x_train, y_train), (x_test, y_test), label_map
    """
    gzip_dir = download_emnist()

    train_images_path = gzip_dir / f"emnist-{split_name}-train-images-idx3-ubyte.gz"
    train_labels_path = gzip_dir / f"emnist-{split_name}-train-labels-idx1-ubyte.gz"
    test_images_path = gzip_dir / f"emnist-{split_name}-test-images-idx3-ubyte.gz"
    test_labels_path = gzip_dir / f"emnist-{split_name}-test-labels-idx1-ubyte.gz"
    mapping_path = gzip_dir / f"emnist-{split_name}-mapping.txt"

    if not train_images_path.exists():
        raise FileNotFoundError(f"EMNIST split '{split_name}' not found in {gzip_dir}")

    x_train = _read_idx_images(train_images_path)
    y_train = _read_idx_labels(train_labels_path)
    x_test = _read_idx_images(test_images_path)
    y_test = _read_idx_labels(test_labels_path)
    label_map = _read_emnist_mapping(mapping_path)

    # Fix EMNIST orientation: raw files store images transposed (col-major).
    x_train = np.transpose(x_train, (0, 2, 1)).copy()
    x_test = np.transpose(x_test, (0, 2, 1)).copy()

    return (x_train, y_train), (x_test, y_test), label_map


def normalize_and_reshape(
    images: np.ndarray,
    add_channel_dim: bool = True,
) -> np.ndarray:
    """
    Normalize uint8 pixel values [0, 255] to float32 [0.0, 1.0].

    Args:
        images: Array of shape (N, 28, 28).
        add_channel_dim: If True, reshape to (N, 28, 28, 1) for CNN input.
    """
    normalized = images.astype(np.float32) / 255.0
    if add_channel_dim and normalized.ndim == 3:
        normalized = np.expand_dims(normalized, axis=-1)
    return normalized


def stratified_train_val_split(
    x: np.ndarray,
    y: np.ndarray,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split (x, y) into training and validation subsets while preserving class proportions.

    Returns:
        x_train, x_val, y_train, y_val
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_indices.append(cls_idx[:n_val])
        train_indices.append(cls_idx[n_val:])

    train_idx = np.concatenate(train_indices)
    val_idx = np.concatenate(val_indices)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return x[train_idx], x[val_idx], y[train_idx], y[val_idx]
