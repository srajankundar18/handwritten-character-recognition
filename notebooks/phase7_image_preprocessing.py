"""
Phase 7: OpenCV Image Processing & End-to-End Model Verification

Tests src/preprocessing.py on realistic noisy, off-center, multi-sized handwritten
images (both dark-on-light paper photos and white-on-black drawings), verifies
blank-image error handling, and runs our trained EMNIST CNN (models/emnist_cnn.keras)
to confirm the preprocessed 28x28x1 tensors produce accurate real predictions.
"""

import json
from pathlib import Path
import sys
import cv2
import matplotlib
import numpy as np
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import preprocess_image

SAMPLES_DIR = PROJECT_ROOT / "dataset" / "samples"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"


def create_noisy_paper_samples() -> list[tuple[str, Path]]:
    """Generate realistic off-center, noisy paper-style test images for A, 7, Q, B."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(99)
    created: list[tuple[str, Path]] = []

    def add_paper_noise(canvas: np.ndarray) -> np.ndarray:
        # Subtle uneven lighting gradient + paper grain + tiny dust specks
        h, w, _ = canvas.shape
        grad = np.linspace(-18, 12, w, dtype=np.float32)[None, :, None]
        noise = rng.normal(0, 5, size=canvas.shape).astype(np.float32)
        noisy = np.clip(canvas.astype(np.float32) + grad + noise, 0, 255).astype(np.uint8)
        for _ in range(12):
            sx, sy = int(rng.integers(5, w - 5)), int(rng.integers(5, h - 5))
            cv2.circle(noisy, (sx, sy), 1, (80, 80, 80), -1)
        return noisy

    # 1. Off-center 'A' on rectangular paper (240x180)
    img_a = np.full((180, 240, 3), (236, 238, 240), dtype=np.uint8)
    ink = (30, 30, 35)
    cv2.line(img_a, (165, 35), (125, 145), ink, 10, cv2.LINE_AA)
    cv2.line(img_a, (165, 35), (205, 145), ink, 10, cv2.LINE_AA)
    cv2.line(img_a, (139, 102), (191, 102), ink, 9, cv2.LINE_AA)
    path_a = SAMPLES_DIR / "test_char_A.png"
    cv2.imwrite(str(path_a), add_paper_noise(img_a))
    created.append(("A", path_a))

    # 2. Phase 1 sample digit '7' (already exists)
    path_7 = SAMPLES_DIR / "sample_digit_7.png"
    if path_7.exists():
        created.append(("7", path_7))

    # 3. Off-center 'Q' in dark ink
    img_q = np.full((200, 200, 3), (242, 240, 235), dtype=np.uint8)
    cv2.ellipse(img_q, (85, 85), (42, 50), 0, 0, 360, (25, 35, 60), 11, cv2.LINE_AA)
    cv2.line(img_q, (92, 100), (132, 145), (25, 35, 60), 11, cv2.LINE_AA)
    path_q = SAMPLES_DIR / "test_char_Q.png"
    cv2.imwrite(str(path_q), add_paper_noise(img_q))
    created.append(("Q", path_q))

    # 4. Light-on-dark canvas '3' (testing auto polarity detection)
    img_3 = np.full((160, 160, 3), (12, 12, 12), dtype=np.uint8)
    cv2.ellipse(img_3, (78, 55), (28, 24), 0, -140, 105, (245, 245, 245), 10, cv2.LINE_AA)
    cv2.ellipse(img_3, (78, 103), (30, 26), 0, -105, 145, (245, 245, 245), 10, cv2.LINE_AA)
    path_3 = SAMPLES_DIR / "test_char_3_darkbg.png"
    cv2.imwrite(str(path_3), img_3)
    created.append(("3", path_3))

    return created


def main() -> None:
    model_path = MODELS_DIR / "emnist_cnn.keras"
    label_map_path = MODELS_DIR / "emnist_label_map.json"
    model = tf.keras.models.load_model(model_path)
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = {int(k): v for k, v in json.load(f).items()}

    samples = create_noisy_paper_samples()

    # Verify blank-image rejection works cleanly
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    try:
        preprocess_image(blank)
        raise AssertionError("Blank image should have raised ValueError")
    except ValueError as err:
        print(f"Blank-image guard verified -> ValueError: {err}\n")

    fig, axes = plt.subplots(len(samples), 5, figsize=(15, len(samples) * 3.0))
    print("=== Phase 7 End-to-End Preprocessing + EMNIST CNN Predictions ===")

    for row_idx, (expected_char, img_path) in enumerate(samples):
        res = preprocess_image(img_path)
        probs = model.predict(res.model_input, verbose=0)[0]
        top3 = np.argsort(probs)[::-1][:3]
        pred_char = label_map[int(top3[0])]
        top3_str = " | ".join(f"{label_map[int(c)]}:{probs[c]*100:.1f}%" for c in top3)

        print(
            f"  File: {img_path.name:22s} | Expected: '{expected_char}' | "
            f"BBox: {res.bbox} | Pred: '{pred_char}' ({top3_str})"
        )

        raw_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        panels = [
            (raw_rgb, "1. Original Upload", None),
            (res.grayscale, "2. Grayscale", "gray"),
            (res.binary, "3. Threshold & Denoise", "gray"),
            (res.annotated, f"4. BBox {res.bbox}", None),
            (res.img_28x28, f"5. 28x28 Input\nPred: '{pred_char}' ({probs[top3[0]]*100:.1f}%)", "gray"),
        ]

        for col_idx, (img_panel, title, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_panel, cmap=cmap)
            color = "#15803d" if (col_idx == 4 and pred_char == expected_char) else "black"
            ax.set_title(title, fontsize=9, color=color)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Phase 7: OpenCV Preprocessing Pipeline -> EMNIST CNN Predictions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path = OUTPUT_DIR / "phase7_preprocessing_pipeline.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved pipeline visualization to: {out_path}")


if __name__ == "__main__":
    main()
