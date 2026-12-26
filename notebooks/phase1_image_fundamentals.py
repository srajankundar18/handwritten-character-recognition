"""
Phase 1: Image Fundamentals & NumPy Representation

This script introduces how computers represent images as NumPy arrays:
1. Creating and saving sample handwritten-style images (RGB and Grayscale).
2. Loading images with OpenCV and understanding BGR vs. RGB channel order.
3. Inspecting shape, dimensions, data type (uint8), and pixel intensity ranges (0-255).
4. Converting an RGB image to grayscale and resizing it to 28x28 (model input size).
5. Visualizing the image, individual color channels, and raw pixel values with Matplotlib.
"""

from pathlib import Path
import cv2
import matplotlib
import numpy as np

# Use non-interactive backend when running in headless/script mode so saving never blocks.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "dataset" / "samples"
OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"


def create_sample_handwritten_image(save_path: Path) -> Path:
    """Create a realistic sample RGB image of a handwritten-style '7' on light paper."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a 140x140 off-white RGB canvas (shape: Height=140, Width=140, Channels=3)
    # In OpenCV, color order is BGR (Blue, Green, Red).
    canvas_bgr = np.full((140, 140, 3), fill_value=(240, 244, 248), dtype=np.uint8)

    # Draw a dark-blue ink stroke shaped like the digit '7'
    ink_bgr = (110, 45, 20)  # Dark navy blue in BGR
    cv2.line(canvas_bgr, (32, 32), (105, 30), ink_bgr, thickness=9, lineType=cv2.LINE_AA)
    cv2.line(canvas_bgr, (105, 30), (55, 115), ink_bgr, thickness=9, lineType=cv2.LINE_AA)
    cv2.line(canvas_bgr, (56, 72), (88, 72), ink_bgr, thickness=6, lineType=cv2.LINE_AA)

    cv2.imwrite(str(save_path), canvas_bgr)
    return save_path


def inspect_array(name: str, arr: np.ndarray) -> None:
    """Print key NumPy properties of an image array."""
    print(f"--- {name} ---")
    print(f"  Shape      : {arr.shape}  (Height, Width{', Channels' if arr.ndim == 3 else ''})")
    print(f"  Dimensions : {arr.ndim}D array")
    print(f"  Dtype      : {arr.dtype}  (each pixel value stored as 8-bit unsigned int: 0..255)")
    print(f"  Total elems: {arr.size}")
    print(f"  Min / Max  : {arr.min()} / {arr.max()}")


def print_numeric_grid(img_28x28: np.ndarray) -> None:
    """Print a 28x28 grayscale image as compact numbers (0-9 scale) so pixels are visible."""
    scaled = (img_28x28 / 255.0 * 9).astype(int)
    print("\n--- 28x28 Normalized Intensity Grid (0=background, 9=brightest stroke) ---")
    for row in scaled:
        print(" ".join(str(val) if val > 0 else "." for val in row))


def visualize_fundamentals(
    img_rgb: np.ndarray,
    img_gray: np.ndarray,
    img_28x28_inv: np.ndarray,
    save_path: Path,
) -> None:
    """Save a multi-panel visualization explaining RGB channels, grayscale, and 28x28 format."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # Row 1: RGB image and its R, G, B channels
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title(f"RGB Image\nshape={img_rgb.shape}")

    axes[0, 1].imshow(img_rgb[:, :, 0], cmap="Reds")
    axes[0, 1].set_title("Red Channel (index 0)")

    axes[0, 2].imshow(img_rgb[:, :, 2], cmap="Blues")
    axes[0, 2].set_title("Blue Channel (index 2)")

    # Row 2: Grayscale, Inverted (MNIST-style), and 28x28 Pixel Grid
    axes[1, 0].imshow(img_gray, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title(f"Grayscale (Dark ink on Light)\nshape={img_gray.shape}")

    img_inv = 255 - img_gray
    axes[1, 1].imshow(img_inv, cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title("Inverted (White ink on Black)")

    axes[1, 2].imshow(img_28x28_inv, cmap="gray", vmin=0, vmax=255)
    axes[1, 2].set_title(f"Resized 28x28 (Model Input)\nshape={img_28x28_inv.shape}")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    sample_path = SAMPLES_DIR / "sample_digit_7.png"
    create_sample_handwritten_image(sample_path)
    print(f"Saved sample image to: {sample_path}\n")

    # 1. Load image using OpenCV (loads as BGR by default!)
    img_bgr = cv2.imread(str(sample_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image at {sample_path}")

    # 2. Convert BGR -> RGB for standard display, and BGR -> Grayscale (2D array)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 3. Inspect array properties
    inspect_array("Original RGB Image", img_rgb)
    inspect_array("Grayscale Image", img_gray)

    # 4. Invert colors (MNIST/EMNIST use white strokes on black background) & resize to 28x28
    img_inverted = 255 - img_gray
    img_28x28 = cv2.resize(img_inverted, (28, 28), interpolation=cv2.INTER_AREA)
    inspect_array("Resized 28x28 Inverted Image", img_28x28)

    # 5. Show a single pixel's RGB vs Grayscale value at the stroke center
    y, x = 31, 65
    print(f"\nPixel at (row={y}, col={x}):")
    print(f"  RGB value       : {img_rgb[y, x]}  -> [R={img_rgb[y, x, 0]}, G={img_rgb[y, x, 1]}, B={img_rgb[y, x, 2]}]")
    print(f"  Grayscale value : {img_gray[y, x]}")

    # 6. Print the 28x28 pixel grid in terminal
    print_numeric_grid(img_28x28)

    # 7. Save Matplotlib visualization
    viz_path = OUTPUT_DIR / "phase1_image_fundamentals.png"
    visualize_fundamentals(img_rgb, img_gray, img_28x28, viz_path)
    print(f"\nSaved Phase 1 visualization to: {viz_path}")


if __name__ == "__main__":
    main()
