
"""
OpenCV image preprocessing pipeline for Handwritten Character Recognition.

Transforms uploaded or drawn images into the exact
28x28x1 float32 [0.0, 1.0] format used to train EMNIST/MNIST.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


TARGET_SIZE = 28
INNER_BOX_SIZE = 20
MAX_IMAGE_DIM = 800
MIN_FOREGROUND_PIXELS = 10


@dataclass
class PreprocessResult:
    """Container for the final model tensor and intermediate image stages."""

    model_input: np.ndarray
    img_28x28: np.ndarray
    grayscale: np.ndarray
    binary: np.ndarray
    bbox: tuple[int, int, int, int]
    annotated: np.ndarray


def load_image_from_source(source: str | Path | bytes | np.ndarray) -> np.ndarray:
    """
    Load an image from a path, raw bytes, or NumPy array.

    Returns BGR uint8 format, handles RGBA transparency,
    normalized float32 arrays, and oversized images.
    """

    if isinstance(source, (str, Path)):
        path = Path(source)

        if not path.is_file():
            raise ValueError(f"Image file does not exist: {source}")

        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if img is None:
            raise ValueError(f"Could not decode image from path: {source}")

    elif isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise ValueError("Uploaded image is empty.")

        buf = np.frombuffer(source, dtype=np.uint8)

        try:
            img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        except cv2.error as exc:
            raise ValueError("Uploaded file is not a valid image.") from exc

        if img is None:
            raise ValueError("Uploaded file is not a valid or supported image.")

    elif isinstance(source, np.ndarray):
        img = source.copy()

    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")

    if img.size == 0 or img.ndim not in (2, 3):
        raise ValueError("Image must be a non-empty 2D grayscale or 3D color image.")

    if img.ndim == 3 and img.shape[2] not in (3, 4):
        raise ValueError("Color images must have 3 or 4 channels.")

    # Correctly scale normalized floating-point images.
    if np.issubdtype(img.dtype, np.floating):
        if not np.all(np.isfinite(img)):
            raise ValueError("Image contains invalid numeric values.")

        if img.min() >= 0.0 and img.max() <= 1.0:
            img = img * 255.0

    img = np.clip(img, 0, 255).astype(np.uint8)

    # Composite transparent RGBA pixels onto a white background.
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        foreground = img[:, :, :3].astype(np.float32)
        white_background = np.full_like(foreground, 255.0)

        img = (
            foreground * alpha
            + white_background * (1.0 - alpha)
        ).astype(np.uint8)

    elif img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Downscale oversized images while preserving aspect ratio.
    h, w = img.shape[:2]
    largest_dim = max(h, w)

    if largest_dim > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / largest_dim

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        img = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA,
        )

    return img


def to_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""

    if img_bgr.ndim == 2:
        return img_bgr

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def threshold_and_denoise(gray: np.ndarray) -> np.ndarray:
    """
    Separate foreground character strokes from the background.

    Supports dark ink on light paper and white ink on a dark canvas.
    """

    h, w = gray.shape
    min_dim = min(h, w)

    if min_dim >= 40:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    else:
        blurred = gray.copy()

    border_pixels = np.concatenate([
        blurred[0, :],
        blurred[-1, :],
        blurred[:, 0],
        blurred[:, -1],
    ])

    is_light_background = float(np.median(border_pixels)) > 127.0

    thresh_flag = (
        cv2.THRESH_BINARY_INV
        if is_light_background
        else cv2.THRESH_BINARY
    )

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        thresh_flag + cv2.THRESH_OTSU,
    )

    if min_dim >= 60:
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
            iterations=1,
        )

    return binary


def detect_character_bbox(binary: np.ndarray) -> tuple[int, int, int, int]:
    """
    Detect the character bounding box using external contours.
    Reject images containing only tiny noise.
    """

    foreground_pixels = cv2.countNonZero(binary)

    if foreground_pixels < MIN_FOREGROUND_PIXELS:
        raise ValueError(
            "No valid handwritten character detected. "
            "The image contains too little foreground information."
        )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        raise ValueError("No handwritten character detected.")

    areas = [cv2.contourArea(c) for c in contours]
    max_area = max(areas)

    if max_area <= 0:
        ys, xs = np.where(binary > 0)

        if len(xs) == 0:
            raise ValueError("No handwritten character detected.")

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        return (
            x_min,
            y_min,
            max(1, x_max - x_min + 1),
            max(1, y_max - y_min + 1),
        )

    min_valid_area = max(4.0, max_area * 0.02)

    valid_boxes = [
        cv2.boundingRect(c)
        for c, area in zip(contours, areas)
        if area >= min_valid_area
    ]

    if not valid_boxes:
        valid_boxes = [
            cv2.boundingRect(contours[int(np.argmax(areas))])
        ]

    x_min = min(bx for bx, _, _, _ in valid_boxes)
    y_min = min(by for _, by, _, _ in valid_boxes)

    x_max = max(bx + bw for bx, _, bw, _ in valid_boxes)
    y_max = max(by + bh for _, by, _, bh in valid_boxes)

    return x_min, y_min, x_max - x_min, y_max - y_min


def resize_and_center(crop: np.ndarray) -> np.ndarray:
    """
    Resize character into a 20x20 box and center it
    on a 28x28 black canvas.
    """

    ch, cw = crop.shape

    scale = INNER_BOX_SIZE / max(ch, cw)

    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    interpolation = (
        cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=interpolation,
    )

    canvas = np.zeros(
        (TARGET_SIZE, TARGET_SIZE),
        dtype=np.uint8,
    )

    y_off = (TARGET_SIZE - new_h) // 2
    x_off = (TARGET_SIZE - new_w) // 2

    canvas[
        y_off:y_off + new_h,
        x_off:x_off + new_w,
    ] = resized

    total_mass = float(canvas.sum())

    if total_mass > 0:
        ys, xs = np.indices(canvas.shape)

        cy = float((ys * canvas).sum() / total_mass)
        cx = float((xs * canvas).sum() / total_mass)

        shift_x = int(round((TARGET_SIZE / 2.0) - cx))
        shift_y = int(round((TARGET_SIZE / 2.0) - cy))

        shift_x = max(
            -x_off,
            min(TARGET_SIZE - (x_off + new_w), shift_x),
        )

        shift_y = max(
            -y_off,
            min(TARGET_SIZE - (y_off + new_h), shift_y),
        )

        matrix = np.float32([
            [1, 0, shift_x],
            [0, 1, shift_y],
        ])

        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (TARGET_SIZE, TARGET_SIZE),
        )

    max_val = int(canvas.max())

    if 0 < max_val < 255:
        canvas = np.clip(
            canvas.astype(np.float32) * (255.0 / max_val),
            0,
            255,
        ).astype(np.uint8)

    return canvas


def preprocess_image(
    source: str | Path | bytes | np.ndarray,
) -> PreprocessResult:
    """
    Run the complete preprocessing pipeline.

    Returns model input with shape (1, 28, 28, 1).
    """

    img_bgr = load_image_from_source(source)

    gray = to_grayscale(img_bgr)

    binary = threshold_and_denoise(gray)

    x, y, w, h = detect_character_bbox(binary)

    crop = binary[y:y + h, x:x + w]

    img_28x28 = resize_and_center(crop)

    model_input = (
        img_28x28.astype(np.float32) / 255.0
    )[np.newaxis, ..., np.newaxis]

    annotated_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB,
    )

    thickness = max(2, min(img_bgr.shape[:2]) // 60)

    cv2.rectangle(
        annotated_rgb,
        (x, y),
        (x + w, y + h),
        (34, 197, 94),
        thickness,
    )

    return PreprocessResult(
        model_input=model_input,
        img_28x28=img_28x28,
        grayscale=gray,
        binary=binary,
        bbox=(x, y, w, h),
        annotated=annotated_rgb,
    )
