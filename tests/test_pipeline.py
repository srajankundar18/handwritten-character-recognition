"""
Phase 9: Automated Unit & Integration Tests for Preprocessing and Inference.

Tests:
1. Valid image formats (BGR, Grayscale, RGBA transparent, float32 [0,1], large photo).
2. Invalid uploads & edge cases (empty bytes, corrupt bytes, missing path, blank canvas, tiny noise).
3. End-to-end EMNIST & MNIST CNN predictions across diverse handwritten characters.
"""

from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import CharacterPredictor
from src.preprocessing import preprocess_image


SAMPLES_DIR = PROJECT_ROOT / "dataset" / "samples"


class TestPreprocessing(unittest.TestCase):
    """Validate OpenCV preprocessing across valid inputs and invalid edge cases."""

    def test_valid_rgb_paper_image(self) -> None:
        res = preprocess_image(SAMPLES_DIR / "test_char_A.png")
        self.assertEqual(res.model_input.shape, (1, 28, 28, 1))
        self.assertEqual(res.model_input.dtype, np.float32)
        self.assertGreaterEqual(float(res.model_input.min()), 0.0)
        self.assertLessEqual(float(res.model_input.max()), 1.0)
        self.assertAlmostEqual(float(res.model_input.max()), 1.0, places=5)

    def test_rgba_transparent_canvas_image(self) -> None:
        # Simulate transparent RGBA drawing with black ink stroke
        rgba = np.zeros((200, 200, 4), dtype=np.uint8)
        cv2.circle(rgba, (100, 100), 45, (0, 0, 0, 255), thickness=12)
        res = preprocess_image(rgba)
        self.assertEqual(res.model_input.shape, (1, 28, 28, 1))
        self.assertGreater(float(res.model_input.max()), 0.9)

    def test_float32_normalized_input_array(self) -> None:
        # Float32 white-on-black character in [0.0, 1.0]
        arr = np.zeros((120, 120), dtype=np.float32)
        cv2.rectangle(arr, (35, 25), (85, 95), 1.0, thickness=8)
        res = preprocess_image(arr)
        self.assertEqual(res.model_input.shape, (1, 28, 28, 1))
        self.assertGreater(float(res.model_input.max()), 0.9)

    def test_large_image_downscaling(self) -> None:
        large = np.full((1600, 2000, 3), 245, dtype=np.uint8)
        cv2.putText(large, "E", (750, 1050), cv2.FONT_HERSHEY_SIMPLEX, 22, (20, 20, 20), 40)
        res = preprocess_image(large)
        self.assertLessEqual(max(res.grayscale.shape), 800)
        self.assertEqual(res.model_input.shape, (1, 28, 28, 1))

    def test_invalid_uploads_raise_value_error(self) -> None:
        invalid_cases = [
            b"",                                          # empty upload
            b"not-an-image-plain-text-file",              # corrupt bytes
            np.full((100, 100, 3), 255, dtype=np.uint8),  # blank white page
            np.zeros((100, 100, 3), dtype=np.uint8),      # blank black page
            np.zeros((0, 0, 3), dtype=np.uint8),          # empty array
        ]
        for bad_input in invalid_cases:
            with self.assertRaises(ValueError):
                preprocess_image(bad_input)

    def test_tiny_speck_rejected(self) -> None:
        speck = np.full((100, 100, 3), 255, dtype=np.uint8)
        speck[50, 50] = (0, 0, 0)  # single 1x1 noise pixel
        with self.assertRaises(ValueError):
            preprocess_image(speck)

    def test_missing_file_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_image(SAMPLES_DIR / "does_not_exist_123.png")


class TestInferenceEndToEnd(unittest.TestCase):
    """Verify EMNIST and MNIST CNN predictions on diverse handwritten samples."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.emnist_predictor = CharacterPredictor("emnist")
        cls.mnist_predictor = CharacterPredictor("mnist")

    def test_emnist_sample_predictions(self) -> None:
        expected_samples = [
            ("test_char_A.png", "A"),
            ("test_char_Q.png", "Q"),
            ("test_char_3_darkbg.png", "3"),
        ]
        for filename, expected_char in expected_samples:
            res = self.emnist_predictor.predict(SAMPLES_DIR / filename, top_k=3)
            self.assertEqual(res.predicted_char, expected_char)
            self.assertEqual(len(res.top_k), 3)
            self.assertGreaterEqual(res.confidence_pct, 90.0)
            confs = [c for _, c in res.top_k]
            self.assertEqual(confs, sorted(confs, reverse=True))

    def test_raw_bytes_upload_prediction(self) -> None:
        raw_bytes = (SAMPLES_DIR / "test_char_Q.png").read_bytes()
        res = self.emnist_predictor.predict(raw_bytes, top_k=3)
        self.assertEqual(res.predicted_char, "Q")

    def test_mnist_digit_prediction(self) -> None:
        res = self.mnist_predictor.predict(SAMPLES_DIR / "test_char_3_darkbg.png", top_k=3)
        self.assertEqual(res.predicted_char, "3")
        self.assertIn(res.predicted_char, [str(i) for i in range(10)])

    def test_synthetic_handwritten_characters(self) -> None:
        # Draw bold 'E' and '8' on light paper and verify predictions
        img_e = np.full((180, 180, 3), 240, dtype=np.uint8)
        cv2.line(img_e, (50, 35), (50, 145), (20, 20, 20), 12, cv2.LINE_AA)
        cv2.line(img_e, (50, 35), (125, 35), (20, 20, 20), 12, cv2.LINE_AA)
        cv2.line(img_e, (50, 90), (115, 90), (20, 20, 20), 12, cv2.LINE_AA)
        cv2.line(img_e, (50, 145), (125, 145), (20, 20, 20), 12, cv2.LINE_AA)

        res_e = self.emnist_predictor.predict(img_e, top_k=3)
        self.assertEqual(res_e.predicted_char, "E")

        img_8 = np.full((180, 180, 3), 240, dtype=np.uint8)
        cv2.ellipse(img_8, (90, 62), (28, 25), 0, 0, 360, (20, 20, 20), 11, cv2.LINE_AA)
        cv2.ellipse(img_8, (90, 118), (32, 28), 0, 0, 360, (20, 20, 20), 11, cv2.LINE_AA)

        res_8 = self.mnist_predictor.predict(img_8, top_k=3)
        self.assertEqual(res_8.predicted_char, "8")


if __name__ == "__main__":
    unittest.main(verbosity=2)
