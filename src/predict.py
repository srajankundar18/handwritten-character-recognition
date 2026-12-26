"""
Inference module for Handwritten Character Recognition.

Loads a trained Keras CNN model and its class-label mapping, preprocesses input
images via src/preprocessing.py, and returns the predicted character, confidence
percentage, and Top-K candidate predictions.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import PreprocessResult, preprocess_image

MODELS_DIR = PROJECT_ROOT / "models"


@dataclass
class PredictionResult:
    """Structured prediction output consumed by the CLI and Streamlit UI."""

    predicted_char: str
    confidence_pct: float
    top_k: list[tuple[str, float]]  # [(character, confidence_pct), ...]
    preprocess: PreprocessResult


class CharacterPredictor:
    """Loads a trained CNN + label map once and runs single-character inference."""

    def __init__(self, model_name: str = "emnist") -> None:
        self.model_name = model_name.lower()
        if self.model_name == "emnist":
            self.model_path = MODELS_DIR / "emnist_cnn.keras"
            self.label_map_path = MODELS_DIR / "emnist_label_map.json"
            default_map = None
        elif self.model_name == "mnist":
            self.model_path = MODELS_DIR / "mnist_cnn.keras"
            self.label_map_path = MODELS_DIR / "mnist_label_map.json"
            default_map = {i: str(i) for i in range(10)}
        else:
            raise ValueError(f"Unknown model_name '{model_name}'. Expected 'emnist' or 'mnist'.")

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run src/train.py first."
            )

        self.model = tf.keras.models.load_model(self.model_path)

        if self.label_map_path.exists():
            with open(self.label_map_path, "r", encoding="utf-8") as f:
                self.label_map = {int(k): v for k, v in json.load(f).items()}
        elif default_map is not None:
            self.label_map = default_map
        else:
            raise FileNotFoundError(f"Label map not found at {self.label_map_path}.")

    def predict(
        self,
        image_source: str | Path | bytes | np.ndarray,
        top_k: int = 3,
    ) -> PredictionResult:
        """Preprocess an image and return Top-K character predictions."""
        prep = preprocess_image(image_source)
        probs = self.model.predict(prep.model_input, verbose=0)[0]

        k = max(1, min(top_k, len(probs)))
        top_indices = np.argsort(probs)[::-1][:k]
        top_predictions = [
            (self.label_map[int(idx)], round(float(probs[idx]) * 100.0, 2))
            for idx in top_indices
        ]

        best_char, best_conf = top_predictions[0]
        return PredictionResult(
            predicted_char=best_char,
            confidence_pct=best_conf,
            top_k=top_predictions,
            preprocess=prep,
        )
