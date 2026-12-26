# AI-Based Handwritten Character Recognition System

An end-to-end deep learning and computer vision application that recognizes isolated handwritten English characters and digits from uploaded images or digital drawings.

The project was developed across nine engineering phases, progressing from NumPy image fundamentals and machine learning baselines to CNN models, OpenCV preprocessing, automated testing, and a Streamlit web application.

## 🚀 Live Demo

**Live Application:** [Try Handwritten Character Recognition](https://srajankundar18-handwritten-character-recognition-app-scefim.streamlit.app/)

**GitHub Repository:** [View Source Code](https://github.com/srajankundar18/handwritten-character-recognition)

## Features

- **EMNIST Balanced:** Recognizes 47 classes: digits 0–9, uppercase A–Z, and 11 lowercase letters.
- **MNIST:** Recognizes digits 0–9.
- **OpenCV preprocessing:** Supports RGB, RGBA, grayscale, and normalized floating-point images.
- **Automatic image handling:** Background polarity detection, denoising, Otsu thresholding, noise rejection, and large-image downscaling.
- **Character alignment:** Extracts the character, resizes it proportionally into a 20×20 region, and centers it on a 28×28 canvas.
- **Streamlit interface:** Supports image uploads and interactive drawing.
- **Prediction results:** Displays the predicted character, confidence percentage, and top three candidates.

## Model Progression and Results

| Phase | Model | Dataset | Parameters | Test Accuracy | Test Loss |
|---|---|---|---:|---:|---:|
| 3 | Linear Softmax Baseline | MNIST | 7,850 | 92.07% | 0.2911 |
| 4 | ANN | MNIST | 235,146 | 97.84% | 0.0703 |
| 5 | CNN | MNIST | 422,026 | 99.25% | 0.0267 |
| 6 | CNN | EMNIST Balanced | 426,799 | 87.77% | 0.3649 |

### Error Analysis

The CNN achieved better MNIST performance than the ANN because convolutional layers preserve local spatial patterns such as edges, curves, and loops.

On EMNIST Balanced, visually similar characters can be difficult to distinguish. Common confusions include F/f, L/1/I, 0/O, and q/9. The application therefore displays the top three predictions.

## Project Structure

```text
Handwritten Character Recognition/
├── dataset/
│   └── samples/
├── models/
│   ├── emnist_cnn.keras
│   ├── emnist_label_map.json
│   ├── emnist_training_history.json
│   └── mnist_cnn.keras
├── notebooks/
│   ├── phase1_image_fundamentals.py
│   ├── phase2_dataset_preparation.py
│   ├── phase3_baseline.py
│   ├── phase4_ann_mnist.py
│   ├── phase5_cnn_mnist.py
│   ├── phase6_emnist_characters.py
│   ├── phase7_image_preprocessing.py
│   └── outputs/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── cnn_model.py
│   ├── evaluate.py
│   ├── train.py
│   ├── preprocessing.py
│   └── predict.py
├── tests/
│   └── test_pipeline.py
├── app.py
├── requirements.txt
├── packages.txt
├── .gitignore
├── README.md
└── .streamlit/
    └── config.toml
```

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- OpenCV
- Matplotlib
- Pandas
- Streamlit
- Unittest

## Local Installation and Usage

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Run automated tests

```powershell
python -m unittest discover -s tests -v
```

The current automated test suite contains 11 tests covering preprocessing, invalid inputs, and model inference. All 11 tests passed during local verification.

### 4. Launch the application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

### 5. Retrain models (optional)

```powershell
python -m src.train --dataset emnist --epochs 15 --batch-size 256
python -m src.train --dataset mnist --epochs 15 --batch-size 128
```

## Deployment

The application is successfully deployed using **Streamlit Community Cloud**.

- **Live Application:** [Open Handwritten Character Recognition](https://srajankundar18-handwritten-character-recognition-app-scefim.streamlit.app/)
- **Platform:** Streamlit Community Cloud
- **Source Code:** GitHub
- **Main Application File:** `app.py`

The application is publicly accessible and supports handwritten character recognition through image uploads and an interactive drawing canvas.

## Future Improvements

- Apply data augmentation to improve EMNIST recognition.
- Experiment with deeper CNN architectures.
- Improve recognition of visually similar characters.
- Extend the system to recognize complete words and handwritten sentences using character segmentation or CRNN with CTC loss.
