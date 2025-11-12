# Real-Time Emotion Detection

This project provides a complete pipeline for building a real-time facial emotion detection system using classical machine-learning models. It supports training on the FER2013 dataset or on custom face image datasets and offers two classifiers: a Multi-Layer Perceptron (MLP) and a Support Vector Machine (SVM).

## Features

- Local Binary Pattern (LBP) feature extraction from grayscale facial images.
- Training pipeline for MLP and SVM classifiers with cross-validation and evaluation metrics.
- Model persistence using `joblib` for easy deployment.
- Real-time webcam inference with OpenCV face detection.
- Optional desktop dashboard (Tkinter) with live feed, controls, and prediction history.
- Modular code structure that makes it easy to swap feature extractors or classifiers.

## Project Structure

```
ML Project/
├── data/
│   └── fer2013.csv          
├── models/                   
├── src/
│   ├── config.py
│   ├── data_utils.py
│   ├── feature_extraction.py
│   ├── train.py
│   └── realtime.py
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Download the FER2013 dataset (`fer2013.csv`) from Kaggle and place it inside the `data/` directory. Alternatively, prepare a custom dataset following the structure described below.

## Custom Dataset Layout

For custom training, organize images in a folder per class (emotion) layout:

```
data/custom/
├── angry/
│   ├── img_001.jpg
│   └── ...
├── happy/
│   └── ...
└── surprise/
    └── ...
```

## Training

Run the training script, optionally selecting a dataset or model:

```
python -m src.train --dataset fer2013 --model mlp
python -m src.train --dataset fer2013 --model svm
python -m src.train --dataset custom --custom-path data/custom --model mlp
# Quick experiments on a subset (e.g., 6000 samples)
python -m src.train --dataset fer2013 --model svm --limit-samples 6000
```

Key options:

- `--model`: `mlp` or `svm` (you can run both sequentially).
- `--dataset`: `fer2013` or `custom`.
- `--custom-path`: path to the custom dataset root (required for `custom`).
- `--test-size`: fraction of the dataset to keep for validation (default `0.2`).
- `--grid-search`: set to perform hyperparameter search (default disabled for speed).
- `--limit-samples`: randomly sample a subset of the data for faster iteration.

Models and scalers are saved under `models/`.

## Real-Time Inference

Make sure a trained model exists (e.g., `models/mlp_emotion.joblib`). Then run:

```
python -m src.realtime --model-path models/mlp_emotion.joblib --scaler-path models/mlp_scaler.joblib
```

The script opens a webcam feed, detects faces, extracts features, and overlays the predicted emotion.

## Desktop Dashboard

For a user-friendly interface, launch the Tkinter dashboard:

```
python -m src.dashboard
```

Use the "Browse" buttons to select the saved model and scaler files (defaults populate automatically if the MLP model exists), then click **Start** to begin streaming. The dashboard displays the webcam feed, draws bounding boxes with predicted emotions, and logs recent predictions along with confidence scores. Press **Stop** to release the camera or close the window to exit.

## Notes

- The default face detector uses OpenCV's Haar cascades (`haarcascade_frontalface_default.xml`). The script downloads it automatically if not present.
- Lighting, camera quality, and face positioning affect predictions. Consider fine-tuning thresholds or adding smoothing for production scenarios.
- Training with grid search on FER2013 can be computationally expensive; start with the default settings to validate the pipeline.

## References

- FER2013 dataset: Challenges in Representation Learning: Facial Expression Recognition Challenge (ICML 2013). Source: Kaggle (`challenges-in-representation-learning-facial-expression-recognition-challenge`).
- Local Binary Patterns (LBP): T. Ojala, M. Pietikäinen, and D. Harwood. "A comparative study of texture measures with classification based on featured distributions," Pattern Recognition, 1996.
- Haar cascade face detector: OpenCV Haarcascades (`haarcascade_frontalface_default.xml`).
- Scikit-learn: Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, 2011.

## License

This project is provided for educational purposes. Review the FER2013 dataset license before distribution.

