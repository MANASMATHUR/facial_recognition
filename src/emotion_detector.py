from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np

from . import config, data_utils

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    bbox: Tuple[int, int, int, int]
    label: str
    confidence: float


class EmotionDetector:
    """
    Utility class that encapsulates face detection, feature extraction, and emotion prediction.
    """

    def __init__(
        self,
        model_path: Path,
        scaler_path: Path,
        labels_override: str | None = None,
        min_face_size: int = 80,
        confidence_threshold: float = 0.0,
    ) -> None:
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.min_face_size = min_face_size
        self.confidence_threshold = confidence_threshold

        self.model, self.scaler = self._load_assets()
        self.label_map = self._resolve_labels(labels_override)
        self.face_detector = self._load_face_detector()

    def _load_assets(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found: {self.scaler_path}")

        model = joblib.load(self.model_path)
        scaler = joblib.load(self.scaler_path)
        return model, scaler

    def _resolve_labels(self, override: str | None) -> Dict[int, str]:
        if override:
            labels = override.split(",")
            return {idx: label.strip() for idx, label in enumerate(labels)}

        if hasattr(self.model, "classes_"):
            classes = getattr(self.model, "classes_")
            return {int(idx): config.EMOTION_LABELS.get(int(idx), str(idx)) for idx in classes}

        return config.EMOTION_LABELS

    def _load_face_detector(self) -> cv2.CascadeClassifier:
        cascade_path = ensure_cascade()
        classifier = cv2.CascadeClassifier(str(cascade_path))
        if classifier.empty():
            raise RuntimeError("Failed to load Haar cascade classifier.")
        return classifier

    def detect(self, frame: np.ndarray) -> List[DetectionResult]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )

        detections: List[DetectionResult] = []
        for (x, y, w, h) in faces:
            face = gray[y : y + h, x : x + w]
            face_resized = cv2.resize(face, config.FACE_IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

            features = data_utils.prepare_features(face_resized[np.newaxis, ...])
            features_scaled = self.scaler.transform(features)

            prediction = self.model.predict(features_scaled)[0]
            label = self.label_map.get(int(prediction), str(prediction))

            confidence = 0.0
            if hasattr(self.model, "predict_proba"):
                try:
                    proba = self.model.predict_proba(features_scaled)[0]
                    confidence = float(np.max(proba))
                except Exception:  # pylint: disable=broad-except
                    confidence = 0.0

            if confidence < self.confidence_threshold:
                continue

            detections.append(DetectionResult((x, y, w, h), label, confidence))

        return detections


def ensure_cascade() -> Path:
    cascade_path = config.CASCADE_LOCAL_PATH
    if cascade_path.exists():
        return cascade_path

    logger.info("Downloading Haar cascade to %s", cascade_path)
    cascade_path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    try:
        urllib.request.urlretrieve(config.CASCADE_URL, cascade_path)
    except Exception as exc:  # pylint: disable=broad-except
        raise RuntimeError("Failed to download Haar cascade.") from exc

    return cascade_path

