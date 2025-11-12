from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
from .emotion_detector import EmotionDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time emotion detection.")
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to the trained classifier (.joblib).",
    )
    parser.add_argument(
        "--scaler-path",
        type=Path,
        required=True,
        help="Path to the fitted scaler (.joblib).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Index of the webcam to use.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=80,
        help="Minimum face size (pixels) for detection.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="Minimum prediction probability to display the label.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        help="Optional comma-separated list of class labels to override defaults.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    detector = EmotionDetector(
        model_path=args.model_path,
        scaler_path=args.scaler_path,
        labels_override=args.labels,
        min_face_size=args.min_size,
        confidence_threshold=args.confidence_threshold,
    )

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    logger.info("Starting real-time emotion detection. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame from camera.")
                break

            detections = detector.detect(frame)
            for detection in detections:
                x, y, w, h = detection.bbox
                if detection.confidence:
                    text = f"{detection.label} ({detection.confidence:.2f})"
                else:
                    text = detection.label

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Emotion Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

