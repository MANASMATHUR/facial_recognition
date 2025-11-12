from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config, data_utils

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train emotion detection classifiers.")
    parser.add_argument(
        "--dataset",
        choices=["fer2013", "custom"],
        default="fer2013",
        help="Dataset to use for training.",
    )
    parser.add_argument(
        "--usage",
        choices=["Training", "PublicTest", "PrivateTest"],
        default="Training",
        help="FER2013 usage split to load (ignored for custom datasets).",
    )
    parser.add_argument(
        "--custom-path",
        type=Path,
        help="Root directory for a custom dataset organized by class folders.",
    )
    parser.add_argument(
        "--model",
        choices=["mlp", "svm"],
        default="mlp",
        help="Classifier to train.",
    )
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Perform a small grid search for hyperparameter tuning.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to reserve for validation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs for grid search (if enabled).",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Persist classification report to disk.",
    )
    parser.add_argument(
        "--limit-samples",
        type=int,
        help="Optionally limit the number of samples for quicker experiments.",
    )
    return parser.parse_args()


def get_dataset(
    dataset: str,
    usage: str,
    custom_path: Path | None,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    if dataset == "fer2013":
        images, labels = data_utils.load_fer2013(config.FER2013_CSV, usage=usage)
        class_map = config.EMOTION_LABELS
        return images, labels, class_map

    if custom_path is None:
        raise ValueError("You must pass --custom-path when dataset='custom'.")

    images, labels, class_names = data_utils.load_custom_dataset(custom_path)
    class_map = {idx: name for idx, name in enumerate(class_names)}
    return images, labels, class_map


def build_model(model_name: str, random_state: int) -> Tuple[object, dict]:
    if model_name == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(512, 256),
            activation="relu",
            solver="adam",
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=random_state,
        )
        param_grid = {
            "hidden_layer_sizes": [(512, 256), (256, 128)],
            "alpha": [1e-4, 1e-3],
        }
        return estimator, param_grid

    if model_name == "svm":
        estimator = SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        )
        param_grid = {
            "C": [1.0, 2.0, 5.0],
            "gamma": ["scale", 0.01, 0.001],
        }
        return estimator, param_grid

    raise ValueError(f"Unknown model name: {model_name}")


def main() -> None:
    args = parse_args()

    logger.info("Loading dataset: %s", args.dataset)
    images, labels, class_map = get_dataset(args.dataset, args.usage, args.custom_path)
    logger.info("Loaded %d samples across %d classes", len(images), len(set(labels)))

    if args.limit_samples is not None and 0 < args.limit_samples < len(images):
        logger.info("Subsampling dataset to %d samples", args.limit_samples)
        rng = np.random.default_rng(args.random_state)
        indices = rng.choice(len(images), size=args.limit_samples, replace=False)
        images = images[indices]
        labels = labels[indices]
        logger.info("Subsampled dataset size: %d", len(images))

    logger.info("Extracting features (LBP)")
    features = data_utils.prepare_features(images)

    X_train, X_val, y_train, y_val = data_utils.split_dataset(
        features,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    estimator, param_grid = build_model(args.model, args.random_state)

    if args.grid_search:
        logger.info("Running grid search")
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=3,
            scoring="accuracy",
            n_jobs=args.n_jobs,
            verbose=1,
        )
        search.fit(X_train_scaled, y_train)
        model = search.best_estimator_
        logger.info("Best params: %s", search.best_params_)
    else:
        logger.info("Training %s classifier", args.model.upper())
        model = estimator
        model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, y_pred)
    logger.info("Validation accuracy: %.3f", accuracy)

    label_indices = sorted(class_map.keys())
    target_names = [class_map[i] for i in label_indices]
    report = classification_report(
        y_val,
        y_pred,
        labels=label_indices,
        target_names=target_names,
        zero_division=0,
    )
    logger.info("Classification report:\n%s", report)

    cm = confusion_matrix(y_val, y_pred, labels=label_indices)
    logger.info("Confusion matrix:\n%s", cm)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODEL_DIR / config.MODEL_FILENAME_TEMPLATE.format(model_name=args.model)
    scaler_path = config.MODEL_DIR / config.SCALER_FILENAME_TEMPLATE.format(model_name=args.model)

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    logger.info("Saved model to %s", model_path)
    logger.info("Saved scaler to %s", scaler_path)

    if args.save_report:
        report_path = config.MODEL_DIR / config.REPORT_FILENAME_TEMPLATE.format(model_name=args.model)
        with report_path.open("w", encoding="utf-8") as f:
            f.write(f"Validation accuracy: {accuracy:.4f}\n\n")
            f.write("Classification report:\n")
            f.write(report)
            f.write("\n\nConfusion matrix:\n")
            np.savetxt(f, cm, fmt="%d")
        logger.info("Saved report to %s", report_path)


if __name__ == "__main__":
    main()

