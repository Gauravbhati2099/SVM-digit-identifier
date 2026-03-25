from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torchvision import datasets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "backend" / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"


@dataclass
class DatasetSummary:
    train_size: int
    test_size: int
    image_shape: tuple[int, int]
    pixel_min: float
    pixel_max: float
    pixel_mean: float
    pixel_std: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an SVM classifier on the MNIST handwritten digits dataset.",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=12000,
        help="Number of MNIST training samples to use. Full MNIST training set is 60000.",
    )
    parser.add_argument(
        "--test-samples",
        type=int,
        default=2000,
        help="Number of MNIST test samples to use. Full MNIST test set is 10000.",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=64,
        help="Number of PCA components used before SVM.",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=5.0,
        help="Regularization strength passed to sklearn.svm.SVC.",
    )
    parser.add_argument(
        "--gamma",
        default="scale",
        help="Gamma passed to sklearn.svm.SVC.",
    )
    parser.add_argument(
        "--kernel",
        default="rbf",
        choices=["linear", "poly", "rbf", "sigmoid"],
        help="Kernel passed to sklearn.svm.SVC.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output-name",
        default="mnist_svm_pipeline.joblib",
        help="Filename for the saved sklearn pipeline artifact.",
    )
    return parser.parse_args()


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_images(images: np.ndarray) -> np.ndarray:
    images = images.astype(np.float32) / 255.0
    images = np.clip(images, 0.0, 1.0)
    return images.reshape(images.shape[0], -1)


def load_mnist_subset(limit: int | None, train: bool) -> tuple[np.ndarray, np.ndarray]:
    dataset = datasets.MNIST(root=str(DATA_DIR), train=train, download=True)
    images = dataset.data.numpy()
    labels = dataset.targets.numpy()

    if limit is not None:
        limit = min(limit, len(labels))
        images = images[:limit]
        labels = labels[:limit]

    processed_images = preprocess_images(images)
    return processed_images, labels.astype(np.int64)


def summarize_dataset(train_features: np.ndarray, test_features: np.ndarray) -> DatasetSummary:
    train_pixels = train_features.reshape(-1)
    return DatasetSummary(
        train_size=int(train_features.shape[0]),
        test_size=int(test_features.shape[0]),
        image_shape=(28, 28),
        pixel_min=float(train_pixels.min()),
        pixel_max=float(train_pixels.max()),
        pixel_mean=float(train_pixels.mean()),
        pixel_std=float(train_pixels.std()),
    )


def build_pipeline(components: int, c: float, gamma: str | float, kernel: str, random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=components, random_state=random_state)),
            (
                "svm",
                SVC(
                    C=c,
                    gamma=gamma,
                    kernel=kernel,
                    probability=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


def collect_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def print_metrics(title: str, metrics: dict[str, float]) -> None:
    print(f"\n{title}")
    for key, value in metrics.items():
        print(f"  {key:>20}: {value:.4f}")


def main() -> None:
    args = parse_args()
    ensure_directories()

    print("Loading MNIST dataset...")
    x_train, y_train = load_mnist_subset(limit=args.train_samples, train=True)
    x_test, y_test = load_mnist_subset(limit=args.test_samples, train=False)

    dataset_summary = summarize_dataset(x_train, x_test)
    print("\nDataset summary")
    for key, value in asdict(dataset_summary).items():
        print(f"  {key:>20}: {value}")

    pipeline = build_pipeline(
        components=args.components,
        c=args.c,
        gamma=args.gamma,
        kernel=args.kernel,
        random_state=args.random_state,
    )

    print("\nTraining SVM pipeline...")
    train_start = time.perf_counter()
    pipeline.fit(x_train, y_train)
    train_seconds = time.perf_counter() - train_start
    print(f"Training completed in {train_seconds:.2f} seconds.")

    print("\nEvaluating model power on the training set and held-out test set...")
    train_predictions = pipeline.predict(x_train)
    test_predictions = pipeline.predict(x_test)

    train_metrics = collect_metrics(y_train, train_predictions)
    test_metrics = collect_metrics(y_test, test_predictions)
    print_metrics("Training scores", train_metrics)
    print_metrics("Test scores", test_metrics)

    print("\nClassification report on test set")
    print(classification_report(y_test, test_predictions, digits=4, zero_division=0))

    matrix = confusion_matrix(y_test, test_predictions)
    print("Confusion matrix on test set")
    print(matrix)

    metadata = {
        "model_type": "SVM classifier",
        "dataset": "MNIST",
        "train_seconds": train_seconds,
        "dataset_summary": asdict(dataset_summary),
        "hyperparameters": {
            "kernel": args.kernel,
            "C": args.c,
            "gamma": args.gamma,
            "pca_components": args.components,
            "random_state": args.random_state,
        },
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "confusion_matrix": matrix.tolist(),
        "classes": list(range(10)),
    }

    output_path = ARTIFACTS_DIR / args.output_name
    metadata_path = output_path.with_suffix(".metrics.json")
    joblib.dump(pipeline, output_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved trained model to: {output_path}")
    print(f"Saved metrics to: {metadata_path}")


if __name__ == "__main__":
    main()
