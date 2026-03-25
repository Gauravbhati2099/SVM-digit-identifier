from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "backend" / "artifacts" / "mnist_svm_pipeline.joblib"


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    return joblib.load(Path(model_path))


def _prepare_grayscale_canvas(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA"):
        background = Image.new("RGBA", image.size, (0, 0, 0, 255))
        composed = Image.alpha_composite(background, image.convert("RGBA"))
        return composed.convert("L")
    return image.convert("L")


def _to_mnist_style(image: Image.Image) -> np.ndarray:
    grayscale = _prepare_grayscale_canvas(image)
    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0

    # Most browser canvases are dark background with light strokes, which already
    # matches MNIST. Invert only when the input looks like dark ink on a light background.
    if pixels.mean() > 0.5:
        pixels = 1.0 - pixels

    pixels = np.clip(pixels, 0.0, 1.0)

    # Crop to the drawn digit so large canvas margins do not dominate the resize.
    mask = pixels > 0.10
    if not np.any(mask):
        return np.zeros((28, 28), dtype=np.float32)

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1

    cropped = pixels[top:bottom, left:right]
    cropped_image = Image.fromarray((cropped * 255).astype(np.uint8), mode="L")

    width, height = cropped_image.size
    if width == 0 or height == 0:
        return np.zeros((28, 28), dtype=np.float32)

    target_inner_size = 20
    scale = target_inner_size / max(width, height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized_digit = cropped_image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.LANCZOS,
    )

    mnist_canvas = Image.new("L", (28, 28), color=0)
    offset_x = (28 - resized_width) // 2
    offset_y = (28 - resized_height) // 2
    mnist_canvas.paste(resized_digit, (offset_x, offset_y))

    mnist_pixels = np.asarray(mnist_canvas, dtype=np.float32) / 255.0

    # Center the mass to better match MNIST digit alignment.
    active = mnist_pixels > 0
    if np.any(active):
        coords = np.argwhere(active)
        weights = mnist_pixels[active]
        center_y = int(round(np.average(coords[:, 0], weights=weights)))
        center_x = int(round(np.average(coords[:, 1], weights=weights)))
        shift_y = 14 - center_y
        shift_x = 14 - center_x
        mnist_pixels = np.roll(mnist_pixels, shift=(shift_y, shift_x), axis=(0, 1))

        if shift_y > 0:
            mnist_pixels[:shift_y, :] = 0
        elif shift_y < 0:
            mnist_pixels[shift_y:, :] = 0

        if shift_x > 0:
            mnist_pixels[:, :shift_x] = 0
        elif shift_x < 0:
            mnist_pixels[:, shift_x:] = 0

    return np.clip(mnist_pixels, 0.0, 1.0)


def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    normalized = _to_mnist_style(image)
    return normalized.reshape(1, -1)


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes))
    return preprocess_pil_image(image)


def predict_digit(model: Any, image_bytes: bytes) -> dict[str, Any]:
    features = preprocess_image_bytes(image_bytes)
    class_ids = np.asarray(model.classes_)
    probabilities = model.predict_proba(features)[0]
    predicted_digit = int(model.predict(features)[0])
    predicted_index = int(np.where(class_ids == predicted_digit)[0][0])
    confidence = float(probabilities[predicted_index] * 100.0)

    return {
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "probabilities": [float(score * 100.0) for score in probabilities],
    }
