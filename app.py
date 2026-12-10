"""
Flask backend server for the Visual Intelligence-Based Handwritten Character
Classification System (OCR & Document Processing • Digits 0–9).

Provides:
  - GET  /                  : Single-page OCR & Document Processing dashboard
  - GET  /api/status        : Current model availability status
  - POST /api/reload-model  : Hot-reload model/mnist_model.keras without restart
  - POST /api/predict       : Preprocess uploaded digit image and run inference
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Suppress verbose TensorFlow C++ startup logs before importing tensorflow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from utils.preprocess import preprocess_image

BASE_DIR = Path(__file__).resolve().parent
MODEL_RELATIVE_PATH = "model/mnist_model.keras"
MODEL_ABSOLUTE_PATH = BASE_DIR / "model" / "mnist_model.keras"
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Global model reference protected by a lock for safe hot-reloading during inference
model: Optional[Any] = None
model_status_message: str = "Waiting for mnist_model.keras"
_model_lock = threading.Lock()


def _import_load_model_fn():
    """Import Keras load_model lazily so startup succeeds even before TF loads."""
    try:
        import tensorflow as tf

        return tf.keras.models.load_model, tf.keras.backend.clear_session
    except ImportError:
        import keras  # type: ignore[import-not-found]

        return keras.models.load_model, keras.backend.clear_session


def load_keras_model() -> Tuple[bool, str]:
    """
    Attempt to load model/mnist_model.keras into the global `model` variable.

    Returns:
      (is_loaded, status_message)
    """
    global model, model_status_message

    with _model_lock:
        if not MODEL_ABSOLUTE_PATH.is_file():
            model = None
            model_status_message = (
                "Waiting for mnist_model.keras. Place your pre-trained Keras model "
                f"at '{MODEL_RELATIVE_PATH}' and click Reload Model."
            )
            logger.warning(
                "Model file not found at '%s'. Running in standby mode (Waiting for mnist_model.keras).",
                MODEL_RELATIVE_PATH,
            )
            return False, model_status_message

        try:
            load_model_fn, clear_session_fn = _import_load_model_fn()
            clear_session_fn()
            loaded = load_model_fn(str(MODEL_ABSOLUTE_PATH), compile=False)
            model = loaded
            model_status_message = "Model loaded and ready for digit classification."
            logger.info("Successfully loaded Keras model from '%s'.", MODEL_RELATIVE_PATH)
            return True, model_status_message
        except ImportError as exc:
            model = None
            model_status_message = (
                "TensorFlow/Keras is not installed in the active Python environment. "
                "Run 'pip install -r requirements.txt' and reload."
            )
            logger.error("Failed to import TensorFlow/Keras: %s", exc)
            return False, model_status_message
        except Exception as exc:  # pragma: no cover - defensive runtime safeguard
            model = None
            model_status_message = f"Failed to load '{MODEL_RELATIVE_PATH}': {exc}"
            logger.exception("Error loading Keras model from '%s'", MODEL_RELATIVE_PATH)
            return False, model_status_message


def _is_allowed_filename(filename: str) -> Tuple[bool, str]:
    """Check whether filename has an allowed image extension and return safe name."""
    raw_name = Path(filename).name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, ""

    cleaned = secure_filename(raw_name)
    if not cleaned or Path(cleaned).suffix.lower() not in ALLOWED_EXTENSIONS:
        cleaned = f"uploaded_digit{ext}"
    return True, cleaned


def _normalize_probabilities(raw_output: Any) -> np.ndarray:
    """Validate (1, 10) model output and ensure a clean 10-class probability vector."""
    probs = np.asarray(raw_output, dtype=np.float64).reshape(-1)
    if probs.shape[0] != 10:
        raise ValueError(
            f"Unexpected model output shape {np.asarray(raw_output).shape}; expected 10 digit classes."
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model returned non-finite prediction values.")

    # Apply softmax defensively only if the model returned raw logits instead of probabilities
    total = float(np.sum(probs))
    if np.min(probs) < 0.0 or not (0.95 <= total <= 1.05):
        shifted = probs - np.max(probs)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals)

    return probs


def _build_status_payload() -> Dict[str, Any]:
    """Construct standard status JSON response."""
    with _model_lock:
        is_loaded = model is not None
        message = model_status_message
    return {
        "model_loaded": is_loaded,
        "model_path": MODEL_RELATIVE_PATH,
        "message": message,
    }


@app.get("/")
def index():
    """Render the OCR & Document Processing single-page dashboard."""
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    """Return current model readiness state."""
    return jsonify(_build_status_payload()), 200


@app.post("/api/reload-model")
def api_reload_model():
    """Attempt to reload model/mnist_model.keras without restarting Flask."""
    load_keras_model()
    return jsonify(_build_status_payload()), 200


@app.post("/api/predict")
def api_predict():
    """Preprocess an uploaded digit image and run MNIST classification."""
    if "file" not in request.files:
        return jsonify({"error": "No image file provided in request."}), 400

    uploaded_file = request.files["file"]
    if not uploaded_file or not uploaded_file.filename:
        return (
            jsonify({"error": "No file selected. Please upload a PNG or JPG image."}),
            400,
        )

    is_valid_ext, safe_filename = _is_allowed_filename(uploaded_file.filename)
    if not is_valid_ext:
        return (
            jsonify(
                {
                    "error": "Unsupported file format. Allowed formats are .png, .jpg, and .jpeg."
                }
            ),
            400,
        )

    with _model_lock:
        active_model = model

    if active_model is None:
        return (
            jsonify(
                {
                    "error": (
                        "Model is not loaded yet (Waiting for mnist_model.keras). "
                        "Place your pre-trained 'mnist_model.keras' file inside the 'model/' "
                        "directory and click 'Reload Model'."
                    )
                }
            ),
            503,
        )

    image_bytes = uploaded_file.read()
    if not image_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    start_time = time.perf_counter()

    try:
        model_input, processed_base64 = preprocess_image(image_bytes)
        raw_predictions = active_model.predict(model_input, verbose=0)
        probs = _normalize_probabilities(raw_predictions)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected error during digit classification.")
        return (
            jsonify(
                {
                    "error": "Classification failed due to an internal inference error. Check server logs."
                }
            ),
            500,
        )

    elapsed_ms = max(1, int(round((time.perf_counter() - start_time) * 1000)))
    predicted_digit = int(np.argmax(probs))
    probabilities_pct = [round(float(p) * 100.0, 2) for p in probs]
    confidence_pct = round(float(probs[predicted_digit]) * 100.0, 2)

    return (
        jsonify(
            {
                "predicted_digit": predicted_digit,
                "confidence": confidence_pct,
                "probabilities": probabilities_pct,
                "processed_image": processed_base64,
                "filename": safe_filename,
                "processing_time_ms": elapsed_ms,
            }
        ),
        200,
    )


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    """Return friendly JSON error when uploaded image exceeds MAX_UPLOAD_BYTES."""
    return (
        jsonify(
            {
                "error": "Uploaded image exceeds the 10 MB size limit. Please choose a smaller file."
            }
        ),
        413,
    )


# Attempt initial model load when the module is imported (supports WSGI and `python app.py`)
load_keras_model()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info("Starting OCR Digit Classification server at http://127.0.0.1:%d", port)
    app.run(host="127.0.0.1", port=port, debug=debug_mode, use_reloader=False)
