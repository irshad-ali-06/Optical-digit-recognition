# Visual Intelligence-Based Handwritten Character Classification System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-CNN-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![TailwindCSS](https://img.shields.io/badge/Tailwind%20CSS-UI-06B6D4?logo=tailwindcss&logoColor=white)
![Vercel](https://img.shields.io/badge/Deploy-Vercel-000000?logo=vercel&logoColor=white)

An end-to-end **Optical Character Recognition (OCR)** and **Document Processing** web application that classifies uploaded images of handwritten digits (`0–9`) using a Convolutional Neural Network (CNN) trained on the MNIST dataset.

---

## Table of Contents
1. [Problem Statement & Objectives](#1-problem-statement--objectives)
2. [Key Features](#2-key-features)
3. [System Architecture & OCR Pipeline](#3-system-architecture--ocr-pipeline)
4. [Dataset Specification (MNIST)](#4-dataset-specification-mnist)
5. [Deep Learning Model Architecture](#5-deep-learning-model-architecture)
6. [Model Training & Evaluation Metrics](#6-model-training--evaluation-metrics)
7. [Smart Image Preprocessing Pipeline](#7-smart-image-preprocessing-pipeline)
8. [Project Directory Structure](#8-project-directory-structure)
9. [REST API Reference](#9-rest-api-reference)
10. [Local Setup & Installation (macOS / Apple Silicon)](#10-local-setup--installation-macos--apple-silicon)
11. [Deployment Guide (Vercel)](#11-deployment-guide-vercel)
12. [Limitations & Future Scope](#12-limitations--future-scope)

---

## 1. Problem Statement & Objectives

Manual digitization of handwritten numerical entries—such as bank cheque amounts, postal PIN codes, exam roll numbers, and paper form fields—is slow and error-prone.

* **Project Title:** Visual Intelligence-Based Handwritten Character Classification System
* **Real-World Applications:**
  1. **Optical Character Recognition (OCR):** Converting pixel-based handwritten digits into structured digital integers.
  2. **Document Processing:** Logging recognized digits with timestamps and confidence scores, and exporting structured CSV reports.
* **Target Classes:** 10 handwritten digit classes (`0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`).
* **Interaction Mode:** Upload-only file workflow (`.png`, `.jpg`, `.jpeg`) designed for scanned or photographed documents—no camera permissions or drawing canvas required.

---

## 2. Key Features

* **Upload-Only Document Interface:** Drag-and-drop or file-browser upload with instant image preview and file metadata.
* **Shadow-Resistant Preprocessing:** Automatically distinguishes light-paper photographs from dark-background MNIST samples, removes uneven lighting shadows via adaptive thresholding, and normalizes the digit into a centered `28×28` tensor.
* **Visual Preprocessing Inspector:** Displays the **Original Uploaded Image** side-by-side with the **28×28 MNIST Processed Image** so users can verify exactly what the neural network sees.
* **Full Probability Distribution:** Displays the top predicted digit, confidence percentage, inference latency (ms), and animated probability bars across all 10 classes.
* **Document Processing Log & CSV Export:** Maintains a session table of all classified uploads with one-click export to `ocr_digit_results.csv`.
* **Graceful Model Lifecycle:** Includes live model health status (`/api/status`) and hot-reloading (`/api/reload-model`) without restarting the Flask server.

---

## 3. System Architecture & OCR Pipeline

```text
┌────────────────────┐      ┌──────────────────────────────┐      ┌──────────────────────────────┐
│  Frontend (UI)     │      │  Flask Backend (app.py)      │      │  Preprocessing (OpenCV/PIL)  │
│  HTML + Tailwind   │─────▶│  POST /api/predict           │─────▶│  1. Grayscale Conversion     │
│  + Vanilla JS      │      │  Validates file & model      │      │  2. Auto-Invert Detection    │
└─────────▲──────────┘      └──────────────┬───────────────┘      │  3. Adaptive Thresholding    │
          │                                │                      │  4. Contour Crop & 28×28 Pad │
          │ JSON Response                  │                      └──────────────┬───────────────┘
          │ (digit, confidence,            │                                     │
          │  10 probabilities,             │                                     │ Tensor: (1, 28, 28, 1)
          │  28×28 base64 preview)         │                                     ▼
          │                                │                      ┌──────────────────────────────┐
          └────────────────────────────────┴──────────────────────│  Keras CNN Inference Engine  │
                                                                  │  model/mnist_model.keras     │
                                                                  │  Output: (1, 10) Softmax     │
                                                                  └──────────────────────────────┘
```

---

## 4. Dataset Specification (MNIST)

The model is trained on the **MNIST (Modified National Institute of Standards and Technology)** handwritten digit database—the standard benchmark dataset for optical digit recognition (referenced via Kaggle and loaded natively via `keras.datasets.mnist` during Google Colab training).

| Property | Specification |
| :--- | :--- |
| **Total Samples** | 70,000 grayscale images |
| **Training Set** | 54,000 images (90% of the 60,000 official train split) |
| **Validation Set** | 6,000 images (10% validation split during training) |
| **Test Set** | 10,000 unseen images (official held-out evaluation split) |
| **Image Resolution** | `28 × 28` pixels, 1 channel (grayscale) |
| **Pixel Intensity Range** | Raw `0–255` (`uint8`) → Normalized to `0.0–1.0` (`float32`) |
| **Color Convention** | Black background (`0.0`), white handwritten foreground (`1.0`) |
| **Classes** | 10 balanced classes (`0` through `9`) |

---

## 5. Deep Learning Model Architecture

The classifier is a lightweight **Convolutional Neural Network (CNN)** built with TensorFlow/Keras and saved in the native Keras v3 format (`model/mnist_model.keras`, ~1–3 MB). A CNN is used instead of a flat Multi-Layer Perceptron (MLP) because convolutional filters preserve 2D spatial hierarchies—detecting strokes, corners, curves, and closed loops regardless of small positional shifts.

### Layer-by-Layer Breakdown

| # | Layer Type | Configuration | Output Shape | Trainable Params | Role in OCR |
| :-: | :--- | :--- | :--- | --: | :--- |
| 1 | `Input` | `shape=(28, 28, 1)` | `(None, 28, 28, 1)` | `0` | Accepts normalized `28×28` grayscale tensor |
| 2 | `Conv2D` | 32 filters, `3×3` kernel, ReLU | `(None, 26, 26, 32)` | `320` | Extracts low-level edges and pen strokes |
| 3 | `MaxPooling2D` | `2×2` pool size | `(None, 13, 13, 32)` | `0` | Downsamples feature maps & adds translation invariance |
| 4 | `Conv2D` | 64 filters, `3×3` kernel, ReLU | `(None, 11, 11, 64)` | `18,496` | Captures higher-level shapes (loops, arcs, intersections) |
| 5 | `MaxPooling2D` | `2×2` pool size | `(None, 5, 5, 64)` | `0` | Compresses spatial dimensions to `5×5` |
| 6 | `Flatten` | — | `(None, 1600)` | `0` | Converts 2D feature maps into a 1D feature vector |
| 7 | `Dropout` | `rate=0.3` (30%) | `(None, 1600)` | `0` | Regularization to prevent overfitting |
| 8 | `Dense` | 128 units, ReLU | `(None, 128)` | `204,928` | Learns non-linear combinations of digit features |
| 9 | `Dense` | 10 units, Softmax | `(None, 10)` | `1,290` | Outputs probability distribution across digits `0–9` |
| | **Total** | | | **`225,034`** | Compact footprint (~225K parameters) for fast CPU inference |

### Model Input / Output Contract
* **Input Tensor:** `float32` NumPy array of shape `(1, 28, 28, 1)` with values scaled to `[0.0, 1.0]`.
* **Output Tensor:** `float32` probability vector of shape `(1, 10)` summing to `1.0`, where index `i` represents the confidence for digit `i`.

---

## 6. Model Training & Evaluation Metrics

The model was trained in **Google Colab (T4 GPU)** using the following configuration:

| Hyperparameter / Metric | Value |
| :--- | :--- |
| **Optimizer** | Adam (default learning rate `0.001`) |
| **Loss Function** | Sparse Categorical Crossentropy |
| **Batch Size** | `128` |
| **Epochs** | `6` |
| **Training Time (Colab T4 GPU)** | ~20–40 seconds |
| **Test Set Accuracy (10,000 images)** | Typically **98.5% – 99.2%** *(update with your exact Colab output)* |
| **Test Loss** | Typically **0.03 – 0.05** |
| **Single-Image CPU Inference Latency** | Typically **~40 – 120 ms** |

> **Why 6 Epochs?** With `Dropout(0.3)` and Adam optimization on MNIST, validation accuracy typically plateaus around epochs 5–6, balancing high generalization accuracy with minimal overfitting.

---

## 7. Smart Image Preprocessing Pipeline

Raw smartphone photos or scanned documents rarely match MNIST formatting directly (they are usually dark ink on bright paper, high-resolution, and affected by uneven shadows). `utils/preprocess.py` bridges this gap in 6 automated steps:

1. **Grayscale Decoding:** Loads uploaded bytes via Pillow and converts to single-channel grayscale (`L`).
2. **Background Polarity Detection:** Samples border pixels to detect whether the image is dark-on-light (paper photo) or light-on-dark (pre-formatted MNIST sample).
3. **Adaptive Thresholding (Shadow Removal):** For bright-paper photos, resizes large images to a consistent scale (`max_dim=500`), applies Gaussian blur (`5×5`), and uses `cv2.adaptiveThreshold` (`ADAPTIVE_THRESH_GAUSSIAN_C`, `THRESH_BINARY_INV`) so room shadows and paper creases are ignored instead of turning into solid white blocks.
4. **Morphological Cleanup:** Uses morphological opening (`2×2`) to remove stray paper speckles and dilation (`3×3`) to keep thin pen strokes visible after downscaling.
5. **Contour Extraction & Aspect-Preserving Padding:** Extracts the primary digit contour, crops tightly around it, and pads it into a square canvas so tall digits like `1` are not distorted.
6. **MNIST Centering (`20×20` inside `28×28`):** Resizes the square crop to `20×20` and centers it inside a `28×28` black canvas (4-pixel margin on each side), matching the exact spatial distribution of MNIST training data.

---

## 8. Project Directory Structure

```text
digit-ocr-system/
├── model/
│   └── mnist_model.keras       # Pre-trained Keras CNN model (~225K params)
├── static/
│   ├── css/
│   │   └── style.css           # Custom transitions, pixelated canvas & layout polish
│   └── js/
│       └── app.js              # Drag-and-drop upload, Fetch API, probability bars & CSV export
├── templates/
│   └── index.html              # Single-page OCR & Document Processing dashboard
├── utils/
│   ├── __init__.py
│   └── preprocess.py           # Adaptive thresholding, contour cropping & 28×28 normalization
├── app.py                      # Flask server, model loader & REST API endpoints
├── requirements.txt            # Python runtime dependencies
├── vercel.json                 # Vercel serverless deployment configuration
├── .gitignore                  # Excludes venv, caches & raw datasets (tracks model file)
└── README.md                   # Project documentation
```

---

## 9. REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the OCR & Document Processing web dashboard |
| `GET` | `/api/status` | Returns JSON indicating whether `mnist_model.keras` is loaded |
| `POST` | `/api/reload-model` | Reloads `model/mnist_model.keras` from disk without restarting Flask |
| `POST` | `/api/predict` | Accepts `multipart/form-data` (`file`) and returns classification JSON |

### Sample `/api/predict` Response (`200 OK`)

```json
{
  "predicted_digit": 7,
  "confidence": 99.42,
  "probabilities": [0.01, 0.02, 0.14, 0.08, 0.03, 0.01, 0.02, 99.42, 0.05, 0.22],
  "processed_image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAc...",
  "filename": "handwritten_7.png",
  "processing_time_ms": 68
}
```

---

## 10. Local Setup & Installation (macOS / Apple Silicon)

1. **Clone the repository**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate a Python virtual environment (`zsh`)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify the trained model file**
   Ensure your Colab-trained model exists at:
   ```text
   model/mnist_model.keras
   ```

5. **Start the Flask application**
   ```bash
   python3 app.py
   ```
   Open the local server address displayed in your terminal (e.g., `http://127.0.0.1:5000` or `http://127.0.0.1:5001`).

---

## 11. Deployment Guide (Vercel)

### Pre-Deployment Checks
1. **Use cloud-friendly dependencies in `requirements.txt`:**
   * Use `opencv-python-headless` instead of `opencv-python` to avoid missing Linux GUI library (`libGL.so.1`) errors.
   * Use `tensorflow-cpu` to reduce serverless bundle size.
2. **Include `vercel.json` in the project root:**
   ```json
   {
     "version": 2,
     "builds": [
       {
         "src": "app.py",
         "use": "@vercel/python"
       }
     ],
     "routes": [
       {
         "src": "/(.*)",
         "dest": "app.py"
       }
     ]
   }
   ```
3. **Commit `model/mnist_model.keras`:** Make sure the `.keras` file is tracked by Git so Vercel bundles it during deployment.

### Deploy Steps
1. Push your repository to **GitHub**.
2. Open [vercel.com](https://vercel.com) → **Add New → Project** → import your repository.
3. Keep the default Python configuration and click **Deploy**.
4. Open your live `.vercel.app` URL and confirm the top-right badge displays **Model Loaded**.

> **Note:** Keep uploaded test images under Vercel's 4.5 MB request body limit. If `tensorflow-cpu` exceeds the serverless bundle size on a standard Hobby plan, the exact same repository can be deployed on **Render.com** as a Python Web Service using `gunicorn app:app`.

---

## 12. Limitations & Future Scope

* **Single-Digit Scope:** Because MNIST consists of isolated digits, the current pipeline classifies **one handwritten digit (`0–9`) per uploaded image**. For best results with phone photos, write a single dark digit on plain white paper and crop close to the digit.
* **Future Enhancements:**
  * **Multi-Digit OCR:** Add left-to-right OpenCV contour segmentation to read multi-digit numbers (e.g., postal codes, invoice totals).
  * **Alphanumeric Expansion:** Retrain on **EMNIST** (`A–Z`, `a–z`, `0–9`) for full handwritten character recognition.
  * **Batch Document Upload:** Allow multi-file uploads and PDF page extraction for automated form digitization.