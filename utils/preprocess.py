"""
Image preprocessing pipeline for converting uploaded handwritten digit images
into the standard MNIST tensor format: (1, 28, 28, 1), float32 in [0.0, 1.0],
with black background (0.0) and white digit ink (1.0).
"""

from __future__ import annotations

import base64
import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Maximum dimension before thresholding to normalize Gaussian blur scale and latency
_MAX_WORKING_DIMENSION = 512
_MNIST_INNER_SIZE = 20
_MNIST_CANVAS_SIZE = 28


def _decode_to_grayscale(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into a normalized uint8 grayscale NumPy array."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            # Correct camera/scanner orientation tags before extracting pixels
            img = ImageOps.exif_transpose(img)

            # Composite transparent PNGs onto a contrasting background so dark ink
            # on transparency does not collapse to black-on-black after grayscale conversion.
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                alpha = np.array(rgba.getchannel("A"))
                rgb = np.array(rgba.convert("RGB"))
                opaque_mask = alpha > 128

                bg_color = (255, 255, 255)
                if np.any(opaque_mask):
                    mean_ink_luminance = float(np.mean(rgb[opaque_mask]))
                    if mean_ink_luminance > 180.0:
                        bg_color = (0, 0, 0)

                canvas = Image.new("RGBA", rgba.size, (*bg_color, 255))
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                gray_img = canvas.convert("L")
            else:
                gray_img = img.convert("L")

            gray = np.asarray(gray_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Unable to decode image file. Please upload a valid PNG or JPG image."
        ) from exc

    if gray.ndim != 2 or gray.shape[0] < 2 or gray.shape[1] < 2:
        raise ValueError("Image dimensions are too small to process.")

    return gray


def _resize_for_processing(gray: np.ndarray) -> np.ndarray:
    """Downscale oversized images proportionally so blur kernels behave consistently."""
    height, width = gray.shape
    max_dim = max(height, width)
    if max_dim <= _MAX_WORKING_DIMENSION:
        return gray

    scale = _MAX_WORKING_DIMENSION / float(max_dim)
    new_width = max(2, int(round(width * scale)))
    new_height = max(2, int(round(height * scale)))
    return cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _auto_invert(gray: np.ndarray) -> np.ndarray:
    """
    Invert bright-background images (e.g., dark ink on white paper) so the digit
    is bright foreground on a dark background, matching MNIST convention.
    """
    height, width = gray.shape
    border_pixels = np.concatenate(
        [
            gray[0, :],
            gray[height - 1, :],
            gray[:, 0],
            gray[:, width - 1],
        ]
    )
    border_intensity = float(np.median(border_pixels))
    overall_intensity = float(np.mean(gray))

    # Prefer border median because thick cropped digits can skew the global mean;
    # fall back to overall mean if border is ambiguous.
    if border_intensity > 127.0 or (
        abs(border_intensity - 127.0) <= 5.0 and overall_intensity > 127.0
    ):
        return cv2.bitwise_not(gray)
    return gray


def _center_by_mass(canvas: np.ndarray) -> np.ndarray:
    """
    Shift the 20x20 digit inside the 28x28 canvas so its center of mass aligns
    with the canvas center, while preventing pixels from clipping at the borders.
    """
    total_mass = float(np.sum(canvas))
    if total_mass <= 0.0:
        return canvas

    y_indices, x_indices = np.indices(canvas.shape, dtype=np.float64)
    center_y = float(np.sum(y_indices * canvas) / total_mass)
    center_x = float(np.sum(x_indices * canvas) / total_mass)

    target_center = (_MNIST_CANVAS_SIZE - 1) / 2.0  # 13.5 for 0..27 grid
    shift_x = int(round(target_center - center_x))
    shift_y = int(round(target_center - center_y))

    # Clamp translation so foreground pixels keep at least a 1px safety border
    non_zero_y, non_zero_x = np.nonzero(canvas)
    min_x, max_x = int(non_zero_x.min()), int(non_zero_x.max())
    min_y, max_y = int(non_zero_y.min()), int(non_zero_y.max())

    shift_x = max(1 - min_x, min(_MNIST_CANVAS_SIZE - 2 - max_x, shift_x))
    shift_y = max(1 - min_y, min(_MNIST_CANVAS_SIZE - 2 - max_y, shift_y))

    if shift_x == 0 and shift_y == 0:
        return canvas

    translation = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    return cv2.warpAffine(
        canvas,
        translation,
        (_MNIST_CANVAS_SIZE, _MNIST_CANVAS_SIZE),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )


def _encode_png_base64(gray_28x28: np.ndarray) -> str:
    """Encode a 28x28 uint8 grayscale array as a Base64 PNG data URL."""
    pil_image = Image.fromarray(gray_28x28, mode="L")
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def preprocess_image(image_bytes: bytes) -> Tuple[np.ndarray, str]:
    """
    Preprocess an uploaded handwritten digit image into MNIST format.

    Pipeline:
      1. Decode bytes into grayscale (handling EXIF rotation and PNG alpha).
      2. Auto-invert bright backgrounds so ink is white on a black canvas.
      3. Apply Gaussian blur and Otsu thresholding to suppress paper noise/shadows.
      4. Crop tightly around non-zero digit pixels and pad to a square.
      5. Resize digit to 20x20 preserving aspect ratio and normalize intensity.
      6. Center inside a 28x28 black canvas using center-of-mass alignment.

    Returns:
      Tuple of:
        - model_input: float32 NumPy array of shape (1, 28, 28, 1) in [0.0, 1.0].
        - processed_base64: Base64 PNG data URL of the final 28x28 processed image.
    """
    gray = _decode_to_grayscale(image_bytes)
    gray = _resize_for_processing(gray)

    if int(np.ptp(gray)) < 8:
        raise ValueError(
            "No digit detected: the uploaded image appears uniform or lacks contrast."
        )

    inverted = _auto_invert(gray)

    # Use a 3x3 blur on small inputs to avoid erasing thin strokes, 5x5 on larger photos
    kernel_size = 3 if min(inverted.shape) < 100 else 5
    blurred = cv2.GaussianBlur(inverted, (kernel_size, kernel_size), 0)

    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(thresh)
    if coords is None:
        raise ValueError(
            "No handwritten digit detected. Ensure the digit is clearly visible against its background."
        )

    x, y, w, h = cv2.boundingRect(coords)
    if w <= 0 or h <= 0:
        raise ValueError("Unable to extract digit bounding box from image.")

    # Reject completely solid frames where Otsu matched almost the entire image
    foreground_ratio = float(cv2.countNonZero(thresh)) / float(thresh.size)
    if foreground_ratio > 0.95:
        raise ValueError(
            "Could not separate the digit from the background. Try a clearer image with margins."
        )

    cropped = thresh[y : y + h, x : x + w]

    # Pad tightly cropped digit into a square canvas to preserve original aspect ratio
    square_side = max(w, h)
    square_canvas = np.zeros((square_side, square_side), dtype=np.uint8)
    offset_x = (square_side - w) // 2
    offset_y = (square_side - h) // 2
    square_canvas[offset_y : offset_y + h, offset_x : offset_x + w] = cropped

    # Downscale with INTER_AREA (anti-aliased, matching MNIST), upscale with INTER_CUBIC
    interp = cv2.INTER_AREA if square_side > _MNIST_INNER_SIZE else cv2.INTER_CUBIC
    digit_20x20 = cv2.resize(
        square_canvas, (_MNIST_INNER_SIZE, _MNIST_INNER_SIZE), interpolation=interp
    )

    # Boost peak ink intensity back to 255 so thin pen strokes remain sharp after downscaling
    max_pixel = int(digit_20x20.max())
    if 0 < max_pixel < 255:
        digit_20x20 = np.clip(
            np.round(digit_20x20.astype(np.float32) * (255.0 / max_pixel)), 0, 255
        ).astype(np.uint8)

    # Place 20x20 digit into the center of a 28x28 black canvas, then fine-tune by center of mass
    canvas_28x28 = np.zeros((_MNIST_CANVAS_SIZE, _MNIST_CANVAS_SIZE), dtype=np.uint8)
    margin = (_MNIST_CANVAS_SIZE - _MNIST_INNER_SIZE) // 2  # 4 px on each side
    canvas_28x28[
        margin : margin + _MNIST_INNER_SIZE, margin : margin + _MNIST_INNER_SIZE
    ] = digit_20x20
    canvas_28x28 = _center_by_mass(canvas_28x28)

    model_input = (canvas_28x28.astype(np.float32) / 255.0).reshape(
        1, _MNIST_CANVAS_SIZE, _MNIST_CANVAS_SIZE, 1
    )
    processed_base64 = _encode_png_base64(canvas_28x28)

    return model_input, processed_base64
