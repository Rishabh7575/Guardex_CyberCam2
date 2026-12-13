"""Image loading, preprocessing, annotation, and display helpers."""

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from config import DetectorConfig


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image in BGR format from disk."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode image file: {path}")
    return image


def resize_with_aspect_ratio(
    image: np.ndarray,
    max_width: int,
    max_height: int,
) -> np.ndarray:
    """Shrink an image to fit within max bounds while preserving aspect ratio."""
    height, width = image.shape[:2]
    if width <= max_width and height <= max_height:
        return image.copy()

    scale = min(max_width / width, max_height / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def preprocess_image(
    image: np.ndarray,
    blur_kernel_size: int = 5,
    blur_sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply light Gaussian blur and convert image to HSV colour space."""
    # Ensure odd kernel size >= 3 for OpenCV GaussianBlur.
    ksize = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1
    ksize = max(3, ksize)

    # Blur BGR before HSV conversion to reduce noise without wrapping Hue near 0/179.
    blurred_bgr = cv2.GaussianBlur(image, (ksize, ksize), blur_sigma)
    hsv = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2HSV)
    return blurred_bgr, hsv


def save_image(image: np.ndarray, output_path: str | Path) -> Path:
    """Save an annotated image, creating parent folders if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Failed to write output image: {path}")
    return path


def _draw_label_tag(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    min_top: int = 0,
) -> None:
    """Draw a filled label tag above (or inside) a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    pad_x = 5
    pad_y = 4
    top = y - text_h - baseline - 2 * pad_y
    if top < min_top:
        top = y
    bottom = top + text_h + baseline + 2 * pad_y
    right = min(canvas.shape[1] - 1, x + text_w + 2 * pad_x)

    cv2.rectangle(canvas, (x, top), (right, bottom), bg_color, -1)
    text_pos = (x + pad_x, bottom - baseline - pad_y)
    cv2.putText(canvas, text, text_pos, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detections(
    image: np.ndarray,
    detections: Iterable,
    counts: dict[str, int],
    config: DetectorConfig | None = None,
) -> np.ndarray:
    """Draw bounding boxes, instance labels, and total fruit counts on the image."""
    cfg = config or DetectorConfig()
    header_h = 42
    canvas = cv2.copyMakeBorder(image, header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))

    for det in detections:
        x, y, w, h = det.bbox
        y_shifted = y + header_h
        if det.label == "Apple":
            color = cfg.apple_box_color
        elif det.label == "Orange":
            color = cfg.orange_box_color
        else:
            color = cfg.uncertain_box_color
        cv2.rectangle(canvas, (x, y_shifted), (x + w, y_shifted + h), color, 2)
        _draw_label_tag(canvas, det.instance_name, x, y_shifted, color, min_top=header_h)

    # Top summary bar with total counts
    apples = counts.get("Apple", 0)
    oranges = counts.get("Orange", 0)
    uncertain = counts.get("Uncertain", 0)
    summary = f"Apples: {apples}   Oranges: {oranges}"
    if uncertain > 0:
        summary += f"   Uncertain: {uncertain}"
    summary += f"   Total: {apples + oranges + uncertain}"
    cv2.putText(
        canvas,
        summary,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def display_image(window_name: str, image: np.ndarray) -> None:
    """Show the annotated image until a key is pressed or the window is closed."""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, image)
    while True:
        key = cv2.waitKey(50)
        if key != -1:
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
