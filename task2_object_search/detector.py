"""Classical computer vision detector for apples and oranges (OpenCV + NumPy only)."""

from dataclasses import dataclass

import cv2
import numpy as np

from config import DetectorConfig
from image_utils import preprocess_image, resize_with_aspect_ratio


@dataclass
class Detection:
    """Single detected fruit instance."""

    label: str
    instance_name: str
    bbox: tuple[int, int, int, int]
    area: int
    confidence: float
    features: dict[str, float]


def create_color_masks(hsv: np.ndarray, config: DetectorConfig) -> dict[str, np.ndarray]:
    """Build HSV colour masks covering red, green, mixed-colour apples and oranges."""
    red_low = cv2.inRange(hsv, np.array(config.red_low_1), np.array(config.red_high_1))
    red_high = cv2.inRange(hsv, np.array(config.red_low_2), np.array(config.red_high_2))
    red_mask = cv2.bitwise_or(red_low, red_high)

    green_mask = cv2.inRange(hsv, np.array(config.green_low), np.array(config.green_high))
    yellow_mask = cv2.inRange(hsv, np.array(config.yellow_low), np.array(config.yellow_high))
    orange_mask = cv2.inRange(hsv, np.array(config.orange_low), np.array(config.orange_high))

    return {
        "red": red_mask,
        "green": green_mask,
        "yellow": yellow_mask,
        "orange": orange_mask,
    }


def fill_small_holes(mask: np.ndarray, max_hole_area: int) -> np.ndarray:
    """Fill small internal holes (e.g. glossy reflections) without filling gaps between fruits."""
    filled = mask.copy()
    contours, hierarchy = cv2.findContours(filled, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return filled

    for idx, contour in enumerate(contours):
        if hierarchy[0][idx][3] != -1 and cv2.contourArea(contour) <= max_hole_area:
            cv2.drawContours(filled, [contour], -1, 255, -1)
    return filled


def clean_fruit_mask(masks: dict[str, np.ndarray], config: DetectorConfig) -> np.ndarray:
    """Combine apple and orange masks and refine with opening, closing, and hole fill."""
    combined = masks["red"] | masks["green"] | masks["yellow"] | masks["orange"]

    open_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.open_kernel_size, config.open_kernel_size)
    )
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (config.close_kernel_size, config.close_kernel_size)
    )

    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, open_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
    return fill_small_holes(cleaned, config.max_hole_area)


def _contour_shape_metrics(contour: np.ndarray) -> dict[str, float]:
    """Compute area, bounding box, circularity, solidity, and aspect ratio."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))

    circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
    solidity = (area / hull_area) if hull_area > 0 else 0.0
    aspect_ratio = (max(w, h) / max(min(w, h), 1)) if w > 0 and h > 0 else 0.0

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "solidity": solidity,
        "aspect_ratio": aspect_ratio,
        "x": float(x),
        "y": float(y),
        "w": float(w),
        "h": float(h),
    }


def needs_watershed(
    metrics: dict[str, float],
    median_area: float,
    image_area: int,
    config: DetectorConfig,
) -> bool:
    """Return True only when a contour appears to contain multiple touching fruits."""
    if metrics["solidity"] < config.watershed_min_solidity:
        return True
    if metrics["aspect_ratio"] > config.watershed_max_aspect_ratio:
        return True
    if median_area > 0 and metrics["area"] > config.watershed_area_factor * median_area:
        return True
    if metrics["area"] > config.watershed_cluster_ratio * image_area:
        return True
    return False


def _has_saddle_between(
    dist_map: np.ndarray,
    p1: tuple[int, int, float],
    p2: tuple[int, int, float],
    saddle_ratio: float,
) -> bool:
    """Return True when the distance ridge dips significantly between two peaks."""
    x1, y1, r1 = p1
    x2, y2, r2 = p2
    h, w = dist_map.shape[:2]
    ts = np.linspace(0.0, 1.0, 25)
    xs = np.clip(np.round(x1 + ts * (x2 - x1)).astype(int), 0, w - 1)
    ys = np.clip(np.round(y1 + ts * (y2 - y1)).astype(int), 0, h - 1)
    saddle_min = float(np.min(dist_map[ys, xs]))
    return saddle_min < saddle_ratio * min(r1, r2)


def _find_distance_peaks(
    component_mask: np.ndarray,
    apple_mask: np.ndarray,
    orange_mask: np.ndarray,
    min_area: float,
    config: DetectorConfig,
) -> list[tuple[float, int, int]]:
    """Locate well-separated fruit centres inside a merged foreground component."""
    # Clean class cores so minor blush patches inside mixed-colour apples do not create fake seams
    apple_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    orange_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    apple_core = cv2.morphologyEx(apple_mask, cv2.MORPH_OPEN, apple_k)
    orange_only = cv2.bitwise_and(orange_mask, cv2.bitwise_not(apple_core))
    orange_core = cv2.morphologyEx(orange_only, cv2.MORPH_OPEN, orange_k)

    # Discard tiny orange-blush fragments before drawing the apple-vs-orange seam
    orange_cnts, _ = cv2.findContours(orange_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered_orange = np.zeros_like(orange_core)
    for cnt in orange_cnts:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filtered_orange, [cnt], -1, 255, -1)

    seam_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    class_seam = cv2.dilate(apple_core, seam_k) & cv2.dilate(filtered_orange, seam_k)
    interior = cv2.bitwise_and(component_mask, cv2.bitwise_not(class_seam))

    # Pad with a 1-px zero border so fruits touching the image edge still get true radial distance
    padded = cv2.copyMakeBorder(interior, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    dist_smooth = cv2.GaussianBlur(dist, (11, 11), 0)

    win = config.watershed_peak_window
    local_max = (
        dist_smooth == cv2.dilate(dist_smooth, np.ones((win, win), np.uint8))
    ) & (dist_smooth >= config.watershed_min_peak_dist)

    ys, xs = np.where(local_max)
    candidates = sorted(
        [(float(dist_smooth[y, x]), int(x), int(y)) for y, x in zip(ys, xs)],
        reverse=True,
    )

    # Saddle-checked non-maximum suppression: keep peaks separated by a genuine waist/seam
    kept: list[tuple[float, int, int]] = []
    for radius, px, py in candidates:
        suppress = False
        for kd, kx, ky in kept:
            center_dist = np.hypot(px - kx, py - ky)
            if center_dist < config.watershed_min_center_ratio * (radius + kd):
                suppress = True
                break
            has_saddle = _has_saddle_between(
                dist_smooth, (px, py, radius), (kx, ky, kd), config.watershed_saddle_ratio
            )
            if not has_saddle and center_dist < config.watershed_nms_ratio * (radius + kd):
                suppress = True
                break
        if not suppress:
            kept.append((radius, px, py))
    return kept


def separate_touching_fruits(
    contour: np.ndarray,
    blurred_bgr: np.ndarray,
    apple_mask: np.ndarray,
    orange_mask: np.ndarray,
    min_area: float,
    config: DetectorConfig,
) -> list[tuple[np.ndarray, bool]]:
    """Split a merged contour into individual masks using distance transform and watershed."""
    h, w = blurred_bgr.shape[:2]
    comp_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(comp_mask, [contour], -1, 255, -1)

    peaks = _find_distance_peaks(comp_mask, apple_mask, orange_mask, min_area, config)
    if len(peaks) <= 1:
        return [(comp_mask, False)]

    # Label 1 = definite background; labels 2..N+1 = fruit seeds; 0 = unknown zone
    markers = np.zeros((h, w), dtype=np.int32)
    markers[comp_mask == 0] = 1
    for label_id, (radius, px, py) in enumerate(peaks, start=2):
        seed_radius = max(3, int(radius * config.watershed_seed_ratio))
        cv2.circle(markers, (px, py), seed_radius, label_id, -1)

    # Extra smoothing prevents internal apple stripes/peel pores from blocking watershed dams
    ws_surface = cv2.GaussianBlur(blurred_bgr, (15, 15), 0)
    ws_labels = cv2.watershed(ws_surface, markers)

    parts: list[tuple[np.ndarray, bool]] = []
    for label_id in range(2, len(peaks) + 2):
        part_mask = np.where((ws_labels == label_id) & (comp_mask > 0), 255, 0).astype(np.uint8)
        if np.count_nonzero(part_mask) > 0:
            parts.append((part_mask, True))
    return parts if parts else [(comp_mask, False)]


def extract_fruit_features(
    instance_mask: np.ndarray,
    contour: np.ndarray,
    hsv: np.ndarray,
    config: DetectorConfig,
) -> dict[str, float]:
    """Compute colour distribution and contour shape features for one candidate fruit."""
    shape = _contour_shape_metrics(contour)
    pixels = hsv[instance_mask > 0]

    # Ignore desaturated glare and deep shadows when measuring skin colour
    valid_idx = (pixels[:, 1] >= config.min_valid_sat) & (pixels[:, 2] >= config.min_valid_val)
    valid_pixels = pixels[valid_idx] if np.any(valid_idx) else pixels

    h_vals = valid_pixels[:, 0]
    s_vals = valid_pixels[:, 1]
    n_total = max(len(valid_pixels), 1)

    is_red = ((h_vals <= config.red_high_1[0]) | (h_vals >= config.red_low_2[0])) & (
        s_vals >= config.red_low_2[1]
    )
    is_green = (h_vals >= config.green_low[0]) & (h_vals <= config.green_high[0]) & (
        s_vals >= config.green_low[1]
    )
    is_yellow = (h_vals >= config.yellow_low[0]) & (h_vals < config.green_low[0]) & (
        s_vals >= config.yellow_low[1]
    )
    is_orange = (h_vals >= config.orange_low[0]) & (h_vals <= config.orange_high[0]) & (
        s_vals >= config.orange_classify_min_sat
    )

    # Circular standard deviation of Hue in OpenCV units (handles wrap-around at 0/180)
    angles = h_vals.astype(np.float32) * (2.0 * np.pi / 180.0)
    mean_cos = float(np.mean(np.cos(angles)))
    mean_sin = float(np.mean(np.sin(angles)))
    r_len = min(max(np.hypot(mean_cos, mean_sin), 1e-6), 1.0)
    hue_std = float(np.sqrt(-2.0 * np.log(r_len)) * (180.0 / (2.0 * np.pi)))

    return {
        "red_ratio": float(np.sum(is_red)) / n_total,
        "green_ratio": float(np.sum(is_green)) / n_total,
        "yellow_ratio": float(np.sum(is_yellow)) / n_total,
        "orange_ratio": float(np.sum(is_orange)) / n_total,
        "mean_sat": float(np.mean(s_vals)),
        "hue_std": hue_std,
        **shape,
    }


def classify_fruit(features: dict[str, float], config: DetectorConfig) -> tuple[str, float]:
    """Classify a candidate as Apple, Orange, or Uncertain using colour and shape cues."""
    red = features["red_ratio"]
    green = features["green_ratio"]
    yellow = features["yellow_ratio"]
    orange = features["orange_ratio"]
    hue_std = features["hue_std"]
    mean_sat = features["mean_sat"]
    circularity = features["circularity"]
    solidity = features["solidity"]

    mixed_apple_signal = red + green + 0.5 * yellow

    # Clear red, green, or mixed-colour apple signals
    if green >= config.apple_min_green_ratio and green > orange and red < 0.25:
        conf = round(min(1.0, 0.60 + green * 0.40), 3)
        return "Apple", conf

    if red >= config.apple_min_red_ratio and red >= 0.45 * orange:
        conf = round(min(1.0, 0.60 + red * 0.40), 3)
        return "Apple", conf

    if (
        (red + green) >= config.apple_min_rg_for_mixed
        and mixed_apple_signal >= config.apple_min_mixed_ratio
        and orange < config.orange_min_ratio
    ):
        conf = round(min(1.0, 0.55 + mixed_apple_signal * 0.40), 3)
        if conf >= config.min_classification_confidence:
            return "Apple", conf

    # Combined colour + contour scoring for orange vs apple vs uncertain
    apple_score = (
        1.6 * red
        + 1.6 * green
        + 0.8 * yellow
        + 0.15 * min(hue_std / 25.0, 1.0)
        + 0.10 * max(0.0, 0.94 - solidity)
    )
    orange_score = (
        1.25 * orange
        + 0.20 * min(mean_sat / 220.0, 1.0)
        + 0.15 * max(0.0, 1.0 - hue_std / 12.0)
        + 0.10 * min(circularity / 0.90, 1.0)
    )

    score_diff = abs(apple_score - orange_score)
    if score_diff < config.min_score_margin:
        return "Uncertain", round(0.5 + score_diff * 0.5, 3)

    if orange_score > apple_score:
        if orange < config.orange_min_ratio:
            return "Uncertain", round(0.5 + score_diff * 0.4, 3)
        conf = round(min(1.0, 0.55 + score_diff * 0.45), 3)
        if conf < config.min_classification_confidence:
            return "Uncertain", conf
        return "Orange", conf

    conf = round(min(1.0, 0.55 + score_diff * 0.45), 3)
    if conf < config.min_classification_confidence:
        return "Uncertain", conf
    return "Apple", conf


def _is_valid_fruit_candidate(
    features: dict[str, float],
    min_area: float,
    max_area: float,
    was_split: bool,
    config: DetectorConfig,
) -> bool:
    """Filter out noise, stems, and non-fruit background blobs using area and shape."""
    area = features["area"]
    if area < min_area or area > max_area:
        return False

    min_sol = config.split_min_solidity if was_split else config.min_solidity
    min_circ = config.split_min_circularity if was_split else config.min_circularity

    if features["solidity"] < min_sol:
        return False
    if features["circularity"] < min_circ:
        return False
    if features["aspect_ratio"] > config.max_aspect_ratio:
        return False

    fruit_color_coverage = (
        features["red_ratio"]
        + features["green_ratio"]
        + features["yellow_ratio"]
        + features["orange_ratio"]
    )
    return fruit_color_coverage >= 0.25


def _bbox_overlap_metrics(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Return (IoU, intersection / min_box_area) for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0, 0.0

    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    containment = inter / min(area_a, area_b) if min(area_a, area_b) > 0 else 0.0
    return iou, containment


def _suppress_duplicate_boxes(
    detections: list[Detection], config: DetectorConfig
) -> list[Detection]:
    """Remove duplicate or nested detections covering the same fruit."""
    ordered = sorted(detections, key=lambda d: (d.area, d.confidence), reverse=True)
    kept: list[Detection] = []

    for det in ordered:
        is_duplicate = False
        for existing in kept:
            iou, contain = _bbox_overlap_metrics(det.bbox, existing.bbox)
            if det.label == existing.label:
                if iou > config.dedup_same_class_iou or contain > config.dedup_same_class_contain:
                    is_duplicate = True
                    break
            elif iou > config.dedup_any_class_iou:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(det)
    return kept


def detect_fruits(
    image: np.ndarray,
    config: DetectorConfig | None = None,
) -> tuple[np.ndarray, list[Detection], dict[str, int], dict[str, np.ndarray]]:
    """Run the full classical CV pipeline and return resized image, detections, counts, and masks."""
    cfg = config or DetectorConfig()
    resized = resize_with_aspect_ratio(image, cfg.max_width, cfg.max_height)
    blurred_bgr, hsv = preprocess_image(resized, cfg.blur_kernel_size, cfg.blur_sigma)

    color_masks = create_color_masks(hsv, cfg)
    fruit_mask = clean_fruit_mask(color_masks, cfg)

    apple_mask = color_masks["red"] | color_masks["green"] | color_masks["yellow"]
    orange_mask = color_masks["orange"]

    img_h, img_w = resized.shape[:2]
    image_area = img_h * img_w
    min_area = max(float(cfg.min_area_px), cfg.min_area_ratio * image_area)
    max_area = cfg.max_area_ratio * image_area

    contours, _ = cv2.findContours(fruit_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_initial = [c for c in contours if cv2.contourArea(c) >= min_area]
    areas = [float(cv2.contourArea(c)) for c in valid_initial]
    median_area = float(np.median(areas)) if len(areas) >= 3 else 0.0

    candidate_masks: list[tuple[np.ndarray, bool]] = []
    for contour in valid_initial:
        metrics = _contour_shape_metrics(contour)
        if needs_watershed(metrics, median_area, image_area, cfg):
            parts = separate_touching_fruits(
                contour, blurred_bgr, apple_mask, orange_mask, min_area, cfg
            )
            candidate_masks.extend(parts)
        else:
            single_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.drawContours(single_mask, [contour], -1, 255, -1)
            candidate_masks.append((single_mask, False))

    raw_detections: list[Detection] = []
    for inst_mask, was_split in candidate_masks:
        inst_contours, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not inst_contours:
            continue
        main_contour = max(inst_contours, key=cv2.contourArea)
        features = extract_fruit_features(inst_mask, main_contour, hsv, cfg)

        if not _is_valid_fruit_candidate(features, min_area, max_area, was_split, cfg):
            continue

        label, confidence = classify_fruit(features, cfg)
        bbox = (
            int(features["x"]),
            int(features["y"]),
            int(features["w"]),
            int(features["h"]),
        )
        raw_detections.append(
            Detection(
                label=label,
                instance_name="",
                bbox=bbox,
                area=int(features["area"]),
                confidence=confidence,
                features=features,
            )
        )

    deduped = _suppress_duplicate_boxes(raw_detections, cfg)
    deduped.sort(key=lambda d: (d.bbox[1] // 40, d.bbox[0], d.bbox[1]))

    counts = {"Apple": 0, "Orange": 0, "Uncertain": 0}
    for det in deduped:
        counts[det.label] += 1
        det.instance_name = f"{det.label} {counts[det.label]}"

    debug_masks = {
        "fruit_mask": fruit_mask,
        "apple_mask": apple_mask,
        "orange_mask": orange_mask,
    }
    return resized, deduped, counts, debug_masks
