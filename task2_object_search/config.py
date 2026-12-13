"""Configurable thresholds and settings for classical fruit detection."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLES_DIR = BASE_DIR / "samples"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class DetectorConfig:
    """All tunable parameters for preprocessing, segmentation, watershed, and classification."""

    # Preprocessing
    max_width: int = 1000
    max_height: int = 1000
    blur_kernel_size: int = 5
    blur_sigma: float = 0.0

    # HSV colour bounds (OpenCV ranges: H in 0..179, S in 0..255, V in 0..255)
    red_low_1: tuple[int, int, int] = (0, 85, 35)
    red_high_1: tuple[int, int, int] = (8, 255, 255)
    red_low_2: tuple[int, int, int] = (165, 70, 35)
    red_high_2: tuple[int, int, int] = (179, 255, 255)

    green_low: tuple[int, int, int] = (34, 50, 40)
    green_high: tuple[int, int, int] = (85, 255, 255)

    yellow_low: tuple[int, int, int] = (25, 75, 70)
    yellow_high: tuple[int, int, int] = (34, 255, 255)

    orange_low: tuple[int, int, int] = (9, 130, 80)
    orange_high: tuple[int, int, int] = (24, 255, 255)

    # Morphology and noise filtering
    open_kernel_size: int = 5
    close_kernel_size: int = 7
    max_hole_area: int = 2500
    min_area_px: int = 1200
    min_area_ratio: float = 0.0025
    max_area_ratio: float = 0.28

    # Shape validity filters for a single detected fruit
    min_solidity: float = 0.68
    min_circularity: float = 0.42
    max_aspect_ratio: float = 1.9
    split_min_solidity: float = 0.48
    split_min_circularity: float = 0.24

    # Conditional watershed triggers (only split blobs that look merged)
    watershed_min_solidity: float = 0.87
    watershed_max_aspect_ratio: float = 1.45
    watershed_area_factor: float = 1.75
    watershed_cluster_ratio: float = 0.075
    watershed_min_peak_dist: float = 20.0
    watershed_peak_window: int = 21
    watershed_min_center_ratio: float = 0.65
    watershed_nms_ratio: float = 0.86
    watershed_saddle_ratio: float = 0.86
    watershed_seed_ratio: float = 0.25

    # Duplicate bounding-box suppression
    dedup_same_class_iou: float = 0.55
    dedup_same_class_contain: float = 0.72
    dedup_any_class_iou: float = 0.72

    # Classification thresholds (Apple vs Orange vs Uncertain)
    min_valid_sat: int = 45
    min_valid_val: int = 35
    orange_classify_min_sat: int = 125
    apple_min_red_ratio: float = 0.20
    apple_min_green_ratio: float = 0.20
    apple_min_mixed_ratio: float = 0.28
    apple_min_rg_for_mixed: float = 0.15
    orange_min_ratio: float = 0.55
    min_classification_confidence: float = 0.60
    min_score_margin: float = 0.14

    # Drawing colours (BGR)
    apple_box_color: tuple[int, int, int] = (50, 205, 50)
    orange_box_color: tuple[int, int, int] = (0, 140, 255)
    uncertain_box_color: tuple[int, int, int] = (200, 180, 40)
