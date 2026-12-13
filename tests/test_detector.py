"""Automated tests for classical apple and orange detection."""

import sys
from pathlib import Path

import cv2
import numpy as np

TASK2_DIR = Path(__file__).resolve().parents[1] / "task2_object_search"
sys.path.insert(0, str(TASK2_DIR))

from config import DetectorConfig
from detector import Detection, _suppress_duplicate_boxes, classify_fruit, detect_fruits
from image_utils import draw_detections, preprocess_image, resize_with_aspect_ratio
from main import collect_input_images, main


def _blank_canvas(height: int = 480, width: int = 640) -> np.ndarray:
    """Create a neutral light-grey studio canvas in BGR."""
    return np.full((height, width, 3), 235, dtype=np.uint8)


def test_resize_preserves_aspect_ratio():
    large = np.zeros((1500, 3000, 3), dtype=np.uint8)
    resized = resize_with_aspect_ratio(large, max_width=1000, max_height=1000)
    assert resized.shape[:2] == (500, 1000)


def test_preprocess_returns_bgr_and_hsv():
    img = _blank_canvas(120, 160)
    blurred, hsv = preprocess_image(img, blur_kernel_size=5)
    assert blurred.shape == img.shape
    assert hsv.shape == img.shape
    assert hsv.dtype == np.uint8


def test_detects_red_green_mixed_apples_and_oranges():
    canvas = _blank_canvas(500, 750)
    # Red apple (BGR)
    cv2.circle(canvas, (120, 150), 55, (30, 30, 210), -1)
    # Green apple (BGR)
    cv2.circle(canvas, (300, 150), 55, (45, 195, 70), -1)
    # Mixed red + yellow-green apple (two overlapping halves inside one circle)
    cv2.ellipse(canvas, (480, 150), (55, 55), 0, 90, 270, (35, 35, 200), -1)
    cv2.ellipse(canvas, (480, 150), (55, 55), 0, -90, 90, (55, 205, 195), -1)
    # Two oranges (BGR: high red, medium-high green, very low blue)
    cv2.circle(canvas, (200, 350), 55, (10, 140, 245), -1)
    cv2.circle(canvas, (420, 350), 55, (15, 130, 240), -1)

    _, detections, counts, _ = detect_fruits(canvas, DetectorConfig())
    assert counts["Apple"] == 3
    assert counts["Orange"] == 2
    assert [d.instance_name for d in detections if d.label == "Apple"] == [
        "Apple 1",
        "Apple 2",
        "Apple 3",
    ]
    assert [d.instance_name for d in detections if d.label == "Orange"] == [
        "Orange 1",
        "Orange 2",
    ]


def test_filters_small_noise_regions():
    canvas = _blank_canvas(400, 500)
    # Tiny red noise specks (< min_area_px)
    cv2.circle(canvas, (60, 60), 8, (20, 20, 220), -1)
    cv2.circle(canvas, (120, 90), 10, (10, 140, 245), -1)
    # Real-sized green apple
    cv2.circle(canvas, (280, 220), 55, (45, 190, 65), -1)

    _, detections, counts, _ = detect_fruits(canvas, DetectorConfig())
    assert counts["Apple"] == 1
    assert counts["Orange"] == 0
    assert len(detections) == 1


def test_splits_touching_fruits_with_watershed():
    canvas = _blank_canvas(400, 600)
    # Two touching oranges (light overlap creating a pinched waist)
    cv2.circle(canvas, (190, 200), 60, (10, 138, 245), -1)
    cv2.circle(canvas, (285, 200), 60, (10, 138, 245), -1)
    # Touching green apple and orange
    cv2.circle(canvas, (430, 200), 55, (45, 195, 70), -1)

    _, detections, counts, _ = detect_fruits(canvas, DetectorConfig())
    assert counts["Orange"] == 2
    assert counts["Apple"] == 1
    assert len(detections) == 3


def test_missing_samples_returns_gracefully(tmp_path, capsys, monkeypatch):
    empty_samples = tmp_path / "samples"
    empty_samples.mkdir()
    assert collect_input_images(None, empty_samples) == []

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--samples-dir", str(empty_samples), "--no-display"],
    )
    code = main()
    out = capsys.readouterr().out
    assert code == 0
    assert "No input photograph found" in out


def test_runs_on_real_sample_images(tmp_path):
    samples = sorted((TASK2_DIR / "samples").glob("*.jpg"))
    assert len(samples) >= 1, "Expected at least one real sample photograph in samples/"

    for sample_path in samples:
        img = cv2.imread(str(sample_path))
        assert img is not None
        resized, detections, counts, _ = detect_fruits(img, DetectorConfig())
        assert counts["Apple"] + counts["Orange"] == len(detections)
        assert counts["Apple"] >= 1
        assert counts["Orange"] >= 1

        annotated = draw_detections(resized, detections, counts)
        assert annotated.shape[0] > resized.shape[0]
        out_file = tmp_path / f"{sample_path.stem}_detected.jpg"
        assert cv2.imwrite(str(out_file), annotated)
        assert out_file.is_file()


def test_uncertain_class_when_features_are_ambiguous():
    cfg = DetectorConfig()
    ambiguous = {
        "red_ratio": 0.08,
        "green_ratio": 0.06,
        "yellow_ratio": 0.35,
        "orange_ratio": 0.25,
        "mean_sat": 115.0,
        "hue_std": 16.0,
        "circularity": 0.78,
        "solidity": 0.90,
        "aspect_ratio": 1.12,
    }
    label, _ = classify_fruit(ambiguous, cfg)
    assert label == "Uncertain"


def test_suppresses_duplicate_overlapping_boxes():
    cfg = DetectorConfig()
    d1 = Detection("Apple", "", (100, 100, 120, 120), 11000, 0.95, {})
    d2 = Detection("Apple", "", (108, 108, 100, 100), 8000, 0.85, {})
    d3 = Detection("Orange", "", (260, 100, 115, 115), 10500, 0.92, {})
    kept = _suppress_duplicate_boxes([d1, d2, d3], cfg)
    assert len(kept) == 2
    assert {d.bbox for d in kept} == {(100, 100, 120, 120), (260, 100, 115, 115)}
