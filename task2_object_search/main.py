"""CLI entry point for classical apple and orange detection."""

import argparse
from pathlib import Path

import cv2

from config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLES_DIR,
    SUPPORTED_EXTENSIONS,
    DetectorConfig,
)
from detector import detect_fruits
from image_utils import display_image, draw_detections, load_image, save_image


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Detect and label apples and oranges using classical OpenCV + NumPy."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to a single input photograph.",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help=f"Directory scanned when --image is omitted (default: {DEFAULT_SAMPLES_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save annotated images (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open an OpenCV preview window after processing.",
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Also save the binary foreground segmentation mask in output/.",
    )
    return parser.parse_args()


def collect_input_images(image_arg: Path | None, samples_dir: Path) -> list[Path]:
    """Return input image paths from --image or the samples directory."""
    if image_arg is not None:
        return [image_arg]

    if not samples_dir.exists():
        return []

    images = [
        p
        for p in sorted(samples_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return images


def process_image_file(
    image_path: Path,
    output_dir: Path,
    config: DetectorConfig,
    show_window: bool = True,
    save_masks: bool = False,
) -> Path:
    """Run detection on one photograph, save annotated output, and optionally display it."""
    raw_image = load_image(image_path)
    resized, detections, counts, masks = detect_fruits(raw_image, config)
    annotated = draw_detections(resized, detections, counts, config)

    out_path = output_dir / f"{image_path.stem}_detected{image_path.suffix}"
    save_image(annotated, out_path)

    if save_masks:
        mask_path = output_dir / f"{image_path.stem}_mask.png"
        save_image(masks["fruit_mask"], mask_path)

    print(f"\nImage: {image_path}")
    print(f"Saved output: {out_path}")
    summary = f"Total Apples: {counts['Apple']} | Total Oranges: {counts['Orange']}"
    if counts.get("Uncertain", 0) > 0:
        summary += f" | Uncertain: {counts['Uncertain']}"
    print(summary)
    for det in detections:
        x, y, w, h = det.bbox
        print(
            f"  - {det.instance_name:10s} | bbox=({x}, {y}, {w}, {h}) | "
            f"area={det.area} | score={det.confidence:.2f}"
        )

    if show_window:
        try:
            display_image(f"Fruit Detection - {image_path.name}", annotated)
        except cv2.error as exc:
            print(f"Display window unavailable ({exc}); output saved to {out_path}")

    return out_path


def main() -> int:
    """Run fruit detection across the specified photograph or samples folder."""
    args = parse_args()
    config = DetectorConfig()

    images = collect_input_images(args.image, args.samples_dir)
    if not images:
        print(
            "No input photograph found.\n"
            f"Place a test image (.jpg/.png/.webp) inside:\n  {args.samples_dir.resolve()}\n"
            "Or pass one explicitly with:\n  python main.py --image path/to/photo.jpg"
        )
        return 0

    for image_path in images:
        process_image_file(
            image_path=image_path,
            output_dir=args.output_dir,
            config=config,
            show_window=not args.no_display,
            save_masks=args.save_masks,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
