# Task 2 — Classical Object Detection Without Pre-trained Models

A classical computer vision pipeline in **Python, OpenCV, and NumPy** to detect, separate, and label individual **apples** and **oranges** from a single photograph—without YOLO, SSD, Faster R-CNN, DETR, SAM, VLMs, or any pretrained deep-learning detector.

## Project Structure

```text
Guardex_CyberCam2/
├── task2_object_search/
│   ├── main.py          # CLI entry point: loads input image(s), saves & displays output
│   ├── detector.py      # HSV masks, morphology, conditional watershed, classification
│   ├── image_utils.py   # Image I/O, aspect-preserving resize, blur/HSV, drawing & display
│   ├── config.py        # Configurable HSV, area, shape, watershed & class thresholds
│   ├── samples/         # Place input photographs (.jpg/.png/.webp) here
│   └── output/          # Annotated output images are saved here
├── tests/
│   └── test_detector.py # Automated unit & real-image tests
└── requirements.txt
```

## Setup

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Exact Commands to Run

1. Place your photograph containing apples and oranges inside `task2_object_search/samples/` (or pass `--image <path>`).
   *(Two real Creative Commons photographs from Flickr via Openverse are already included in `samples/` for immediate testing.)*
2. Run the project:

```powershell
# Process all photographs in task2_object_search/samples/, save to output/, and display window
.\.venv\Scripts\python.exe task2_object_search\main.py

# Process a single specific photograph without opening a GUI window
.\.venv\Scripts\python.exe task2_object_search\main.py --image path\to\your_photo.jpg --no-display
```

Annotated images are saved to `task2_object_search/output/<name>_detected.<ext>`.

## Algorithms Used

1. **Preprocessing (`image_utils.py`)**:
   - Loads the BGR photograph and resizes oversized inputs (`max_width=1000`, `max_height=1000`) while preserving aspect ratio.
   - Applies a light `5x5` Gaussian blur before converting BGR to HSV so sensor/JPEG noise is reduced without averaging Hue across the `0/179` red wrap-around boundary.
2. **Colour & Morphological Segmentation (`detector.py`)**:
   - Builds configurable HSV masks for red apples (dual wrap-around bounds `0..8` and `165..179`), green apples (`34..85`), yellow/golden apple patches (`25..34`), and citrus oranges (`9..24` with a higher saturation floor).
   - Combines masks into a unified fruit mask, refines with morphological opening (`5x5`) and closing (`7x7`), and fills only small internal holes (`<= 2500 px`, e.g. specular highlights) while preserving gaps between distinct fruits.
3. **Conditional Instance Separation (`detector.py`)**:
   - Evaluates each external contour's solidity, aspect ratio, and area against median/image-area thresholds.
   - Runs **Euclidean distance transform + marker-based `cv2.watershed`** *only when required* (for contours showing concavities, elongation, or multi-fruit area).
   - Uses apple-vs-orange core seams, 1-pixel border padding, and **saddle-checked non-maximum suppression** on smoothed distance peaks so touching fruits split cleanly without over-splitting single apples.
   - Filters residual noise fragments by area, solidity, circularity, aspect ratio, and skin-colour coverage.
4. **Feature-Based Classification & Deduplication (`detector.py`)**:
   - Computes colour ratios (`red`, `green`, `yellow`, `orange`), mean saturation, circular Hue standard deviation, circularity, solidity, and aspect ratio over non-glare pixels.
   - Classifies each fruit as `Apple`, `Orange`, or **`Uncertain`** (when class scores are within `min_score_margin` or confidence falls below `min_classification_confidence`, avoiding forced guesses).
   - Suppresses duplicate/nested bounding boxes via IoU and containment checks before assigning deterministic instance labels (`Apple 1`, `Apple 2`, `Orange 1`, ...).
5. **Output (`image_utils.py`, `main.py`)**:
   - Prepends a clean top summary banner showing total counts (`Apples`, `Oranges`, and `Uncertain` if > 0), draws colour-coded bounding boxes and readable label pills, saves to `task2_object_search/output/`, and displays the result.

## Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Known Limitations (Classical Computer Vision)

- **Heavily Overlapping Fruits (2.5D Occlusion)**: When same-class fruits overlap by more than ~30% along the camera line of sight (such as deep perspective rows or stacked pyramids), the combined silhouette lacks a narrow neck smaller than the occluded fruit's radius. Euclidean distance transform merges overlapping instances into one peak and undercounts stacked fruits (for example, in `sample_apples_and_oranges.jpg` it detects 4 Apples and 3 Oranges out of 6 and 6, and in `sample_green_apple_oranges.jpg` it detects 1 Apple and 3 Oranges out of 1 and 4).
- **Touching Same-Colour Fruits**: Lightly touching fruits with a pinched waist separate reliably via watershed, whereas broadly pressed touching fruits of identical colour have shallow distance saddles and can stay merged or acquire slightly jagged watershed seams.
- **Shadows & Specular Highlights**: Strong cast shadows lower HSV `Value` and `Saturation` on shaded fruit halves, clipping silhouette edges and reducing apparent circularity; intense white reflections locally drop saturation (only small enclosed glare spots are filled).
- **Colour-Similar Backgrounds**: Warm wooden tabletops, terracotta, or cardboard can fall inside the orange/red HSV range (`H ≈ 9–24`), leading to merged foreground/background masks or false-positive detections near cropped image corners.
- **Non-Target Round Produce**: Without semantic object recognition, other round fruits/objects sharing similar hues (e.g. mandarins, limes, red tomatoes) can match the HSV and circularity thresholds.
