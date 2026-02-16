"""
Computer Vision Module for Warehouse Object Detection
======================================================
This module uses OpenCV to:
1. Detect boxes/packages using edge detection and contour detection
2. Draw bounding boxes around detected objects
3. Display object dimensions (width x height) in pixels
4. Display center coordinates of each detected object

Usage:
    python cv_module.py
"""

import cv2
import numpy as np
import os
import sys

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Minimum contour area (in pixels) to be considered a valid object.
# Small contours (noise) are filtered out.
MIN_CONTOUR_AREA = 2000

# Canny edge detection thresholds
CANNY_LOW = 50
CANNY_HIGH = 150

# Gaussian blur kernel size (must be odd)
BLUR_KERNEL = (5, 5)

# Colors for drawing (BGR format)
BOX_COLOR = (0, 255, 0)       # Green bounding box
CENTER_COLOR = (0, 0, 255)    # Red center dot
TEXT_COLOR = (255, 255, 255)   # White text


# ---------------------------------------------------------------------------
# Helper: Generate a synthetic sample image with boxes/packages
# ---------------------------------------------------------------------------
def generate_sample_image(save_path):
    """
    Create a synthetic image showing warehouse-like boxes on a background.
    This is used when no real sample images are available.

    Args:
        save_path (str): Path to save the generated image.

    Returns:
        img (numpy.ndarray): The generated image.
    """
    # Create a gray background (like a warehouse floor)
    img = np.ones((600, 800, 3), dtype=np.uint8) * 200

    # Draw some "boxes" as colored rectangles
    # Box 1 - large brown box
    cv2.rectangle(img, (50, 80), (250, 280), (60, 100, 160), -1)
    cv2.rectangle(img, (50, 80), (250, 280), (40, 70, 120), 3)

    # Box 2 - medium blue box
    cv2.rectangle(img, (320, 150), (500, 350), (180, 130, 70), -1)
    cv2.rectangle(img, (320, 150), (500, 350), (140, 100, 50), 3)

    # Box 3 - small green package
    cv2.rectangle(img, (560, 300), (700, 420), (80, 160, 80), -1)
    cv2.rectangle(img, (560, 300), (700, 420), (50, 120, 50), 3)

    # Box 4 - tall narrow box
    cv2.rectangle(img, (100, 350), (200, 560), (100, 100, 180), -1)
    cv2.rectangle(img, (100, 350), (200, 560), (70, 70, 140), 3)

    # Box 5 - wide flat package
    cv2.rectangle(img, (350, 420), (650, 500), (160, 140, 100), -1)
    cv2.rectangle(img, (350, 420), (650, 500), (120, 100, 70), 3)

    # Add some texture/noise to make it more realistic
    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    # Save the image
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, img)
    print(f"[INFO] Sample image saved to: {save_path}")

    return img


# ---------------------------------------------------------------------------
# Core Function: Detect objects in an image
# ---------------------------------------------------------------------------
def detect_objects(image_path, save_result=True, result_dir=None):
    """
    Detect boxes/packages in an image using edge detection and contour analysis.

    Steps:
        1. Load the image
        2. Convert to grayscale
        3. Apply Gaussian blur to reduce noise
        4. Apply Canny edge detection
        5. Find contours
        6. Filter small contours (noise)
        7. Draw bounding boxes with dimensions and center coordinates

    Args:
        image_path (str): Path to the input image.
        save_result (bool): Whether to save the annotated image.
        result_dir (str): Directory to save results. Defaults to ../results/.

    Returns:
        detections (list): List of dicts with keys:
            'bbox': (x, y, w, h)
            'center': (cx, cy)
            'area': contour area in pixels
        annotated_image (numpy.ndarray): The image with bounding boxes drawn.
    """
    # --- Step 1: Load the image ---
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Cannot load image: {image_path}")
        return [], None

    print(f"[INFO] Loaded image: {image_path}")
    print(f"[INFO] Image size: {img.shape[1]}w x {img.shape[0]}h pixels")

    # Make a copy for drawing annotations
    annotated = img.copy()

    # --- Step 2: Convert to grayscale ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Step 3: Apply Gaussian blur to reduce noise ---
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

    # --- Step 4: Apply Canny edge detection ---
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)

    # Optional: dilate edges to close small gaps
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # --- Step 5: Find contours ---
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"[INFO] Total contours found: {len(contours)}")

    # --- Step 6 & 7: Filter and draw ---
    detections = []
    obj_count = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        # Skip small contours (noise)
        if area < MIN_CONTOUR_AREA:
            continue

        obj_count += 1

        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)

        # Calculate center point
        cx = x + w // 2
        cy = y + h // 2

        # Store detection info
        detection = {
            'bbox': (x, y, w, h),
            'center': (cx, cy),
            'area': area
        }
        detections.append(detection)

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), BOX_COLOR, 2)

        # Draw center point
        cv2.circle(annotated, (cx, cy), 5, CENTER_COLOR, -1)

        # Prepare label text
        dim_text = f"Object {obj_count}: {w}x{h} px"
        center_text = f"Center: ({cx}, {cy})"

        # Draw dimension label above the box
        cv2.putText(annotated, dim_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1, cv2.LINE_AA)

        # Draw center label below the dimension text
        cv2.putText(annotated, center_text, (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_COLOR, 1, cv2.LINE_AA)

        # Print detection info to console
        print(f"  Object {obj_count}: bbox=({x},{y},{w},{h}), "
              f"center=({cx},{cy}), area={area:.0f} px²")

    print(f"[INFO] Valid objects detected: {obj_count}")

    # --- Save the annotated image ---
    if save_result:
        if result_dir is None:
            result_dir = os.path.join(os.path.dirname(__file__), "..", "results")
        os.makedirs(result_dir, exist_ok=True)

        # Save annotated image
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        result_path = os.path.join(result_dir, f"{base_name}_detected.jpg")
        cv2.imwrite(result_path, annotated)
        print(f"[INFO] Result saved to: {result_path}")

        # Also save the edge map for visualization
        edge_path = os.path.join(result_dir, f"{base_name}_edges.jpg")
        cv2.imwrite(edge_path, edges)
        print(f"[INFO] Edge map saved to: {edge_path}")

    return detections, annotated


# ---------------------------------------------------------------------------
# Function to crop the largest detected object from an image
# ---------------------------------------------------------------------------
def crop_largest_object(image_path):
    """
    Detect objects and return the cropped region of the largest detected object.
    Useful for passing to the ML classifier.

    Args:
        image_path (str): Path to the input image.

    Returns:
        cropped (numpy.ndarray or None): Cropped image of the largest object.
        detection (dict or None): Detection info for the largest object.
    """
    detections, _ = detect_objects(image_path, save_result=False)

    if not detections:
        print("[WARN] No objects detected.")
        return None, None

    # Find the largest object by area
    largest = max(detections, key=lambda d: d['area'])
    x, y, w, h = largest['bbox']

    # Load original image and crop
    img = cv2.imread(image_path)
    cropped = img[y:y+h, x:x+w]

    print(f"[INFO] Cropped largest object: {w}x{h} px at ({x},{y})")
    return cropped, largest


# ---------------------------------------------------------------------------
# Main: Run detection on sample images
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(script_dir, "sample_images")
    result_dir = os.path.join(script_dir, "..", "results")

    # Create sample image if none exist
    os.makedirs(sample_dir, exist_ok=True)
    sample_files = [f for f in os.listdir(sample_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if len(sample_files) == 0:
        print("[INFO] No sample images found. Generating synthetic samples...")
        generate_sample_image(os.path.join(sample_dir, "warehouse_boxes_1.jpg"))
        generate_sample_image(os.path.join(sample_dir, "warehouse_boxes_2.jpg"))
        sample_files = os.listdir(sample_dir)

    # Run detection on each sample image
    print("\n" + "=" * 60)
    print("  WAREHOUSE OBJECT DETECTION - Computer Vision Module")
    print("=" * 60)

    for fname in sample_files:
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        print(f"\n--- Processing: {fname} ---")
        image_path = os.path.join(sample_dir, fname)
        detections, annotated = detect_objects(image_path, save_result=True,
                                                result_dir=result_dir)
        print(f"--- Done: {len(detections)} objects detected ---")

    print(f"\n[INFO] All results saved in: {result_dir}")
    print("[INFO] CV module finished successfully.")
