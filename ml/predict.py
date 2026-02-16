"""
Prediction Module — Classify a Single Image
=============================================
Load the trained CNN model and predict the category of a given image.

Categories:
    - Fragile   (glass items)
    - Heavy     (metal + cardboard items)
    - Hazardous (trash items)

Usage:
    python predict.py --image path/to/image.jpg

    # Or use from another script:
    from predict import predict_image
    label, confidence = predict_image("path/to/image.jpg")
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.preprocessing.image import load_img, img_to_array # type: ignore
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IMG_SIZE = 64  # Must match the training image size

# Class names in alphabetical order (same as training)
CLASS_NAMES = ["fragile", "hazardous", "heavy"]

# Path to the trained model
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.h5")


# ---------------------------------------------------------------------------
# Load Model (cached so it's only loaded once)
# ---------------------------------------------------------------------------
_model_cache = None


def get_model(model_path=None):
    """
    Load and cache the trained model.

    Args:
        model_path (str): Path to the .h5 model file. Defaults to model.h5.

    Returns:
        model: Loaded Keras model.
    """
    global _model_cache

    if model_path is None:
        model_path = MODEL_PATH

    if _model_cache is None:
        if not os.path.exists(model_path):
            print(f"[ERROR] Model file not found: {model_path}")
            print("Please train the model first:")
            print("  cd ml")
            print("  python train_model.py")
            return None

        print(f"[INFO] Loading model from: {model_path}")
        _model_cache = load_model(model_path)
        print("[INFO] Model loaded successfully.")

    return _model_cache


# ---------------------------------------------------------------------------
# Predict a Single Image
# ---------------------------------------------------------------------------
def predict_image(image_input, model_path=None):
    """
    Predict the category of a single image.

    Args:
        image_input: Either a file path (str) or a numpy array (BGR or RGB).
        model_path (str): Optional path to the model file.

    Returns:
        predicted_class (str): One of 'fragile', 'hazardous', 'heavy'.
        confidence (float): Confidence score (0 to 1).
        all_probs (dict): Probabilities for all classes.
    """
    # Load the model
    model = get_model(model_path)
    if model is None:
        return None, 0.0, {}

    # --- Prepare the image ---
    if isinstance(image_input, str):
        # Input is a file path
        if not os.path.exists(image_input):
            print(f"[ERROR] Image file not found: {image_input}")
            return None, 0.0, {}

        # Load and resize the image
        img = load_img(image_input, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = img_to_array(img)
    elif isinstance(image_input, np.ndarray):
        # Input is a numpy array (e.g., from OpenCV)
        import cv2
        # If image has BGR channels (OpenCV format), convert to RGB
        if len(image_input.shape) == 3 and image_input.shape[2] == 3:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = image_input
        # Resize to expected size
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_array = img_resized.astype(np.float64)
    else:
        print("[ERROR] Invalid input. Provide a file path or numpy array.")
        return None, 0.0, {}

    # Normalize pixel values to [0, 1]
    img_array = img_array / 255.0

    # Add batch dimension: (64, 64, 3) → (1, 64, 64, 3)
    img_batch = np.expand_dims(img_array, axis=0)

    # --- Run prediction ---
    predictions = model.predict(img_batch, verbose=0)
    predicted_index = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_index])
    predicted_class = CLASS_NAMES[predicted_index]

    # All probabilities
    all_probs = {CLASS_NAMES[i]: float(predictions[0][i])
                 for i in range(len(CLASS_NAMES))}

    return predicted_class, confidence, all_probs


# ---------------------------------------------------------------------------
# Main: Predict from command line
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict the category of a warehouse item image"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image file to classify"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to the trained model file (default: model.h5)"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("  WAREHOUSE ITEM CLASSIFIER — PREDICTION")
    print("=" * 50)

    # Run prediction
    predicted_class, confidence, all_probs = predict_image(
        args.image, args.model
    )

    if predicted_class is not None:
        print(f"\n  Image: {args.image}")
        print(f"\n  Predicted Class: {predicted_class.upper()}")
        print(f"  Confidence:      {confidence:.4f} ({confidence*100:.1f}%)")
        print(f"\n  All Probabilities:")
        for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
            bar = "█" * int(prob * 30)
            print(f"    {cls:12s}: {prob:.4f} {bar}")
    else:
        print("[ERROR] Prediction failed.")
        sys.exit(1)

    print("\n" + "=" * 50)
