"""
Integration Demo — Full Pipeline
==================================
This script ties together all three modules:
    1. Computer Vision: Detect objects in an image
    2. Machine Learning: Classify the detected object
    3. RAG System: Retrieve handling instructions

Pipeline:
    Image → CV (detect) → ML (classify) → RAG (query) → Answer

Usage:
    python main_demo.py
    python main_demo.py --image path/to/image.jpg

Requirements:
    - Trained model must exist at ml/model.h5
    - RAG docs must exist in rag/docs/
"""

import os
import sys
import argparse
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Fix import paths so we can import from sibling directories
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# Add project root to Python path
sys.path.insert(0, PROJECT_DIR)

# Now we can import from cv, ml, and rag modules
from cv.cv_module import detect_objects, crop_largest_object, generate_sample_image
from ml.predict import predict_image
from rag.rag_system import RAGSystem


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
SAMPLE_DIR = os.path.join(PROJECT_DIR, "cv", "sample_images")

# Predefined queries based on classification result
CATEGORY_QUERIES = {
    "fragile": "How should I handle fragile glass items? What gripper settings should I use?",
    "heavy": "How should I handle heavy items? What are the lifting procedures?",
    "hazardous": "How should I handle hazardous materials? What safety precautions are needed?",
}


# ---------------------------------------------------------------------------
# Integration Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(image_path):
    """
    Run the full detection → classification → query pipeline.

    Args:
        image_path (str): Path to the input image.

    Returns:
        result (dict): Dictionary with detection, classification, and RAG results.
    """
    result = {
        'image_path': image_path,
        'detections': [],
        'classification': None,
        'confidence': 0.0,
        'handling_instructions': '',
        'sources': []
    }

    print("\n" + "=" * 60)
    print("  WAREHOUSE AI — INTEGRATED PIPELINE DEMO")
    print("=" * 60)

    # =====================================================================
    # STEP 1: Computer Vision — Detect Objects
    # =====================================================================
    print(f"\n{'─'*60}")
    print("  STEP 1: OBJECT DETECTION (Computer Vision)")
    print(f"{'─'*60}")
    print(f"  Input image: {image_path}")

    detections, annotated = detect_objects(
        image_path,
        save_result=True,
        result_dir=RESULTS_DIR
    )

    result['detections'] = detections

    if not detections:
        print("\n  [WARN] No objects detected in the image.")
        print("  Attempting to classify the full image instead...")
        # Use the full image for classification
        cropped = None
    else:
        print(f"\n  ✓ Detected {len(detections)} object(s)")
        for i, det in enumerate(detections):
            x, y, w, h = det['bbox']
            cx, cy = det['center']
            print(f"    Object {i+1}: {w}x{h} px, center=({cx},{cy})")

        # Crop the largest detected object for classification
        cropped, largest_det = crop_largest_object(image_path)

    # =====================================================================
    # STEP 2: Machine Learning — Classify the Object
    # =====================================================================
    print(f"\n{'─'*60}")
    print("  STEP 2: OBJECT CLASSIFICATION (Machine Learning)")
    print(f"{'─'*60}")

    # Choose input: cropped object or full image
    if cropped is not None:
        print("  Classifying the largest detected object...")
        pred_class, confidence, all_probs = predict_image(cropped)
    else:
        print("  Classifying the full image...")
        pred_class, confidence, all_probs = predict_image(image_path)

    if pred_class is None:
        print("\n  [ERROR] Classification failed.")
        print("  Make sure the model is trained: cd ml && python train_model.py")
        return result

    result['classification'] = pred_class
    result['confidence'] = confidence

    print(f"\n  ✓ Classification Result:")
    print(f"    Category:   {pred_class.upper()}")
    print(f"    Confidence: {confidence:.2%}")
    print(f"\n    All probabilities:")
    for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 20)
        print(f"      {cls:12s}: {prob:.4f} {bar}")

    # =====================================================================
    # STEP 3: RAG System — Get Handling Instructions
    # =====================================================================
    print(f"\n{'─'*60}")
    print("  STEP 3: HANDLING INSTRUCTIONS (RAG System)")
    print(f"{'─'*60}")

    # Build the query based on classification
    query = CATEGORY_QUERIES.get(
        pred_class,
        f"How should I handle {pred_class} items in the warehouse?"
    )
    print(f"  Query: \"{query}\"")

    # Initialize RAG system and get answer
    print("\n  Initializing RAG system...")
    rag = RAGSystem()

    answer, sources = rag.query(query)
    result['handling_instructions'] = answer
    result['sources'] = sources

    print(f"\n  ✓ Retrieved instructions from: {', '.join(sources)}")
    print(f"\n  {'─'*56}")
    print("  HANDLING INSTRUCTIONS:")
    print(f"  {'─'*56}")
    for line in answer.split('\n'):
        print(f"  {line}")

    # =====================================================================
    # SUMMARY
    # =====================================================================
    print(f"\n{'='*60}")
    print("  PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"  Image:          {os.path.basename(image_path)}")
    print(f"  Objects found:  {len(detections)}")
    print(f"  Classification: {pred_class.upper()} ({confidence:.1%})")
    print(f"  Sources used:   {', '.join(sources)}")
    print(f"  Results dir:    {RESULTS_DIR}")
    print(f"{'='*60}")

    return result


# ---------------------------------------------------------------------------
# Interactive Mode
# ---------------------------------------------------------------------------
def interactive_mode():
    """
    Interactive mode: let the user ask follow-up questions using the RAG system.
    """
    print("\n" + "=" * 60)
    print("  INTERACTIVE Q&A MODE")
    print("  Type your questions about warehouse handling.")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    # Initialize RAG system once
    rag = RAGSystem()

    while True:
        print()
        question = input("  Your question: ").strip()

        if question.lower() in ('quit', 'exit', 'q'):
            print("\n  Goodbye!")
            break

        if not question:
            continue

        answer, sources = rag.query(question)
        print(f"\n  Answer (from {', '.join(sources)}):")
        print(f"  {'─'*50}")
        for line in answer.split('\n'):
            print(f"  {line}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Warehouse AI — Integrated Pipeline Demo"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an image to process. If not provided, uses a sample image."
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter interactive Q&A mode after the pipeline."
    )

    args = parser.parse_args()

    # Determine the image to use
    if args.image:
        image_path = args.image
    else:
        # Use a sample image (generate if needed)
        os.makedirs(SAMPLE_DIR, exist_ok=True)
        sample_path = os.path.join(SAMPLE_DIR, "warehouse_boxes_1.jpg")

        if not os.path.exists(sample_path):
            print("[INFO] No sample image found. Generating one...")
            generate_sample_image(sample_path)

        image_path = sample_path

    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Run the pipeline
    result = run_pipeline(image_path)

    # Enter interactive mode if requested
    if args.interactive:
        interactive_mode()
    else:
        print("\n  Tip: Run with --interactive flag for Q&A mode:")
        print("    python main_demo.py --interactive")
