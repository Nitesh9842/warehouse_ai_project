"""
Dataset Preparation Script
===========================
Converts the TrashNet dataset (6 classes) into 3 warehouse categories:

    Fragile   ← glass
    Heavy     ← metal + cardboard
    Hazardous ← trash

TrashNet download link:
    https://www.kaggle.com/datasets/feyzazkefe/trashnet

Usage:
    python prepare_dataset.py --source "path/to/trashnet/dataset-resized" --dest dataset

After running, the dataset/ folder will contain:
    dataset/
        fragile/      (glass images)
        heavy/         (metal + cardboard images)
        hazardous/     (trash images)
"""

import os
import shutil
import argparse


# ---------------------------------------------------------------------------
# Mapping from TrashNet classes to our 3 warehouse categories
# ---------------------------------------------------------------------------
CLASS_MAPPING = {
    "glass":     "fragile",      # Glass items are fragile
    "metal":     "heavy",        # Metal items are heavy
    "cardboard": "heavy",        # Cardboard boxes are heavy
    "trash":     "hazardous",    # General trash may be hazardous
}

# Classes we skip (not relevant to our 3 categories)
SKIP_CLASSES = {"paper", "plastic"}


def prepare_dataset(source_dir, dest_dir):
    """
    Copy images from TrashNet source directory into 3 category folders.

    Args:
        source_dir (str): Path to the TrashNet dataset root.
                          Should contain subfolders: glass, metal, cardboard, trash, paper, plastic
        dest_dir (str):   Path to the output dataset directory.
                          Will create: fragile/, heavy/, hazardous/
    """
    # Check source directory exists
    if not os.path.isdir(source_dir):
        print(f"[ERROR] Source directory not found: {source_dir}")
        print("Please download TrashNet from:")
        print("  https://www.kaggle.com/datasets/feyzazkefe/trashnet")
        return

    # Create destination folders
    for category in ["fragile", "heavy", "hazardous"]:
        cat_dir = os.path.join(dest_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        print(f"[INFO] Created directory: {cat_dir}")

    # Track counts
    counts = {"fragile": 0, "heavy": 0, "hazardous": 0}
    skipped = 0

    # Walk through source directory
    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)

        # Skip if not a directory
        if not os.path.isdir(class_path):
            continue

        # Skip classes we don't need
        if class_name.lower() in SKIP_CLASSES:
            num_files = len([f for f in os.listdir(class_path)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            skipped += num_files
            print(f"[SKIP] {class_name}: {num_files} images (not mapped)")
            continue

        # Get the target category
        target_category = CLASS_MAPPING.get(class_name.lower())
        if target_category is None:
            print(f"[WARN] Unknown class: {class_name}, skipping...")
            continue

        # Copy images
        target_dir = os.path.join(dest_dir, target_category)
        for fname in os.listdir(class_path):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            src_file = os.path.join(class_path, fname)
            # Prefix with original class to avoid filename collisions
            dst_fname = f"{class_name}_{fname}"
            dst_file = os.path.join(target_dir, dst_fname)

            shutil.copy2(src_file, dst_file)
            counts[target_category] += 1

        print(f"[DONE] {class_name} → {target_category}: "
              f"{counts[target_category]} images so far")

    # Print summary
    print("\n" + "=" * 50)
    print("  DATASET PREPARATION SUMMARY")
    print("=" * 50)
    print(f"  Fragile   (glass):             {counts['fragile']} images")
    print(f"  Heavy     (metal + cardboard): {counts['heavy']} images")
    print(f"  Hazardous (trash):             {counts['hazardous']} images")
    total = sum(counts.values())
    print(f"  Total:                         {total} images")
    print(f"  Skipped (paper, plastic):      {skipped} images")
    print(f"\n  Dataset saved to: {os.path.abspath(dest_dir)}")
    print("=" * 50)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert TrashNet dataset to 3 warehouse categories"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to TrashNet dataset root (folder containing glass, metal, etc.)"
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="dataset",
        help="Path to output dataset directory (default: dataset)"
    )

    args = parser.parse_args()
    prepare_dataset(args.source, args.dest)
