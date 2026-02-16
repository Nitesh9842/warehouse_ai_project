"""
Machine Learning Module — Train a CNN Classifier
=================================================
Train a simple Convolutional Neural Network (CNN) to classify warehouse items
into 3 categories:
    1. Fragile   (glass items)
    2. Heavy     (metal + cardboard items)
    3. Hazardous (trash items)

The model uses:
    - Input size: 64x64 RGB images
    - 3 convolutional blocks (Conv2D + MaxPool)
    - Dense layers for classification
    - Data augmentation for better generalization
    - 80/20 train/validation split

Outputs:
    - model.h5                             (saved trained model)
    - ../results/training_history.png      (accuracy/loss curves)
    - ../results/confusion_matrix.png      (confusion matrix heatmap)
    - Console: accuracy, precision, recall

Usage:
    python train_model.py

Prerequisites:
    - Dataset must be prepared in dataset/ folder
    - Run prepare_dataset.py first if not done
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten, # type: ignore
                                      Dense, Dropout, BatchNormalization)
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from sklearn.metrics import (classification_report, confusion_matrix,
                              precision_score, recall_score, accuracy_score)
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IMG_SIZE = 64           # Resize images to 64x64 pixels
BATCH_SIZE = 32         # Number of images per training batch
EPOCHS = 20             # Maximum training epochs
VALIDATION_SPLIT = 0.2  # 80% train, 20% validation
LEARNING_RATE = 0.001   # Adam optimizer learning rate

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.h5")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "..", "results")

# Class names (alphabetical order used by ImageDataGenerator)
CLASS_NAMES = ["fragile", "hazardous", "heavy"]


# ---------------------------------------------------------------------------
# Step 1: Build the CNN Model
# ---------------------------------------------------------------------------
def build_cnn_model(num_classes=3):
    """
    Build a simple CNN with 3 convolutional blocks.

    Architecture:
        Block 1: Conv2D(32) → BatchNorm → MaxPool
        Block 2: Conv2D(64) → BatchNorm → MaxPool
        Block 3: Conv2D(128) → BatchNorm → MaxPool
        Flatten → Dense(128) → Dropout → Dense(num_classes)

    Args:
        num_classes (int): Number of output classes.

    Returns:
        model: Compiled Keras model.
    """
    model = Sequential([
        # --- Block 1 ---
        Conv2D(32, (3, 3), activation='relu', padding='same',
               input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # --- Block 2 ---
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # --- Block 3 ---
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        # --- Classification Head ---
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),   # Regularization to prevent overfitting
        Dense(num_classes, activation='softmax')  # Output probabilities
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# ---------------------------------------------------------------------------
# Step 2: Prepare Data Generators
# ---------------------------------------------------------------------------
def create_data_generators():
    """
    Create training and validation data generators with augmentation.

    Training data gets augmented (rotations, flips, zoom) to increase
    effective dataset size and improve model generalization.

    Validation data is only rescaled (no augmentation).

    Returns:
        train_gen: Training data generator.
        val_gen: Validation data generator.
    """
    # Check dataset exists
    if not os.path.isdir(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}")
        print("Please run prepare_dataset.py first!")
        print("  python prepare_dataset.py --source <trashnet_path> --dest dataset")
        return None, None

    # Count images
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(DATASET_DIR, cls)
        if os.path.isdir(cls_dir):
            count = len([f for f in os.listdir(cls_dir)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  {cls}: {count} images")
        else:
            print(f"  [WARN] Missing class directory: {cls_dir}")

    # Training data generator WITH augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,          # Normalize pixel values to [0, 1]
        rotation_range=20,             # Random rotation up to 20 degrees
        width_shift_range=0.1,         # Random horizontal shift
        height_shift_range=0.1,        # Random vertical shift
        horizontal_flip=True,          # Random horizontal flip
        zoom_range=0.15,               # Random zoom
        validation_split=VALIDATION_SPLIT  # Split for validation
    )

    # Validation data generator WITHOUT augmentation
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=VALIDATION_SPLIT
    )

    # Load training data
    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',           # Use the training partition
        shuffle=True
    )

    # Load validation data
    val_gen = val_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',          # Use the validation partition
        shuffle=False                 # No shuffle for consistent evaluation
    )

    # Print class mapping
    print(f"\n[INFO] Class indices: {train_gen.class_indices}")
    print(f"[INFO] Training samples: {train_gen.samples}")
    print(f"[INFO] Validation samples: {val_gen.samples}")

    return train_gen, val_gen


# ---------------------------------------------------------------------------
# Step 3: Plot Training History
# ---------------------------------------------------------------------------
def plot_training_history(history, save_path):
    """
    Plot accuracy and loss curves for training and validation.

    Args:
        history: Keras training history object.
        save_path (str): Path to save the plot.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', marker='s')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(history.history['loss'], label='Train Loss', marker='o')
    ax2.plot(history.history['val_loss'], label='Val Loss', marker='s')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Training history plot saved to: {save_path}")


# ---------------------------------------------------------------------------
# Step 4: Plot Confusion Matrix
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """
    Plot a confusion matrix heatmap.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: List of class names.
        save_path (str): Path to save the plot.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    # Create heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    # Add labels
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='True Label',
           xlabel='Predicted Label',
           title='Confusion Matrix')

    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Add text annotations in each cell
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {save_path}")


# ---------------------------------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------------------------------
def train():
    """
    Full training pipeline:
        1. Create data generators
        2. Build CNN model
        3. Train the model
        4. Evaluate on validation set
        5. Save model, plots, and metrics
    """
    print("=" * 60)
    print("  WAREHOUSE ITEM CLASSIFIER — CNN TRAINING")
    print("=" * 60)

    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Step 1: Prepare data ---
    print("\n[STEP 1] Preparing data generators...")
    train_gen, val_gen = create_data_generators()
    if train_gen is None or val_gen is None:
        return

    # --- Step 2: Build model ---
    print("\n[STEP 2] Building CNN model...")
    model = build_cnn_model(num_classes=len(CLASS_NAMES))
    model.summary()

    # --- Step 3: Train the model ---
    print("\n[STEP 3] Training the model...")

    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,            # Stop if no improvement for 5 epochs
        restore_best_weights=True
    )
    checkpoint = ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )

    # Train
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # --- Step 4: Evaluate on validation data ---
    print("\n[STEP 4] Evaluating on validation data...")

    # Reset validation generator
    val_gen.reset()

    # Get predictions
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')

    print("\n" + "=" * 40)
    print("  EVALUATION RESULTS")
    print("=" * 40)
    print(f"  Accuracy:  {accuracy:.4f}  ({accuracy*100:.1f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print("=" * 40)

    # Detailed classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # --- Step 5: Save plots ---
    print("\n[STEP 5] Saving plots and model...")

    # Plot training history
    history_path = os.path.join(RESULTS_DIR, "training_history.png")
    plot_training_history(history, history_path)

    # Plot confusion matrix
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES, cm_path)

    # Save final model (best was already saved by checkpoint)
    model.save(MODEL_PATH)
    print(f"[INFO] Model saved to: {MODEL_PATH}")

    print("\n[DONE] Training complete!")
    print(f"  Model: {MODEL_PATH}")
    print(f"  Results: {RESULTS_DIR}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train()
