# Intelligent Object Recognition and Query System for Warehouse Robotics

## Project Overview

This project demonstrates an AI-powered warehouse robotics system that combines:
1. **Computer Vision (OpenCV)** — Detect and measure packages/boxes in images
2. **Machine Learning (CNN)** — Classify objects into Fragile, Heavy, or Hazardous categories
3. **RAG System (Retrieval-Augmented Generation)** — Answer handling queries using a knowledge base
4. **Integration** — A unified pipeline that detects, classifies, and advises on object handling

---

## Project Structure

```
warehouse_ai_project/
│
├── cv/
│   ├── cv_module.py          # Computer vision: edge/contour detection, bounding boxes
│   └── sample_images/        # Sample images for testing CV module
│
├── ml/
│   ├── prepare_dataset.py    # Script to convert TrashNet → 3 categories
│   ├── train_model.py        # Train CNN classifier (fragile/heavy/hazardous)
│   ├── predict.py            # Predict class of a single image
│   ├── model.h5              # Saved trained model (generated after training)
│   └── dataset/              # Dataset organized into 3 classes
│       ├── fragile/          # Glass images from TrashNet
│       ├── heavy/            # Metal + Cardboard images from TrashNet
│       └── hazardous/        # Trash images from TrashNet
│
├── rag/
│   ├── rag_system.py         # RAG pipeline: embeddings + FAISS + retrieval
│   └── docs/                 # Knowledge base documents
│       ├── fragile.txt
│       ├── heavy.txt
│       ├── hazardous.txt
│       ├── safety.txt
│       └── gripper.txt
│
├── integration/
│   └── main_demo.py          # Full pipeline: CV → ML → RAG
│
├── results/                  # Output images and results saved here
│
├── README.md
└── requirements.txt
```

---

## Setup Instructions

### 1. Clone / Download the Project

Place the project folder anywhere on your system.

### 2. Create a Virtual Environment (Recommended)

```bash
cd warehouse_ai_project
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

1. Download the **TrashNet** dataset from Kaggle:
   https://www.kaggle.com/datasets/feyzazkefe/trashnet

2. Extract the dataset. You should see folders like:
   `glass/`, `metal/`, `cardboard/`, `trash/`, `paper/`, `plastic/`

3. Run the dataset preparation script:

```bash
cd ml
python prepare_dataset.py --source "path/to/trashnet/dataset-resized" --dest dataset
```

This will copy and reorganize images into 3 categories:
- **fragile/** ← glass
- **heavy/** ← metal + cardboard
- **hazardous/** ← trash

---

## How to Run Each Part

### Part 1: Computer Vision

```bash
cd cv
python cv_module.py
```

This will:
- Load sample images (or generate synthetic ones if none exist)
- Detect objects using edge detection and contour analysis
- Draw bounding boxes with dimensions and center coordinates
- Save annotated images to `../results/`

### Part 2: Machine Learning

**Train the model:**
```bash
cd ml
python train_model.py
```

This will:
- Load images from `dataset/` (fragile, heavy, hazardous)
- Resize all images to 64×64 pixels
- Train a simple CNN classifier
- Save the model as `model.h5`
- Print accuracy, precision, recall, and confusion matrix

**Predict on a single image:**
```bash
cd ml
python predict.py --image path/to/image.jpg
```

### Part 3: RAG System

```bash
cd rag
python rag_system.py
```

This will:
- Load text documents from `docs/`
- Split them into chunks
- Create embeddings using Sentence-Transformers
- Store in a FAISS vector index
- Run 3 example queries and show retrieved answers

### Part 4: Integration Demo

```bash
cd integration
python main_demo.py
```

This will:
- Detect an object in a sample image (CV)
- Classify it using the trained ML model
- Ask "How should this object be handled?"
- Use the RAG system to generate an answer

---

## Approach & Explanation

### Computer Vision
We use OpenCV to convert images to grayscale, apply Gaussian blur for noise reduction, then perform Canny edge detection. Contours are found using `cv2.findContours()`, and we filter by area to ignore noise. Bounding rectangles are drawn around valid contours, with dimensions and center coordinates overlaid.

### Machine Learning
A simple Convolutional Neural Network (CNN) with 3 convolutional blocks is used. Images are resized to 64×64×3 and normalized. The model uses categorical cross-entropy loss. We split data 80/20 for training and validation. After training, we evaluate on the validation set and produce a confusion matrix.

### RAG System
Documents describing handling procedures are chunked using LangChain's text splitter. Each chunk is embedded using the `all-MiniLM-L6-v2` sentence-transformer model and stored in a FAISS vector store. When a user asks a question, the query is embedded, and the top-k most similar chunks are retrieved as context for the answer.

### Integration
The main demo ties all three modules together. An image is processed by the CV module to detect objects, then the ML model classifies the detected region, and finally the RAG system retrieves relevant handling instructions based on the predicted class.

---

## Challenges Faced

1. **Dataset mapping**: TrashNet has 6 classes but we need only 3. We mapped glass→fragile, metal+cardboard→heavy, trash→hazardous, and excluded paper and plastic to keep categories meaningful.

2. **Small dataset size**: TrashNet is relatively small. Data augmentation (rotation, flip, zoom) during training helps improve generalization.

3. **CV detection on varied backgrounds**: Edge detection can be noisy. Filtering contours by minimum area and using blur helps reduce false positives.

4. **RAG without an LLM**: We demonstrate retrieval only (no generative LLM) to keep the project lightweight and runnable without API keys. The retrieved chunks serve as the "answer."

5. **Integration across modules**: Each module works independently; the integration script imports from all three, requiring careful path management.

---

## Libraries Used

| Library | Purpose |
|---------|---------|
| opencv-python | Image processing, edge detection, contour detection |
| numpy | Array operations |
| tensorflow | CNN model training and prediction |
| scikit-learn | Metrics (precision, recall, confusion matrix), train/test split |
| matplotlib | Plotting training curves, confusion matrix |
| langchain | Text splitting, document loading for RAG |
| faiss-cpu | Vector similarity search |
| sentence-transformers | Text embeddings for RAG |

---

## License

This project is for educational and assessment purposes only.
