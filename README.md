# Handwritten Digit Recognizer (0–9)

A deep learning project that trains a **Convolutional Neural Network (CNN)** on real handwritten digit photos and serves predictions through a **FastAPI** REST endpoint.

- **Model accuracy:** 99.57% on 2,099 validation images
- **Framework:** PyTorch (CPU)
- **API:** FastAPI + Uvicorn
- **Dataset:** 13,996 real handwritten digit photos (10 classes, ~1,400 per digit)

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [How It Works](#how-it-works)
3. [CNN Architecture](#cnn-architecture)
4. [Dataset](#dataset)
5. [Setup & Installation](#setup--installation)
6. [Training the Model](#training-the-model)
7. [Running the API Server](#running-the-api-server)
8. [Using the API](#using-the-api)
9. [Results](#results)

---

## Project Structure

```
digit_model/
│
├── handDigitDataset/          ← Real handwritten digit photos
│   ├── 0/                     ← ~1,400 JPG images of digit 0
│   ├── 1/
│   ├── ...
│   └── 9/
│
├── model/
│   └── 0to9digit_model.pth    ← Saved best model weights (99.57% accuracy)
│
├── train_custom.py            ← Trains the CNN on handDigitDataset
├── app.py                     ← FastAPI server — loads model, serves /predict
├── requirements.txt           ← All Python dependencies with exact versions
├── PROJECT_DOCS.md            ← Deep-dive documentation (CNN, backprop, etc.)
└── README.md                  ← This file
```

---

## How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                        TRAINING PIPELINE                        │
│                                                                 │
│  handDigitDataset/          train_custom.py                     │
│  ┌─────────────┐            ┌──────────────────────────────┐   │
│  │ 13,996 JPG  │ ──────────►│ 1. Load & preprocess images  │   │
│  │ photos of   │            │ 2. Split: 85% train/15% val  │   │
│  │ digits 0-9  │            │ 3. Train CNN for 15 epochs   │   │
│  └─────────────┘            │ 4. Save best weights to .pth │   │
│                             └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       INFERENCE PIPELINE                        │
│                                                                 │
│  User uploads image         app.py (FastAPI)                    │
│  ┌─────────────┐            ┌──────────────────────────────┐   │
│  │  Any digit  │ ──────────►│ 1. Validate file is an image │   │
│  │  photo/scan │            │ 2. Grayscale → Resize 64×64  │   │
│  └─────────────┘            │ 3. Normalise pixels          │   │
│                             │ 4. Run through CNN           │   │
│                             │ 5. Softmax → probabilities   │   │
│                             │ 6. Return JSON prediction    │   │
│                             └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## CNN Architecture

```
Input Image [1 × 64 × 64]
       │
       ▼
┌─────────────────────────────────┐
│  BLOCK 1 — Edge Detection       │
│  Conv2d(1→32, 3×3) + BN + ReLU │
│  MaxPool2d(2)  →  [32×32×32]   │
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  BLOCK 2 — Curves & Corners     │
│  Conv2d(32→64, 3×3) + BN + ReLU│
│  MaxPool2d(2)  →  [64×16×16]   │
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  BLOCK 3 — Digit Shape Parts    │
│  Conv2d(64→128,3×3) + BN + ReLU│
│  MaxPool2d(2)  →  [128×8×8]    │
└─────────────────────────────────┘
       │
       ▼ Flatten → 8,192 values
       │
┌─────────────────────────────────┐
│  CLASSIFIER                     │
│  Linear(8192 → 256) + ReLU      │
│  Dropout(0.5)                   │
│  Linear(256 → 10)               │
└─────────────────────────────────┘
       │
       ▼
  10 scores (one per digit 0-9)
  → Softmax → Probabilities
  → argmax  → Predicted Digit
```

**Total parameters:** ~2.2 million learnable weights

---

## Dataset

| Property | Value |
|---|---|
| Source | Real handwritten digit photos (local) |
| Total images | 13,996 |
| Classes | 10 (digits 0–9) |
| Images per class | ~1,380–1,421 |
| Format | JPG, white background, dark ink |
| Input size | Resized to 64×64 grayscale |
| Train split | 11,897 images (85%) |
| Val split | 2,099 images (15%) |

The dataset folder must look like this:

```
handDigitDataset/
├── 0/
│   ├── img_001.jpg
│   ├── img_002.jpg
│   └── ...
├── 1/
│   └── ...
...
└── 9/
    └── ...
```

> **Note:** The `handDigitDataset/` folder is not included in this repo due to size. See [Setup](#setup--installation) below.

---

## Setup & Installation

### Requirements

- Python 3.9 – 3.14
- ~500 MB disk space (for PyTorch CPU)
- No GPU required

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/digit_model.git
cd digit_model
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
```

> The `--index-url` flag is required for the CPU-only PyTorch build. If you have an NVIDIA GPU, install with the standard index instead.

### 4. Add the dataset

Place your handwritten digit photos in the `handDigitDataset/` folder, organised by digit (one subfolder per class named `0` through `9`).

---

## Training the Model

```bash
python train_custom.py
```

**What happens:**
1. Loads all images from `handDigitDataset/`
2. Splits into 85% train / 15% validation
3. Applies data augmentation (random rotation ±15°, random shifts, brightness jitter)
4. Trains the CNN for 15 epochs with Adam optimizer
5. Learning rate halves every 5 epochs (1e-3 → 5e-4 → 2.5e-4)
6. Saves the **best** model weights to `model/0to9digit_model.pth`

**Example output:**

```
Using device: cpu
Total images : 13996
Classes      : ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
Train samples: 11897  |  Val samples: 2099
Epoch [01/15]  Loss: 0.3142  Val Acc: 94.23%
  --> Best model saved  (val_acc=94.23%)
...
Epoch [15/15]  Loss: 0.0198  Val Acc: 99.57%
  --> Best model saved  (val_acc=99.57%)

Training complete. Best Val Accuracy: 99.57%
Model saved to: model/0to9digit_model.pth
```

**Training config (in `train_custom.py`):**

| Setting | Value |
|---|---|
| Image size | 64 × 64 |
| Batch size | 32 |
| Epochs | 15 |
| Learning rate | 0.001 (halved every 5 epochs) |
| Optimizer | Adam |
| Val split | 15% |

---

## Running the API Server

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The server starts at **http://localhost:8000**

- `--host 0.0.0.0` — accessible from other devices on the network
- `--port 8000` — port number (change if needed)
- `--reload` — auto-restarts when you edit `app.py` (dev mode)

**You will see:**

```
INFO:     Loaded model: model/0to9digit_model.pth
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

---

## Using the API

### Web UI (built-in)

Open **http://localhost:8000** in your browser — you get a drag-and-drop upload form that shows the prediction result instantly.

### POST /predict (REST API)

```bash
curl -X POST "http://localhost:8000/predict" \
     -F "file=@your_digit_image.jpg"
```

**Response:**

```json
{
  "digit": 7,
  "digit_name": "Seven",
  "confidence": "99.1%",
  "all_probabilities": {
    "0": "0.01%",
    "1": "0.00%",
    "2": "0.03%",
    "3": "0.02%",
    "4": "0.01%",
    "5": "0.01%",
    "6": "0.00%",
    "7": "99.10%",
    "8": "0.05%",
    "9": "0.77%"
  }
}
```

### Interactive API Docs (auto-generated by FastAPI)

- Swagger UI: **http://localhost:8000/docs**
- ReDoc: **http://localhost:8000/redoc**

---

## Results

| Metric | Value |
|---|---|
| Best validation accuracy | **99.57%** |
| Achieved at epoch | 15 |
| Total training images | 11,897 |
| Total validation images | 2,099 |
| Model file size | ~9 MB |
| Inference time (CPU) | < 50 ms per image |

---

## Tech Stack

| Tool | Version | Purpose |
|---|---|---|
| PyTorch | 2.11.0+cpu | Model training & inference |
| torchvision | 0.26.0+cpu | Image transforms & datasets |
| FastAPI | 0.136.1 | REST API framework |
| Uvicorn | 0.46.0 | ASGI server |
| Pillow | 12.1.1 | Image loading & conversion |
| NumPy | 2.4.3 | Numerical operations |
| python-multipart | 0.0.28 | File upload parsing |

---

## License

MIT
