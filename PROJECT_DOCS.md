# Handwritten Digit Recognition — Complete Project Documentation

## Table of Contents
1. [What Is This Project?](#1-what-is-this-project)
2. [What Is MNIST?](#2-what-is-mnist)
3. [Machine Learning vs Deep Learning](#3-machine-learning-vs-deep-learning)
4. [What Is a CNN?](#4-what-is-a-cnn)
5. [How Our CNN Is Built — Layer by Layer](#5-how-our-cnn-is-built--layer-by-layer)
6. [How the Machine Learns](#6-how-the-machine-learns)
7. [Our Dataset — handDigitDataset](#7-our-dataset--handdigitdataset)
8. [Training Pipeline — Step by Step](#8-training-pipeline--step-by-step)
9. [The FastAPI Endpoint](#9-the-fastapi-endpoint)
10. [Results](#10-results)
11. [Project File Structure](#11-project-file-structure)

---

## 1. What Is This Project?

This project builds a **Handwritten Digit Recognizer** from scratch using Deep Learning.

- A **Convolutional Neural Network (CNN)** is trained on real handwritten digit photos (0–9).
- The trained model is served through a **FastAPI web endpoint**.
- You upload any photo of a handwritten digit, and the server tells you which digit it is (0–9) along with a confidence percentage.

**Example:**
```
Upload → photo of "7"
Response → { "digit": 7, "digit_name": "Seven", "confidence": "99.1%" }
```

---

## 2. What Is MNIST?

**MNIST** stands for **Modified National Institute of Standards and Technology** database.

It is the most famous dataset in machine learning for digit recognition. Created in 1998 by Yann LeCun, it contains:

| Property | Value |
|----------|-------|
| Training images | 60,000 |
| Test images | 10,000 |
| Image size | 28 × 28 pixels |
| Image type | Grayscale (black background, white digit) |
| Classes | 10 (digits 0 through 9) |
| Source | US Census Bureau employees + high school students |

MNIST became the "Hello World" of machine learning. Almost every deep learning framework uses it as a beginner benchmark. A model that scores above 99% on MNIST is considered excellent.

**Why MNIST matters:**
- It is simple enough to train on a laptop in minutes.
- It is complex enough to require real pattern recognition.
- It is the standard used to compare algorithms.

**MNIST vs Our Dataset:**

| | MNIST | Our handDigitDataset |
|---|---|---|
| Images | 70,000 | 13,996 |
| Format | White digit on black background | Dark digit on white background (real photos) |
| Size | 28 × 28 px | Various sizes (resized to 64 × 64) |
| Source | Scanned forms | Real camera photos |
| Difficulty | Easy (clean, consistent) | Harder (lighting, angle, blur variation) |

We first trained on MNIST to verify everything works, then trained our final model exclusively on the real handwritten photos in `handDigitDataset/`.

---

## 3. Machine Learning vs Deep Learning

### What Is Artificial Intelligence (AI)?
AI is the broad concept of machines performing tasks that normally require human intelligence — recognising images, understanding speech, making decisions.

### What Is Machine Learning (ML)?
Machine Learning is a **subset of AI** where instead of programming rules manually, the machine **learns rules from data**.

**Traditional Programming:**
```
Rules + Data → Output
```
You write: "if pixel pattern looks like a circle, it's a 0"

**Machine Learning:**
```
Data + Output → Rules (learned automatically)
```
You show thousands of images labelled "0", "1", etc. and the machine figures out the rules itself.

### What Is Deep Learning (DL)?
Deep Learning is a **subset of Machine Learning** that uses **neural networks with many layers** (hence "deep"). It is the most powerful branch of ML for images, audio, and text.

```
AI
└── Machine Learning
    └── Deep Learning  ← what we are using
        └── CNN (Convolutional Neural Networks)  ← our specific type
```

### Is Our Project Machine Learning or Deep Learning?

**Both — but specifically Deep Learning.**

We use a CNN which is a deep learning model. It has multiple layers (3 convolutional blocks + 2 fully connected layers). The model learns by itself from 13,996 photos — we never manually write rules like "sevens have a horizontal line at the top".

| Feature | Our Project |
|---------|------------|
| Type | Deep Learning (CNN) |
| Sub-type | Supervised Learning (we provide labels) |
| Framework | PyTorch |
| Final accuracy | 99.57% |

---

## 4. What Is a CNN?

A **Convolutional Neural Network (CNN)** is a type of deep neural network designed specifically for **processing grid-like data** such as images.

### Why Not Just Use a Regular Neural Network?

A regular (fully connected) network treats every pixel as an independent input. For a 64×64 image, that's 4,096 inputs. The first layer alone would have millions of weights. More importantly, it has no concept of **spatial relationships** — it doesn't know that pixels near each other are related.

A CNN solves this by:
1. Using **filters** that slide across the image and detect local patterns (edges, curves, corners).
2. **Sharing weights** — the same filter is applied everywhere on the image, drastically reducing parameters.
3. Using **pooling** to make detection robust to small shifts in position.

### The Key Idea — Filters (Kernels)

A filter is a small grid of numbers (e.g. 3×3) that slides across the image and computes a dot product at each position. This is the **convolution** operation.

Example — an edge-detecting filter:
```
-1  0  1
-2  0  2
-1  0  1
```
When this slides over an image, it produces high values where there is a vertical edge and low values elsewhere. The CNN **learns** what filter values work best — we don't design them manually.

### Hierarchical Feature Learning

This is the most powerful concept in CNNs:

```
Layer 1 → detects simple patterns:  edges, colour gradients, dots
Layer 2 → detects combinations:     curves, corners, circles
Layer 3 → detects complex shapes:   loops (0,6,8,9), lines (1), angles (7)
Final   → combines everything:      "this is a 7"
```

Just like a human child first learns to see edges, then shapes, then objects — the CNN builds up understanding layer by layer.

---

## 5. How Our CNN Is Built — Layer by Layer

```
Input Image: [1 channel, 64×64 pixels]
       ↓
┌─────────────────────────────────────┐
│  BLOCK 1 — Feature Extraction       │
│  Conv2d(1→32, 3×3)                  │  32 edge detectors scan the image
│  BatchNorm → ReLU                   │  Stabilise + add non-linearity
│  MaxPool(2×2)    64×64 → 32×32      │  Shrink by half, keep strongest features
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  BLOCK 2 — Pattern Detection        │
│  Conv2d(32→64, 3×3)                 │  64 curve/shape detectors
│  BatchNorm → ReLU                   │
│  MaxPool(2×2)    32×32 → 16×16      │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│  BLOCK 3 — High-Level Features      │
│  Conv2d(64→128, 3×3)                │  128 complex shape detectors
│  BatchNorm → ReLU                   │
│  MaxPool(2×2)    16×16 → 8×8        │
└─────────────────────────────────────┘
       ↓
  Flatten: 128 × 8 × 8 = 8,192 numbers
       ↓
┌─────────────────────────────────────┐
│  CLASSIFIER — Make a Decision       │
│  Linear(8192 → 256)                 │  Combine all features
│  ReLU → Dropout(50%)               │  Non-linearity + prevent overfitting
│  Linear(256 → 10)                   │  One score per digit class
└─────────────────────────────────────┘
       ↓
Output: 10 scores → pick the highest → "This is digit 7"
```

### Key Components Explained

**Conv2d** — The convolution layer. Slides filters over the image to detect features.
- `Conv2d(1, 32, kernel_size=3, padding=1)` means: take 1-channel input, produce 32 feature maps, use 3×3 filters, pad edges so size stays the same.

**BatchNorm2d** — Batch Normalisation. After each conv layer, the values can become very large or very small, which makes training unstable. BatchNorm normalises them to have mean≈0 and std≈1. Result: faster training, less sensitive to learning rate.

**ReLU** — Rectified Linear Unit. The activation function: `f(x) = max(0, x)`. Sets all negative values to zero. Without this, stacking layers would just be one giant linear equation — it would not be able to learn complex patterns. Non-linearity is what gives neural networks their power.

**MaxPool2d(2)** — Takes every 2×2 region and keeps only the maximum value. Halves the image size. Benefits:
  - Reduces computation (smaller tensors)
  - Provides translation invariance — if a feature shifts by 1 pixel, the pooled output is the same

**Flatten** — Converts the 3D feature maps (128 × 8 × 8) into a 1D vector (8,192 numbers) so the fully connected layers can process them.

**Linear (Fully Connected)** — Every input connects to every output with a learned weight. This is where the model combines all the detected features to make a final classification decision.

**Dropout(0.5)** — During training, randomly disables 50% of neurons in each forward pass. This forces the network to learn redundant representations — no single neuron can be relied upon. The result is a model that **generalises** better to new images it hasn't seen.

---

## 6. How the Machine Learns

The learning process is called **Supervised Learning with Gradient Descent**.

### Step 1 — Forward Pass
An image of digit "3" enters the network. It passes through all layers and produces 10 scores:
```
[0.1, 0.0, 0.2, 8.9, 0.1, 0.3, 0.0, 0.1, 0.2, 0.1]
  0    1    2    3    4    5    6    7    8    9
```
The model correctly gives the highest score to class 3.

### Step 2 — Loss Calculation
The **Loss Function (Cross Entropy Loss)** measures how wrong the model is. It:
1. Converts raw scores to probabilities using **Softmax**: all values become 0–1 and sum to 1.
2. Looks at the probability assigned to the correct class.
3. Computes: Loss = −log(probability of correct class)

If correct class probability = 0.95 → Loss = −log(0.95) = 0.05 (low — model was right)
If correct class probability = 0.05 → Loss = −log(0.05) = 3.0  (high — model was very wrong)

### Step 3 — Backpropagation
This is the core learning algorithm. Using the **chain rule of calculus**, PyTorch automatically computes the **gradient** of the loss with respect to every single weight in the network.

The gradient answers: "If I increase this weight by a tiny amount, how much does the loss increase or decrease?"

This is done in one backward pass through the entire network — from output layer back to input layer — hence "back-propagation".

### Step 4 — Weight Update (Adam Optimizer)
The **Adam optimizer** uses the gradients to update every weight:

```
new_weight = old_weight - learning_rate × gradient
```

If the gradient is positive (increasing this weight increases loss), subtract → weight gets smaller.
If the gradient is negative (increasing this weight decreases loss), subtract negative → weight gets bigger.

**Adam** is smarter than basic gradient descent. It keeps track of:
- The average of recent gradients (momentum — keeps moving in the right direction)
- The average of recent squared gradients (adapts learning rate per parameter — larger updates for rarely-updated weights)

### Step 5 — Repeat

This cycle (forward → loss → backward → update) repeats:
- **371 times per epoch** (11,897 images ÷ 32 batch size)
- **15 epochs** total
- **= 5,565 weight update steps** in total

Each step makes the model slightly better at recognising digits.

### Learning Rate Schedule

```
Epochs 1–5  : LR = 0.001   (large steps — explore quickly)
Epochs 6–10 : LR = 0.0005  (medium steps — refine)
Epochs 11–15: LR = 0.00025 (small steps — fine-tune)
```

Like learning to write — first you make big strokes to get the general shape, then small precise movements to perfect it.

### Data Augmentation — Learning From Variation

During training, each image is randomly modified before being fed to the model:
- **Rotated** up to ±15 degrees → model learns tilted digits
- **Shifted** up to 10% in any direction → model learns off-centre digits
- **Scaled** between 85%–115% → model learns big and small digits
- **Brightness/contrast varied** → model learns digits in different lighting

This means the model sees a different version of each image on every epoch. It effectively gives the model more diverse training data without needing more photos.

### Overfitting vs Generalisation

**Overfitting** is when a model memorises the training data instead of learning general rules. It would score 100% on training images but fail on new images it hasn't seen.

We prevent overfitting with:
1. **Dropout** — randomly disables neurons, prevents co-dependency
2. **Data Augmentation** — every image looks different each epoch
3. **Validation set** — 15% of images (2,099) are never used for training, only for measuring real-world accuracy
4. **Save best model** — we save the model at its best validation accuracy, not the final epoch

---

## 7. Our Dataset — handDigitDataset

```
handDigitDataset/
├── 0/   (1,398 images)
├── 1/   (1,412 images)
├── 2/   (1,380 images)
├── 3/   (1,402 images)
├── 4/   (1,406 images)
├── 5/   (1,395 images)
├── 6/   (1,388 images)
├── 7/   (1,421 images)
├── 8/   (1,388 images)
└── 9/   (1,406 images)
    Total: 13,996 images
```

- **Format:** Real JPG photos of handwritten digits
- **Background:** White paper / white background
- **Digit colour:** Dark ink
- **Split:** 85% training (11,897) / 15% validation (2,099)
- **`ImageFolder`** automatically reads folder names as class labels — folder `7/` = label 7.

---

## 8. Training Pipeline — Step by Step

```
handDigitDataset/
       │
       ▼
ImageFolder reads all 13,996 images + assigns labels (folder name)
       │
       ▼
random_split(seed=42) → 11,897 train / 2,099 validation
       │
       ▼
Transforms applied to each image:
  Train:  Grayscale → Resize(64×64) → RandomRotation → RandomAffine
          → ColorJitter → ToTensor → Normalize(0.9, 0.15)
  Val:    Grayscale → Resize(64×64) → ToTensor → Normalize(0.9, 0.15)
       │
       ▼
DataLoader serves batches of 32 images
       │
       ▼
For each of 15 epochs:
  ┌─ Train phase ──────────────────────────────────────────────────┐
  │  For each batch of 32 images:                                  │
  │    1. Forward pass through DigitCNN                            │
  │    2. CrossEntropyLoss computes error                          │
  │    3. loss.backward() computes gradients                       │
  │    4. Adam optimizer updates all weights                       │
  └────────────────────────────────────────────────────────────────┘
  ┌─ Validation phase ─────────────────────────────────────────────┐
  │  For each batch (no gradient, no learning):                    │
  │    1. Forward pass through DigitCNN                            │
  │    2. Count correct predictions                                │
  │    3. Compute val_acc %                                        │
  └────────────────────────────────────────────────────────────────┘
  ┌─ Save if best ──────────────────────────────────────────────────┐
  │  if val_acc > best_val_acc: save model/0to9digit_model.pth     │
  └─────────────────────────────────────────────────────────────────┘
  ┌─ LR scheduler step ────────────────────────────────────────────┐
  │  Every 5 epochs: learning_rate × 0.5                           │
  └─────────────────────────────────────────────────────────────────┘
```

---

## 9. The FastAPI Endpoint

FastAPI is a modern Python web framework. It creates an HTTP server that accepts image uploads and returns predictions.

### How a Prediction Request Works

```
User uploads image (POST /predict)
          │
          ▼
FastAPI receives the file bytes
          │
          ▼
PIL (Pillow) opens the image → converts to RGB
          │
          ▼
Preprocessing:
  Grayscale → Resize(64×64) → ToTensor → Normalize(0.9, 0.15)
          │
          ▼
tensor.unsqueeze(0) → adds batch dimension: [1, 1, 64, 64]
          │
          ▼
model(tensor) → 10 raw scores (logits)
          │
          ▼
torch.softmax → convert to probabilities (sum = 1.0)
          │
          ▼
torch.argmax → pick digit with highest probability
          │
          ▼
Return JSON: { digit, digit_name, confidence, all_probabilities }
```

### Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/` | Browser upload form with image preview |
| POST | `/predict` | Upload image → get digit prediction |
| GET | `/docs` | Interactive Swagger API documentation |

### Example Response
```json
{
  "digit": 7,
  "digit_name": "Seven",
  "confidence": "99.1%",
  "all_probabilities": {
    "0": "0.00%", "1": "0.01%", "2": "0.00%",
    "3": "0.00%", "4": "0.00%", "5": "0.00%",
    "6": "0.00%", "7": "99.10%", "8": "0.50%", "9": "0.39%"
  }
}
```

---

## 10. Results

| Epoch | Val Accuracy |
|-------|-------------|
| 1 | 93.71% |
| 2 | 95.71% |
| 3 | 98.00% |
| 4 | 98.95% |
| 6 | 99.38% |
| 12 | 99.43% |
| 13 | 99.52% |
| **15** | **99.57%** ← saved |

The model achieves **99.57% validation accuracy** — meaning for every 1,000 digit photos it has never seen before, it correctly identifies 995–996 of them.

---

## 11. Project File Structure

```
digit_model/
│
├── handDigitDataset/          ← Your real handwritten digit photos
│   ├── 0/  (1,398 images)
│   ├── 1/  ...
│   └── 9/  (1,406 images)
│
├── model/
│   ├── digit_cnn.pth          ← Model trained on MNIST (99.22% acc)
│   └── 0to9digit_model.pth    ← Model trained on YOUR dataset (99.57% acc)
│
├── data/                      ← MNIST dataset (auto-downloaded)
│
├── train.py                   ← Trains CNN on MNIST dataset
├── train_custom.py            ← Trains CNN on handDigitDataset ← MAIN
├── app.py                     ← FastAPI server (loads 0to9digit_model)
├── requirements.txt           ← All dependencies with versions
└── PROJECT_DOCS.md            ← This file
```

### How to Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
```

**2. Train the model (already done — skip if model exists):**
```bash
python train_custom.py
```

**3. Start the API server:**
```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

**4. Open in browser:**
```
http://localhost:8000
```

---

## Summary

| Concept | What We Used |
|---------|-------------|
| Type of AI | Deep Learning |
| Type of Learning | Supervised Learning |
| Model Type | Convolutional Neural Network (CNN) |
| Framework | PyTorch |
| Dataset | Custom handDigitDataset (13,996 real photos) |
| Training images | 11,897 |
| Validation images | 2,099 |
| Image size | 64 × 64 grayscale |
| Epochs | 15 |
| Best accuracy | **99.57%** |
| API Framework | FastAPI + Uvicorn |
| Model file | `model/0to9digit_model.pth` |
