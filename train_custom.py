# =============================================================================
# train_custom.py
# Trains a Convolutional Neural Network (CNN) on the local handDigitDataset.
# The dataset has real handwritten digit photos organised in folders 0/ to 9/.
# After training, the best model weights are saved to model/0to9digit_model.pth
# =============================================================================

import os                                    # Used to create the model/ folder if it doesn't exist
import torch                                 # Core PyTorch library — handles tensors (multi-dim number arrays) and all math
import torch.nn as nn                        # Neural network building blocks: layers, activations, loss functions
import torch.optim as optim                  # Optimization algorithms: Adam, SGD, learning rate schedulers
from torchvision import datasets, transforms # datasets: auto-loads image folders; transforms: preprocesses images
from torch.utils.data import DataLoader, random_split  # DataLoader: feeds batches; random_split: splits dataset

# =============================================================================
# CONFIGURATION — change these values to tune the training
# =============================================================================

DATASET_DIR = "handDigitDataset"         # Path to the folder containing subfolders 0/ 1/ ... 9/
MODEL_PATH  = "model/0to9digit_model.pth" # Where to save the trained model weights file
IMG_SIZE    = 64                          # Resize every image to 64x64 pixels before feeding to CNN
                                          # (Real photos need more detail than MNIST's 28x28)
BATCH_SIZE  = 32                          # Process 32 images at a time (a "mini-batch")
                                          # Too large = runs out of RAM; Too small = noisy gradients
EPOCHS      = 15                          # Number of complete passes through the entire dataset
                                          # 1 epoch = model has seen every training image once
LR          = 1e-3                        # Learning rate = 0.001 — how big each weight-update step is
                                          # Too high = model overshoots; Too low = learns very slowly
VAL_SPLIT   = 0.15                        # 15% of images are held back for validation (never trained on)
                                          # Used only to measure real-world accuracy honestly
SEED        = 42                          # Random seed for reproducibility — same seed = same train/val split every run

# Check if a GPU (NVIDIA CUDA) is available; if yes use it (10-50x faster), else fall back to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")           # Prints: "Using device: cpu" or "Using device: cuda"

# =============================================================================
# IMAGE TRANSFORMS — preprocessing pipeline applied to every image
# Compose chains multiple operations; each image passes through them in order
# =============================================================================

# --- TRAINING TRANSFORM (includes random augmentations to make model more robust) ---
train_transform = transforms.Compose([

    transforms.Grayscale(),
    # Converts the 3-channel RGB colour image to a single-channel grayscale image.
    # Digits don't need colour information — reduces computation by 3x.
    # Example: [R=200, G=200, B=200] → single value 200

    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    # Scales every image to exactly 64x64 pixels.
    # The CNN input size is fixed — all images MUST be the same size.
    # PyTorch uses bilinear interpolation to resize.

    transforms.RandomRotation(15),
    # DATA AUGMENTATION: randomly rotates the image by a random angle between -15 and +15 degrees.
    # Each training step the same image looks slightly different.
    # Purpose: model learns to recognise tilted handwriting.

    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    # DATA AUGMENTATION: applies a random geometric transformation:
    #   translate=(0.1, 0.1) → randomly shifts the digit up/down/left/right by up to 10% of image size
    #   scale=(0.85, 1.15)   → randomly zooms in (1.15x) or out (0.85x)
    #   degrees=0            → no extra rotation (already handled above)
    # Purpose: digit won't always be perfectly centred in a real photo.

    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    # DATA AUGMENTATION: randomly adjusts brightness and contrast.
    #   brightness=0.3 → multiply brightness by random value in [0.7, 1.3]
    #   contrast=0.3   → adjust contrast by random factor in [0.7, 1.3]
    # Purpose: handles photos taken in different lighting conditions.

    transforms.ToTensor(),
    # Converts PIL image → PyTorch tensor.
    # Also rescales pixel values from 0–255 to 0.0–1.0 (float32).
    # Changes shape from (H, W, C) to (C, H, W) as PyTorch expects channels first.
    # Example: 64x64 grayscale → tensor shape [1, 64, 64]

    transforms.Normalize((0.9,), (0.15,)),
    # Standardises each pixel: new_value = (pixel - mean) / std = (pixel - 0.9) / 0.15
    # Our images have WHITE background (pixel ≈ 1.0) and DARK digit (pixel ≈ 0.0)
    # So the average pixel value across our dataset is approximately 0.9.
    # After normalisation, background pixels → (1.0 - 0.9)/0.15 ≈ +0.67
    #                        digit pixels   → (0.0 - 0.9)/0.15 ≈ -6.0
    # Purpose: centres data around 0 → gradients are more stable → faster training.
])

# --- VALIDATION TRANSFORM (NO random augmentations — must be deterministic for fair measurement) ---
val_transform = transforms.Compose([

    transforms.Grayscale(),          # Same as above: convert to single-channel grayscale

    transforms.Resize((IMG_SIZE, IMG_SIZE)),  # Same as above: resize to 64x64

    transforms.ToTensor(),           # Same as above: PIL → tensor, 0-255 → 0.0-1.0

    transforms.Normalize((0.9,), (0.15,)),
    # Same normalisation as training — CRITICAL: must be identical or predictions will be wrong.
    # The model was trained expecting data in this normalised range.
    # No random jitter/rotation here — validation must be repeatable.
])

# =============================================================================
# DATASET LOADING
# =============================================================================

# ImageFolder scans the directory and automatically assigns labels from folder names:
#   handDigitDataset/0/ → label 0
#   handDigitDataset/1/ → label 1  ... etc.
# Returns a dataset object where each item is (image_tensor, label_integer)
full_dataset = datasets.ImageFolder(root=DATASET_DIR, transform=train_transform)
print(f"Total images : {len(full_dataset)}")  # 13,996
print(f"Classes      : {full_dataset.classes}")  # ['0','1','2',...,'9']

# Calculate split sizes
val_size   = int(len(full_dataset) * VAL_SPLIT)  # 15% of 13996 = 2099 images for validation
train_size = len(full_dataset) - val_size          # 85% = 11897 images for training

# random_split divides the dataset indices randomly (but reproducibly due to SEED)
# Same seed = same images go to train vs val every time you run this script
train_ds, val_ds = random_split(
    full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)  # Fix randomness for reproducibility
)

# IMPORTANT: random_split keeps a reference to the original full_dataset object
# which has train_transform. We need val_ds to use val_transform (no augmentations).
# Solution: create a second dataset object with val_transform and split with the SAME seed.
val_dataset = datasets.ImageFolder(root=DATASET_DIR, transform=val_transform)  # same images, different transform
_, val_ds = random_split(
    val_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)  # SAME seed → exactly the same 2099 images go to val
)
# Now: train_ds uses train_transform (with augmentation)
#      val_ds   uses val_transform   (no augmentation)

# DataLoader wraps the dataset and serves mini-batches during training
train_loader = DataLoader(
    train_ds,               # The training dataset (11,897 images)
    batch_size=BATCH_SIZE,  # Serve 32 images at a time
    shuffle=True,           # Randomise order every epoch — prevents the model memorising image sequence
    num_workers=0           # Use 0 background processes (set >0 on Linux/Mac for faster loading)
)
val_loader = DataLoader(
    val_ds,                 # The validation dataset (2,099 images)
    batch_size=BATCH_SIZE,  # Serve 32 images at a time
    shuffle=False,          # Keep fixed order — order doesn't matter for measuring accuracy
    num_workers=0
)

print(f"Train samples: {train_size}  |  Val samples: {val_size}")  # 11897 | 2099

# =============================================================================
# CNN MODEL ARCHITECTURE
# =============================================================================

class DigitCNN(nn.Module):
    # Inheriting from nn.Module gives this class all PyTorch model functionality:
    #   - automatic parameter tracking (every weight in every layer is registered)
    #   - .to(device) to move to GPU/CPU
    #   - .train() / .eval() mode switching
    #   - .state_dict() to extract weights for saving

    def __init__(self, img_size=64):
        # __init__ is the constructor — called once when we create the model object.
        # It defines all the layers but does NOT process any data yet.
        super().__init__()  # Must call parent class constructor to initialise nn.Module internals

        # ── FEATURE EXTRACTOR ──────────────────────────────────────────────────
        # nn.Sequential chains layers in order — output of one becomes input of next.
        # This section learns WHAT is in the image (edges → curves → digit shapes).
        self.features = nn.Sequential(

            # ─── CONVOLUTIONAL BLOCK 1 ─── learns low-level features (edges, lines) ───

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            # Convolution layer: slides 32 different 3x3 filters across the image.
            #   in_channels=1   → accepts grayscale (1 channel) input
            #   out_channels=32 → produces 32 feature maps (one per filter)
            #   kernel_size=3   → each filter is 3x3 pixels
            #   padding=1       → adds 1 pixel border of zeros so output stays same size as input
            # Spatial size stays: 64x64 → 64x64
            # Tensor shape: [batch, 1, 64, 64] → [batch, 32, 64, 64]
            # Parameters learned: 32 filters × (3×3 weights + 1 bias) = 320 values

            nn.BatchNorm2d(32),
            # Batch Normalisation for 32 feature maps.
            # After convolution, values can explode or vanish (become very large or tiny).
            # BatchNorm normalises across the batch: output = (x - mean) / std
            # Then applies learnable scale (gamma) and shift (beta) per channel.
            # Benefits: faster training, stable gradients, less sensitive to learning rate.
            # During TRAINING: uses the mean/std of the current batch.
            # During INFERENCE: uses running mean/std computed during training.

            nn.ReLU(),
            # Rectified Linear Unit activation function: f(x) = max(0, x)
            # Sets all negative values to zero, keeps positive values unchanged.
            # PURPOSE: introduces non-linearity. Without this, stacking any number of
            # linear layers (conv + linear) would still just be ONE linear transformation.
            # Non-linearity is what allows the network to learn complex patterns.
            # It also causes gradients of negative activations to be 0 (sparse activations).

            nn.MaxPool2d(2),
            # Max Pooling with 2x2 window and stride 2.
            # Divides the feature map into 2x2 non-overlapping regions.
            # Keeps only the MAXIMUM value from each region.
            # Halves both height and width: 64x64 → 32x32
            # Benefits:
            #   1. Reduces computation (smaller tensors in subsequent layers)
            #   2. Translation invariance: if a feature shifts by 1 pixel, max value is preserved
            #   3. Summarises the strongest activation in each local area
            # Tensor shape: [batch, 32, 64, 64] → [batch, 32, 32, 32]

            # ─── CONVOLUTIONAL BLOCK 2 ─── learns mid-level features (curves, corners) ───

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            # Takes the 32 feature maps from Block 1, produces 64 new feature maps.
            # Each of the 64 new filters looks at ALL 32 input maps simultaneously —
            # so it detects combinations of simple features (e.g. curve = two edges).
            # Spatial size stays: 32x32 → 32x32
            # Tensor shape: [batch, 32, 32, 32] → [batch, 64, 32, 32]

            nn.BatchNorm2d(64),  # Normalises 64 feature maps — same purpose as above

            nn.ReLU(),           # Non-linearity — same purpose as above

            nn.MaxPool2d(2),
            # Halves spatial size again: 32x32 → 16x16
            # Tensor shape: [batch, 64, 32, 32] → [batch, 64, 16, 16]

            # ─── CONVOLUTIONAL BLOCK 3 ─── learns high-level features (digit parts, loops) ───

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            # Takes 64 feature maps, produces 128 new feature maps.
            # At this depth, detectors recognise complex shapes:
            #   closed loops (for 0, 6, 8, 9), vertical lines (for 1),
            #   horizontal crossings (for 7), angled strokes (for 4), etc.
            # Spatial size stays: 16x16 → 16x16
            # Tensor shape: [batch, 64, 16, 16] → [batch, 128, 16, 16]

            nn.BatchNorm2d(128), # Normalises 128 feature maps

            nn.ReLU(),           # Non-linearity

            nn.MaxPool2d(2),
            # Halves spatial size: 16x16 → 8x8
            # Tensor shape: [batch, 128, 16, 16] → [batch, 128, 8, 8]
        )

        # Calculate the number of values after flattening the 3D feature maps to 1D:
        # 128 feature maps × 8 pixels wide × 8 pixels tall = 8,192 numbers
        flat = 128 * (img_size // 8) * (img_size // 8)  # img_size=64 → 64//8=8 → 128*8*8 = 8192

        # ── CLASSIFIER ─────────────────────────────────────────────────────────
        # Takes the extracted features and makes the final classification decision.
        self.classifier = nn.Sequential(

            nn.Flatten(),
            # Reshapes the 3D tensor [batch, 128, 8, 8] into 1D [batch, 8192].
            # Fully connected layers require 1D input — they cannot process spatial maps.
            # No parameters, no learning — purely a reshape operation.

            nn.Linear(flat, 256),
            # Fully connected (dense) layer: 8192 inputs → 256 outputs.
            # Every input neuron is connected to every output neuron with a learned weight.
            # Parameters: 8192 × 256 weights + 256 biases = 2,097,408 values!
            # This is where the model combines all the detected features into a verdict.

            nn.ReLU(),           # Non-linearity between fully connected layers

            nn.Dropout(0.5),
            # REGULARISATION: during each training forward pass,
            # randomly sets 50% of the 256 neurons to ZERO.
            # A different random 50% is zeroed each batch.
            # Forces the network to learn REDUNDANT representations —
            # no single neuron can be relied upon → model generalises better.
            # During inference (model.eval()): Dropout is automatically DISABLED,
            # all 256 neurons are active, but their values are scaled by 0.5
            # to compensate for the 2x more active neurons.

            nn.Linear(256, 10),
            # Final output layer: 256 inputs → 10 outputs.
            # One output neuron per digit class (0 through 9).
            # Produces RAW SCORES called "logits" — not probabilities yet.
            # The digit with the highest logit is the model's prediction.
            # Softmax (in the loss function) converts these to probabilities during training.
        )

    def forward(self, x):
        # forward() defines the DATA FLOW — how input tensor x moves through the network.
        # Called automatically when you do: outputs = model(images)
        # x enters as shape [batch_size, 1, 64, 64]
        # After self.features(x): shape [batch_size, 128, 8, 8]
        # After self.classifier(...): shape [batch_size, 10] (10 scores per image)
        return self.classifier(self.features(x))


# Create the model — passes img_size so it can calculate the correct flat size
model = DigitCNN(img_size=IMG_SIZE).to(device)  # .to(device) moves all tensors to CPU or GPU
print(model)  # Prints a summary of the model architecture with all layers

# =============================================================================
# LOSS FUNCTION, OPTIMIZER, LEARNING RATE SCHEDULER
# =============================================================================

criterion = nn.CrossEntropyLoss()
# Loss function = measures HOW WRONG the model's predictions are.
# CrossEntropyLoss internally:
#   1. Applies Softmax to convert raw logit scores to probabilities (all sum to 1)
#   2. Computes: loss = -log(probability assigned to the CORRECT class)
#   If correct class has probability 0.95 → loss = -log(0.95) = 0.05  (good!)
#   If correct class has probability 0.05 → loss = -log(0.05) = 3.0   (bad!)
# Goal of training: minimise this loss number.

optimizer = optim.Adam(model.parameters(), lr=LR)
# Adam (Adaptive Moment Estimation) optimizer.
# model.parameters() passes ALL learnable weights and biases to the optimizer.
# Adam is smarter than basic gradient descent:
#   - Keeps a running average of past gradients (momentum — keeps moving in the right direction)
#   - Keeps a running average of squared gradients (adapts step size per parameter)
#   - Parameters that rarely update get LARGER steps; frequent ones get SMALLER steps
# lr=0.001 is the base learning rate — Adam adjusts per parameter on top of this.

scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
# Learning rate scheduler — automatically reduces the learning rate during training:
#   step_size=5 → every 5 epochs, reduce the learning rate
#   gamma=0.5   → multiply learning rate by 0.5 (halve it)
# Schedule:
#   Epochs  1-5 : LR = 0.001    (large steps — explore quickly)
#   Epochs  6-10: LR = 0.0005   (medium steps — refine)
#   Epochs 11-15: LR = 0.00025  (small steps  — fine-tune)
# Rationale: early training needs big steps to find the right region;
#            later training needs small steps to settle into the best values.

best_val_acc = 0.0  # Track the highest validation accuracy seen so far (to save the best model)

# =============================================================================
# MAIN TRAINING LOOP — runs for EPOCHS=15 complete passes through the data
# =============================================================================

for epoch in range(1, EPOCHS + 1):  # epoch goes 1, 2, 3, ..., 15

    # ── TRAINING PHASE ────────────────────────────────────────────────────────

    model.train()
    # Switches model to TRAINING MODE.
    # This activates:
    #   - Dropout: randomly zeros 50% of neurons each forward pass
    #   - BatchNorm: uses statistics from the current batch
    # Must be called before the training loop (in case we accidentally left it in eval mode).

    running_loss = 0.0  # Accumulates total loss across all batches in this epoch

    for images, labels in train_loader:
        # DataLoader yields one mini-batch at a time:
        #   images: tensor of shape [32, 1, 64, 64] — 32 preprocessed images
        #   labels: tensor of shape [32]            — 32 correct digit labels (integers 0-9)

        images, labels = images.to(device), labels.to(device)
        # Move data to the same device as the model (CPU or GPU).
        # Data and model MUST be on the same device or PyTorch throws an error.

        optimizer.zero_grad()
        # CRITICAL: clear gradients from the PREVIOUS batch.
        # PyTorch ACCUMULATES gradients by default — if you don't zero them,
        # gradients from the last batch would ADD to gradients from this batch → wrong updates.

        outputs = model(images)
        # FORWARD PASS: feed the 32 images through the entire network.
        # Internally calls model.forward(images).
        # Result: tensor of shape [32, 10] — 10 raw scores per image.
        # Example for one image: [-1.2, 0.3, 0.1, 8.9, -0.5, 0.2, -1.1, 0.4, 0.3, 0.1]
        #                          0     1    2    3     4    5     6    7    8    9
        # The model thinks class 3 is most likely.

        loss = criterion(outputs, labels)
        # LOSS CALCULATION: compare the 32 predicted score vectors with the 32 true labels.
        # CrossEntropyLoss applies Softmax then -log on the correct class score.
        # Returns a SINGLE scalar number — the average loss across the 32 images.
        # Example: loss = 0.34 (meaning the model is moderately wrong on average)

        loss.backward()
        # BACKPROPAGATION: PyTorch automatically computes the gradient of the loss
        # with respect to EVERY single weight and bias in the entire network.
        # Uses the chain rule of calculus, working backwards from output to input.
        # Gradient = "if I increase this weight slightly, does the loss go up or down?"
        # After this call, every parameter has a .grad attribute with its gradient.

        optimizer.step()
        # WEIGHT UPDATE: Adam uses the computed gradients to update every parameter:
        #   new_weight = old_weight - learning_rate * gradient
        # If gradient is positive (weight increase → more loss): weight decreases.
        # If gradient is negative (weight increase → less loss): weight increases.
        # This is the actual "learning" step — the model gets slightly better.

        running_loss += loss.item()
        # .item() extracts the scalar loss value from the tensor as a Python float.
        # Accumulate to compute the epoch average later.

    avg_loss = running_loss / len(train_loader)
    # Average loss across all batches in this epoch.
    # len(train_loader) = number of batches = ceil(11897 / 32) = 372 batches.

    # ── VALIDATION PHASE ──────────────────────────────────────────────────────

    model.eval()
    # Switches model to EVALUATION/INFERENCE MODE.
    # This DEACTIVATES:
    #   - Dropout: all neurons are active (no random zeroing)
    #   - BatchNorm: uses running mean/std collected during training (not batch stats)
    # Ensures deterministic, consistent predictions during validation.

    correct = total = 0  # Counters: number of correct predictions, total images seen

    with torch.no_grad():
        # DISABLES gradient computation entirely.
        # During validation we are only MEASURING accuracy — not learning.
        # No need to compute gradients → saves memory and speeds up inference by ~2x.
        # Also prevents accidental weight updates.

        for images, labels in val_loader:
            # Iterates through validation batches (2,099 images total / 32 = 66 batches)

            images, labels = images.to(device), labels.to(device)
            # Move validation batch to device

            outputs = model(images)
            # Forward pass through the model — same as training but no gradient tracking.
            # Shape: [32, 10] — 10 scores per image.

            _, predicted = torch.max(outputs, 1)
            # torch.max(tensor, dim=1) finds the maximum value along dimension 1 (class dimension).
            # Returns (max_values, max_indices). We discard values (_) and keep indices.
            # predicted: tensor of shape [32] — the class index (0-9) with highest score.
            # Example: outputs[0] = [-1.2, 0.3, 0.1, 8.9, ...] → predicted[0] = 3

            total   += labels.size(0)
            # labels.size(0) = batch size (32, or less for the last batch).
            # Add to total count of images processed.

            correct += (predicted == labels).sum().item()
            # (predicted == labels): boolean tensor [True, False, True, ...]
            # .sum(): count of True values = number of correct predictions in this batch
            # .item(): convert tensor to Python int
            # Accumulate total correct predictions.

    val_acc = 100 * correct / total
    # Overall validation accuracy as a percentage.
    # Example: 2089 correct out of 2099 → 99.52%

    scheduler.step()
    # Tell the learning rate scheduler that one epoch has completed.
    # Every 5 calls, it halves the learning rate in the optimizer.

    print(f"Epoch [{epoch:02d}/{EPOCHS}]  Loss: {avg_loss:.4f}  Val Acc: {val_acc:.2f}%")
    # Print training progress:
    #   {epoch:02d} → zero-padded 2-digit number (01, 02, ..., 15)
    #   {avg_loss:.4f} → training loss to 4 decimal places
    #   {val_acc:.2f}% → validation accuracy to 2 decimal places

    # ── SAVE BEST MODEL ───────────────────────────────────────────────────────
    if val_acc > best_val_acc:
        # Only save if this epoch's validation accuracy is BETTER than all previous epochs.
        # Prevents saving a worse model if accuracy fluctuates at the end.
        best_val_acc = val_acc  # Update the best accuracy record

        os.makedirs("model", exist_ok=True)
        # Create the model/ directory if it doesn't exist.
        # exist_ok=True: don't raise an error if it already exists.

        torch.save(model.state_dict(), MODEL_PATH)
        # SAVE THE MODEL WEIGHTS TO DISK as a .pth file.
        # model.state_dict() returns a Python dict of all learnable parameters:
        #   {'features.0.weight': tensor(...), 'features.0.bias': tensor(...), ...}
        # torch.save() serialises this dict to a binary file using Python's pickle.
        # The file contains ONLY the weights — not the model architecture.
        # To reload: you must first create a DigitCNN() object, then call load_state_dict().

        print(f"  --> Best model saved  (val_acc={val_acc:.2f}%)")

print(f"\nTraining complete. Best Val Accuracy: {best_val_acc:.2f}%")
print(f"Model saved to: {MODEL_PATH}")  # model/0to9digit_model.pth
