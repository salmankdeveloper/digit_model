# =============================================================================
# app.py — FastAPI Digit Recognition Server
# Loads the trained 0to9digit_model.pth and serves predictions via HTTP.
# Run with:  python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
# =============================================================================

import io                          # Python built-in: in-memory binary stream — lets us treat bytes as a file
import torch                       # PyTorch core — tensor operations and model loading
import torch.nn as nn              # Neural network layers (needed to rebuild the model architecture)
from torchvision import transforms # Image preprocessing pipeline (must match training)
from PIL import Image              # Pillow: open and convert uploaded image files
from fastapi import FastAPI, File, UploadFile, HTTPException  # FastAPI web framework components
from fastapi.responses import HTMLResponse  # Lets us return raw HTML from an endpoint

# =============================================================================
# MODEL ARCHITECTURE — must be IDENTICAL to train_custom.py
# We rebuild the architecture here so we can load the saved weights into it.
# If even one layer is different, load_state_dict() will throw a shape mismatch error.
# =============================================================================

IMG_SIZE = 64  # Must match IMG_SIZE in train_custom.py — the input size the model was trained on

class DigitCNN(nn.Module):
    # Exact same class as in train_custom.py.
    # PyTorch does NOT save the architecture in the .pth file —
    # only the weights (numbers). So we must define the structure here.

    def __init__(self, img_size=64):
        super().__init__()  # Initialise nn.Module parent class

        self.features = nn.Sequential(
            # BLOCK 1: detects edges and simple lines (64x64 → 32x32)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 32 filters scan the grayscale image
            nn.BatchNorm2d(32),                           # Normalise feature map values for stability
            nn.ReLU(),                                    # Zero out negatives (add non-linearity)
            nn.MaxPool2d(2),                              # Halve spatial size: 64→32

            # BLOCK 2: detects curves and corners (32x32 → 16x16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 64 filters look at combinations of Block 1 features
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 32→16

            # BLOCK 3: detects high-level shapes like loops and lines (16x16 → 8x8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),# 128 filters detect complex digit components
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 16→8
        )

        flat = 128 * (img_size // 8) * (img_size // 8)   # 128 * 8 * 8 = 8192 — size after flattening
        self.classifier = nn.Sequential(
            nn.Flatten(),         # [batch, 128, 8, 8] → [batch, 8192]
            nn.Linear(flat, 256), # Fully connected: 8192 inputs → 256 neurons (learns feature combinations)
            nn.ReLU(),            # Non-linearity between dense layers
            nn.Dropout(0.5),      # Drop 50% of neurons during training (disabled at inference)
            nn.Linear(256, 10),   # Final layer: 256 → 10 scores, one per digit class 0-9
        )

    def forward(self, x):
        # Data flow: input tensor → feature extraction → classification → 10 scores
        return self.classifier(self.features(x))


# =============================================================================
# LOAD THE TRAINED MODEL FROM DISK
# =============================================================================

device = torch.device("cpu")
# Always use CPU for inference in this server — no GPU needed for single-image prediction.
# If you have a GPU, change to: torch.device("cuda")

model = DigitCNN(img_size=IMG_SIZE).to(device)
# Step 1: Create an EMPTY model with the correct architecture.
# All weights are randomly initialised at this point — it can't predict anything yet.
# .to(device) moves all tensors to CPU.

model.load_state_dict(
    torch.load("model/0to9digit_model.pth", map_location=device, weights_only=True)
)
# Step 2: Load the SAVED WEIGHTS from the .pth file and inject them into the empty model.
#
# torch.load("model/0to9digit_model.pth", ...):
#   Reads the binary .pth file from disk and deserialises it into a Python dict:
#   { 'features.0.weight': tensor([...]), 'features.0.bias': tensor([...]), ... }
#
# map_location=device:
#   If the model was trained on GPU but we're running on CPU, this remaps tensors
#   from 'cuda' to 'cpu' automatically. Without this it would crash on CPU-only machines.
#
# weights_only=True:
#   Security flag — only loads tensor data, refuses to execute arbitrary Python code.
#   The .pth format uses pickle which CAN run malicious code if weights_only=False.
#
# .load_state_dict(...):
#   Copies each saved weight tensor into the corresponding layer of our model.
#   After this call, the model has the exact weights from the best training epoch.

model.eval()
# Switch to INFERENCE MODE:
#   - Dropout is DISABLED (all 256 neurons are active)
#   - BatchNorm uses the running statistics computed during training
# This ensures consistent, deterministic predictions every time.
print("Loaded model: model/0to9digit_model.pth")  # Confirms successful loading at server start

# =============================================================================
# IMAGE PREPROCESSING PIPELINE
# MUST match val_transform in train_custom.py exactly — same operations, same values.
# If preprocessing differs from training, predictions will be wrong.
# =============================================================================

preprocess = transforms.Compose([
    transforms.Grayscale(),
    # Convert uploaded RGB image to grayscale (1 channel).
    # Model was trained on grayscale — it expects 1 channel input, not 3.

    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    # Resize to exactly 64x64 — the fixed input size the model requires.
    # User can upload any resolution; this normalises it.

    transforms.ToTensor(),
    # Convert PIL Image to PyTorch tensor.
    # Pixel values: 0-255 (int) → 0.0-1.0 (float)
    # Shape: (H, W) → (1, H, W)  [adds channel dimension]

    transforms.Normalize((0.9,), (0.15,)),
    # Apply same normalisation used during training:
    #   new_pixel = (pixel - 0.9) / 0.15
    # Our dataset images: white background (pixel≈1.0), dark digit (pixel≈0.0)
    # This matches what the model "expects" to see.
])

DIGIT_NAMES = {
    # Maps integer class index → human-readable name for the API response
    0: "Zero", 1: "One",   2: "Two",   3: "Three", 4: "Four",
    5: "Five", 6: "Six",   7: "Seven", 8: "Eight", 9: "Nine",
}

# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

app = FastAPI(
    # Creates the FastAPI application instance.
    # FastAPI is an ASGI (Asynchronous Server Gateway Interface) web framework.
    # It automatically generates OpenAPI docs, validates inputs, and handles async requests.
    title="Digit Recognizer — 0to9digit_model",
    description="Upload a handwritten digit image (0-9) — trained on your own handDigitDataset.",
)


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
      <title>Digit Recognizer</title>
      <style>
        body { font-family: Arial, sans-serif; max-width: 520px; margin: 60px auto; padding: 0 20px; }
        h1   { color: #333; }
        input[type=file] { margin: 10px 0; display:block; }
        button { background:#4CAF50; color:white; padding:10px 22px; border:none; cursor:pointer; border-radius:4px; font-size:1em; }
        button:hover { background:#45a049; }
        #result { margin-top:24px; font-size:1.5em; font-weight:bold; color:#1a1a2e; }
        #probs  { margin-top:10px; font-size:.85em; color:#555; }
        #preview { margin-top:12px; max-width:200px; border:1px solid #ccc; border-radius:4px; display:none; }
      </style>
    </head>
    <body>
      <h1>Handwritten Digit Recognizer</h1>
      <p>Model trained on <strong>your handDigitDataset</strong> (0-9).<br>
         Upload a digit photo and it will tell you what it is.</p>
      <form id="uploadForm">
        <input type="file" id="fileInput" accept="image/*" required>
        <img id="preview" alt="preview"/>
        <br>
        <button type="submit">Predict Digit</button>
      </form>
      <div id="result"></div>
      <div id="probs"></div>
      <script>
        document.getElementById('fileInput').addEventListener('change', e => {
          const file = e.target.files[0];
          if (!file) return;
          const reader = new FileReader();
          reader.onload = ev => {
            const img = document.getElementById('preview');
            img.src = ev.target.result;
            img.style.display = 'block';
          };
          reader.readAsDataURL(file);
        });
        document.getElementById('uploadForm').addEventListener('submit', async (e) => {
          e.preventDefault();
          const file = document.getElementById('fileInput').files[0];
          if (!file) return;
          document.getElementById('result').innerText = 'Predicting...';
          document.getElementById('probs').innerText  = '';
          const fd = new FormData();
          fd.append('file', file);
          const res  = await fetch('/predict', { method: 'POST', body: fd });
          const data = await res.json();
          if (res.ok) {
            document.getElementById('result').innerText =
              `Predicted: ${data.digit} — ${data.digit_name}  (${data.confidence})`;
            const rows = Object.entries(data.all_probabilities)
              .map(([k,v]) => `<b>${k}</b>: ${v}`).join(' | ');
            document.getElementById('probs').innerHTML = rows;
          } else {
            document.getElementById('result').innerText = 'Error: ' + (data.detail || 'unknown');
          }
        });
      </script>
    </body>
    </html>
    """


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    POST /predict endpoint — the core prediction API.
    Accepts a multipart/form-data file upload and returns a JSON prediction.
    """

    # VALIDATION: check that the uploaded file is an image, not a PDF or text file etc.
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file (PNG, JPG, etc.).")
        # HTTPException returns an HTTP 400 Bad Request response with an error message.
        # The client (browser/API caller) sees: { "detail": "Please upload an image file" }

    contents = await file.read()
    # await: this is an async operation — reads the entire file bytes from the HTTP request body.
    # 'await' means "pause here until the data arrives, but don't block other requests".
    # contents: raw bytes of the uploaded file (e.g. JPEG binary data)

    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        # Guard against empty uploads (user selected a file but it has 0 bytes)

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        # io.BytesIO(contents): wraps the raw bytes in a file-like object.
        #   Pillow's Image.open() normally needs a file path, but BytesIO lets it
        #   read from memory instead of disk — faster and no temporary files needed.
        # Image.open(...): decodes the image (JPEG/PNG/BMP/etc.) into a PIL Image object.
        # .convert("RGB"): ensures 3 channels regardless of original format.
        #   PNG with transparency (RGBA) → RGB  |  Grayscale → RGB  |  RGB → RGB
        #   We need RGB first because our Grayscale() transform expects a proper PIL image.
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode the image. Please upload a valid image file.")
        # Catches corrupt files, truncated uploads, or unsupported formats.

    tensor = preprocess(image).unsqueeze(0).to(device)
    # preprocess(image): runs the image through the preprocessing pipeline:
    #   RGB Image → Grayscale → Resize 64x64 → ToTensor → Normalise
    #   Result shape: [1, 64, 64]  (channels, height, width)
    #
    # .unsqueeze(0): adds a batch dimension at position 0.
    #   [1, 64, 64] → [1, 1, 64, 64]  (batch_size=1, channels=1, H=64, W=64)
    #   The model always expects a batch dimension, even for a single image.
    #
    # .to(device): moves tensor to CPU (same device as the model).

    with torch.no_grad():
        # Disable gradient computation — we are predicting, not training.
        # No backprop needed → saves memory and speeds up inference.

        logits = model(tensor)
        # Forward pass: feed the preprocessed image through the CNN.
        # model(tensor) calls model.forward(tensor) internally.
        # logits shape: [1, 10] — one batch item, 10 raw scores.
        # Example: [[-2.1, 0.3, 0.8, 1.2, -0.5, 0.1, -1.4, 9.7, 0.2, 0.4]]
        #            0     1    2    3     4    5     6    7    8    9
        # Highest logit = 9.7 at index 7 → model predicts digit 7.

        probs = torch.softmax(logits, dim=1)[0]
        # torch.softmax(logits, dim=1):
        #   Converts raw logit scores to probabilities that sum to exactly 1.0.
        #   Formula per class i: prob_i = exp(logit_i) / sum(exp(all_logits))
        #   Large logits → high probability; small/negative logits → near-zero probability.
        #   Example: logit 9.7 for class 7 becomes ~99.1% probability.
        # [0]: remove batch dimension — [1, 10] → [10]  (just the 10 probabilities)

        digit = int(torch.argmax(probs).item())
        # torch.argmax(probs): finds the index of the highest probability value.
        # Example: probs = [0.001, 0.002, 0.003, 0.004, 0.001, 0.001, 0.001, 0.991, 0.002, 0.004]
        #          argmax = 7  (index of 0.991)
        # .item(): converts single-element tensor to a Python integer.
        # int(...): explicit cast to Python int for JSON serialisation.

        confidence = float(probs[digit].item())
        # Get the probability value for the predicted digit (the winning class).
        # probs[digit] = 0.991 if digit=7 and model is 99.1% confident.
        # .item(): tensor → Python float.
        # float(...): explicit cast for JSON serialisation.

    # Return JSON response with all prediction details
    return {
        "digit":      digit,           # Integer: 0-9 (the predicted digit)
        "digit_name": DIGIT_NAMES[digit],  # String: "Seven", "Zero", etc.
        "confidence": f"{confidence * 100:.1f}%",  # String: "99.1%" (formatted percentage)
        "all_probabilities": {str(i): f"{float(probs[i])*100:.2f}%" for i in range(10)},
        # Dict of all 10 class probabilities — useful for debugging.
        # str(i): key must be string for JSON. float(probs[i])*100: convert to percentage.
        # Example: { "0": "0.01%", "1": "0.00%", ..., "7": "99.10%", ... }
    }
