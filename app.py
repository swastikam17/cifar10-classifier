"""
CIFAR-10 CNN Classifier - Flask Backend
Week 11: Convolutional Neural Networks

HOW TO RUN:
1. First, train & save your model in Colab:
      model.save('cifar10_model.h5')
   Then download and place cifar10_model.h5 in this folder.

2. Install dependencies:
      pip install flask flask-cors tensorflow pillow numpy

3. Run:
      python app.py

4. Open index.html in a browser (or serve it with Live Server).
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import os
import base64

# ── TensorFlow / Keras ──────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"          # suppress TF noise
import tensorflow as tf

app = Flask(__name__)
CORS(app)  # allow requests from the frontend (different origin / file://)

# ── Class labels ─────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

CLASS_EMOJIS = {
    "airplane":    "✈️",
    "automobile":  "🚗",
    "bird":        "🐦",
    "cat":         "🐱",
    "deer":        "🦌",
    "dog":         "🐶",
    "frog":        "🐸",
    "horse":       "🐴",
    "ship":        "🚢",
    "truck":       "🚛",
}

# ── Load model once at startup ────────────────────────────────────────────────
MODEL_PATH = "cifar10_model.keras"
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading model from {MODEL_PATH} …")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[INFO] Model loaded successfully.")
    else:
        print(f"[WARNING] Model file '{MODEL_PATH}' not found.")
        print("[WARNING] Running in DEMO mode — predictions will be random.")

load_model()


# ── Helper: preprocess uploaded image ────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Resize to 32×32, convert to RGB, normalize to [0, 1]."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((32, 32), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # shape: (1, 32, 32, 3)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({"status": "ok", "message": "CIFAR-10 CNN API is running 🚀"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts a multipart/form-data POST with key 'image'.
    Returns JSON:
      {
        "prediction": "cat",
        "emoji": "🐱",
        "confidence": 0.87,
        "all_probs": { "cat": 0.87, "dog": 0.05, ... }
      }
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use key 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        image_bytes = file.read()
        img_array = preprocess_image(image_bytes)
    except Exception as e:
        return jsonify({"error": f"Could not process image: {str(e)}"}), 400

    # ── Inference ────────────────────────────────────────────────────────────
    if model is not None:
        probs = model.predict(img_array, verbose=0)[0]          # shape: (10,)
    else:
        # Demo mode: uniform random probabilities
        raw = np.random.dirichlet(np.ones(10))
        probs = raw.astype(np.float32)

    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    all_probs = {
        CLASS_NAMES[i]: round(float(probs[i]), 4)
        for i in range(len(CLASS_NAMES))
    }

    return jsonify({
        "prediction":  pred_label,
        "emoji":       CLASS_EMOJIS[pred_label],
        "confidence":  round(confidence, 4),
        "all_probs":   all_probs,
        "demo_mode":   model is None,
    })


@app.route("/predict_base64", methods=["POST"])
def predict_base64():
    """
    Alternative endpoint that accepts JSON body:
      { "image": "<base64-encoded image string>" }
    Useful if you prefer to send the image as a data URL from the browser.
    """
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "JSON body with key 'image' (base64) required."}), 400

    try:
        # Strip data-URL prefix if present (e.g. "data:image/png;base64,…")
        b64 = data["image"]
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        image_bytes = base64.b64decode(b64)
        img_array = preprocess_image(image_bytes)
    except Exception as e:
        return jsonify({"error": f"Could not decode/process image: {str(e)}"}), 400

    if model is not None:
        probs = model.predict(img_array, verbose=0)[0]
    else:
        probs = np.random.dirichlet(np.ones(10)).astype(np.float32)

    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    all_probs = {
        CLASS_NAMES[i]: round(float(probs[i]), 4)
        for i in range(len(CLASS_NAMES))
    }

    return jsonify({
        "prediction":  pred_label,
        "emoji":       CLASS_EMOJIS[pred_label],
        "confidence":  round(confidence, 4),
        "all_probs":   all_probs,
        "demo_mode":   model is None,
    })


@app.route("/classes", methods=["GET"])
def classes():
    """Return all class names and their emojis."""
    return jsonify({
        "classes": [
            {"name": name, "emoji": CLASS_EMOJIS[name]}
            for name in CLASS_NAMES
        ]
    })


@app.route("/model_info", methods=["GET"])
def model_info():
    """Return basic model metadata."""
    if model is None:
        return jsonify({"loaded": False, "message": "Running in demo mode."})

    layers = [
        {"name": l.name, "type": type(l).__name__}
        for l in model.layers
    ]
    return jsonify({
        "loaded":      True,
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "num_layers":  len(model.layers),
        "layers":      layers,
        "total_params": model.count_params(),
    })

from flask import send_from_directory

@app.route("/app")
def frontend():
    return send_from_directory(".", "index.html")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)

