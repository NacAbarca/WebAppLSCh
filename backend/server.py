import os
import json
import uuid
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import joblib
import pickle

# === Configuración ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

app = Flask(__name__, static_folder="../frontend", static_url_path="/")
CORS(app)

# === Crear carpeta data si no existe ===
os.makedirs(DATA_DIR, exist_ok=True)

# === Intentar cargar modelo ===
clf = None
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            clf = pickle.load(f)
        print(f"✅ Modelo cargado correctamente: {MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ Error al cargar modelo: {e}")
else:
    print("⚠️ No se encontró model.pkl, usando modo dummy.")

# === Ruta raíz: sirve index.html ===
@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")

# === Endpoint para guardar secuencia grabada ===
@app.route("/save_sequence", methods=["POST"])
def save_sequence():
    data = request.get_json()
    frames = data.get("frames", [])
    label = data.get("label", "UNKNOWN")
    fname = f"{label}_{uuid.uuid4().hex}.json"
    fpath = os.path.join(DATA_DIR, fname)
    with open(fpath, "w") as f:
        json.dump({"label": label, "frames": frames}, f)
    print(f"💾 Secuencia guardada: {fname}")
    return jsonify({"ok": True, "file": fname})

# === Endpoint para predicción ===
@app.route("/predict", methods=["POST"])
def predict():
    global clf
    data = request.get_json()
    frame = np.array(data.get("frame", []))

    if frame.size == 0:
        return jsonify({"label": "NO_DATA"})

    # === Modo dummy (sin modelo entrenado) ===
    if clf is None:
        label = "SEÑANDO" if np.sum(frame) != 0 else "NO_SEÑANDO"
        return jsonify({"label": label})

    # === Predicción con modelo real ===
    try:
        frame = frame.reshape(1, -1)
        label = clf.predict(frame)[0]
        return jsonify({"label": str(label)})
    except Exception as e:
        return jsonify({"label": f"Error: {str(e)}"})

# === Ignorar peticiones Chrome DevTools ===
@app.before_request
def ignore_chrome_devtools():
    if request.path.startswith("/.well-known"):
        return "", 204

# === Ejecutar servidor ===
if __name__ == "__main__":
    app.run(debug=False)
