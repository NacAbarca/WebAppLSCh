import os
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# === Directorios ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# === Carga de datos ===
X, y = [], []

print("📥 Leyendo archivos JSON desde:", DATA_DIR)
for fname in os.listdir(DATA_DIR):
    if not fname.endswith(".json"):
        continue
    path = os.path.join(DATA_DIR, fname)
    with open(path, "r") as f:
        data = json.load(f)

    label = data.get("label", "UNKNOWN")
    frames = data.get("frames", [])
    if not frames:
        continue

    # Promedia los frames (cada frame = vector)
    vec = np.mean(frames, axis=0)
    X.append(vec)
    y.append(label)

X = np.array(X)
y = np.array(y)

print(f"✅ Datos cargados: {len(X)} muestras, {X.shape[1] if X.size else 0} características")

if len(X) == 0:
    print("⚠️ No hay datos válidos en la carpeta data/.")
    exit(0)

# === División de datos ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Entrenamiento del modelo ===
print("🤖 Entrenando modelo RandomForest...")
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# === Evaluación rápida ===
y_pred = clf.predict(X_test)
print("📊 Evaluación del modelo:")
print(classification_report(y_test, y_pred))

# === Guardado del modelo ===
joblib.dump(clf, MODEL_PATH)
print(f"💾 Modelo guardado en: {MODEL_PATH}")
