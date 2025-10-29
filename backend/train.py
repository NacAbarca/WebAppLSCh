import os, json, numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
files = [f for f in os.listdir(DATA_DIR) if f.endswith('.json')]
X, y = [], []
for f in files:
    d = json.load(open(os.path.join(DATA_DIR,f)))
    frames = d['frames']
    # representación simple: promedio por columna
    if len(frames)==0: continue
    arr = np.array([np.array(fr) for fr in frames])
    mean_vec = np.mean(arr, axis=0)
    X.append(mean_vec)
    y.append(d.get('label','UNKNOWN'))

X = np.array(X)
y = np.array(y)
print("X shape:", X.shape, "y shape:", y.shape)

# Entrena RandomForest
clf = RandomForestClassifier(n_estimators=100)
clf.fit(X, y)
joblib.dump(clf, os.path.join(os.path.dirname(__file__),'model.pkl'))
print("Modelo entrenado y guardado como model.pkl")
