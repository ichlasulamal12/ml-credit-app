import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# === Dummy Training Data ===
X = np.array([
    [25, 5, 50],
    [45, 10, 30],
    [35, 7, 70],
    [50, 15, 20],
    [23, 4, 80]
])

y = np.array([1, 0, 1, 0, 1])

# === Create Pipeline ===
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

pipeline.fit(X, y)

# === Save Pipeline ===
joblib.dump(pipeline, "model.pkl")

print("Pipeline model saved as model.pkl")