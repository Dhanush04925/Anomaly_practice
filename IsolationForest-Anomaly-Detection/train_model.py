import pandas as pd
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# Load Dataset
df = pd.read_csv("data/creditcard.csv")

# Features only
X = df.drop("Class", axis=1)

# Scale Data
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.002,
    random_state=42
)

model.fit(X_scaled)

# Save model
with open(
    "models/isolation_forest.pkl",
    "wb"
) as f:

    pickle.dump(
        (model, scaler),
        f
    )

print("Model Saved Successfully")