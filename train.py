from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import json

# Charger les données
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraîner
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_train, y_train)

# Sauvegarder
joblib.dump(model, "model.pkl")
config = {"model_type": "RandomForestClassifier", "n_estimators": 10}
with open("config.json", "w") as f:
    json.dump(config, f, indent=2)

print("✅ Modèle prêt : model.pkl + config.json")