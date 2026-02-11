import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

INPUT_FILE = "../../data/processed/vehicle_features_labeled.csv"

df = pd.read_csv(INPUT_FILE)

# Features and target
X = df[["avg_speed", "speed_variance", "acc_variance", "lane_changes", "stop_count"]]
y = df["role"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("\nModel Evaluation:\n")
print(classification_report(y_test, predictions))

# Save model
joblib.dump(model, "../../results/role_classifier.pkl")

print("\nModel saved successfully.")
