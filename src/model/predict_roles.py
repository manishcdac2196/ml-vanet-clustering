import pandas as pd
import joblib

# Paths
INPUT_FILE = "../../data/processed/vehicle_features_labeled.csv"
MODEL_FILE = "../../results/role_classifier.pkl"
OUTPUT_FILE = "../../data/processed/ml_predictions.csv"

# Load data
df = pd.read_csv(INPUT_FILE)

# Load trained model
model = joblib.load(MODEL_FILE)

# Features used for training
X = df[[
    "avg_speed",
    "speed_variance",
    "acc_variance",
    "lane_changes",
    "stop_count"
]]

# Predict roles
df["predicted_role"] = model.predict(X)

# Save only required columns
output_df = df[["vehicle_id", "predicted_role"]]
output_df.to_csv(OUTPUT_FILE, index=False)

print("ML predictions saved successfully.")
