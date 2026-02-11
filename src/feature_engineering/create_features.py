import pandas as pd

INPUT_FILE = "../../data/raw/vehicle_output.csv"
OUTPUT_FILE = "../../data/processed/vehicle_features.csv"

df = pd.read_csv(INPUT_FILE)

# convert types
df["speed"] = df["speed"].astype(float)
df["time"] = df["time"].astype(float)

# sort data
df = df.sort_values(by=["vehicle_id", "time"])

features = []

for vehicle_id, group in df.groupby("vehicle_id"):

    avg_speed = group["speed"].mean()
    speed_variance = group["speed"].var()

    group["acceleration"] = group["speed"].diff()
    acc_variance = group["acceleration"].var()


    lane_changes = (group["lane"] != group["lane"].shift()).sum()

    stop_count = (group["speed"] < 0.1).sum()

    features.append([
        vehicle_id,
        avg_speed,
        speed_variance,
        acc_variance,
        lane_changes,
        stop_count
    ])

feature_df = pd.DataFrame(features, columns=[
    "vehicle_id",
    "avg_speed",
    "speed_variance",
    "acc_variance",
    "lane_changes",
    "stop_count"
])

feature_df.to_csv(OUTPUT_FILE, index=False)

print("Feature file created successfully.")
