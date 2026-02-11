import pandas as pd

INPUT_FILE = "../../data/processed/vehicle_features.csv"
OUTPUT_FILE = "../../data/processed/vehicle_features_labeled.csv"

df = pd.read_csv(INPUT_FILE)

# ----- Thresholds (simple and explainable) -----
HIGH_VARIANCE_THRESHOLD = df["speed_variance"].mean()
HIGH_LANE_CHANGE_THRESHOLD = df["lane_changes"].mean()

LOW_VARIANCE_THRESHOLD = df["speed_variance"].quantile(0.25)
LOW_LANE_CHANGE_THRESHOLD = df["lane_changes"].quantile(0.25)


def assign_role(row):

    # Guest Member (unstable vehicle)
    if (row["speed_variance"] > HIGH_VARIANCE_THRESHOLD or
        row["lane_changes"] > HIGH_LANE_CHANGE_THRESHOLD or
        row["acc_variance"] > df["acc_variance"].mean()):
        return "Guest"

    # Cluster Head (stable vehicle)
    elif (row["speed_variance"] < LOW_VARIANCE_THRESHOLD and
          row["lane_changes"] < LOW_LANE_CHANGE_THRESHOLD):
        return "ClusterHead"

    # Normal Member
    else:
        return "Member"


df["role"] = df.apply(assign_role, axis=1)

df.to_csv(OUTPUT_FILE, index=False)

print("Role labeling completed.")
