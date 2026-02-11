import pandas as pd
import math

# ==============================
# FILE PATHS
# ==============================

MOBILITY_FILE = "../../data/raw/vehicle_output.csv"
RULE_ROLE_FILE = "../../data/processed/vehicle_features_labeled.csv"
ML_ROLE_FILE = "../../data/processed/ml_predictions.csv"

DISTANCE_THRESHOLD = 100  # meters


# ==============================
# DISTANCE FUNCTION
# ==============================

def distance(x1, y1, x2, y2):
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)


# ==============================
# LOAD DATA
# ==============================

mobility_df = pd.read_csv(MOBILITY_FILE)

rule_roles = pd.read_csv(RULE_ROLE_FILE)[["vehicle_id", "role"]]
ml_roles = pd.read_csv(ML_ROLE_FILE)

# merge mobility with roles
rule_df = mobility_df.merge(rule_roles, on="vehicle_id")
ml_df = mobility_df.merge(ml_roles, on="vehicle_id")


# ==============================
# CLUSTER COUNT SIMULATION
# ==============================

def simulate_clusters(df, role_column):

    cluster_count = 0

    for time, group in df.groupby("time"):

        cluster_heads = group[group[role_column] == "ClusterHead"]
        members = group[group[role_column] == "Member"]

        for _, member in members.iterrows():
            for _, ch in cluster_heads.iterrows():

                d = distance(
                    member["x"], member["y"],
                    ch["x"], ch["y"]
                )

                if d < DISTANCE_THRESHOLD:
                    cluster_count += 1
                    break

    return cluster_count


# ==============================
# CLUSTER STABILITY METRICS
# ==============================

def calculate_cluster_stability(df, role_column):

    previous_assignments = {}
    reclustering_events = 0
    lifetime_counter = 0

    for time, group in df.groupby("time"):

        current_assignments = {}

        cluster_heads = group[group[role_column] == "ClusterHead"]
        members = group[group[role_column] == "Member"]

        for _, member in members.iterrows():

            closest_ch = None
            min_dist = float("inf")

            for _, ch in cluster_heads.iterrows():

                d = distance(
                    member["x"], member["y"],
                    ch["x"], ch["y"]
                )

                if d < DISTANCE_THRESHOLD and d < min_dist:
                    min_dist = d
                    closest_ch = ch["vehicle_id"]

            if closest_ch:
                current_assignments[member["vehicle_id"]] = closest_ch

        # compare with previous timestep
        if previous_assignments:
            for veh in current_assignments:

                if (veh in previous_assignments and
                        previous_assignments[veh] != current_assignments[veh]):
                    reclustering_events += 1

        previous_assignments = current_assignments
        lifetime_counter += 1

    return lifetime_counter, reclustering_events


# ==============================
# RUN SIMULATION
# ==============================

rule_clusters = simulate_clusters(rule_df, "role")
ml_clusters = simulate_clusters(ml_df, "predicted_role")

rule_lifetime, rule_recluster = calculate_cluster_stability(rule_df, "role")
ml_lifetime, ml_recluster = calculate_cluster_stability(ml_df, "predicted_role")


# ==============================
# RESULTS
# ==============================

print("\n===== CLUSTER FORMATION =====")
print("Rule-based clusters formed:", rule_clusters)
print("ML-based clusters formed:", ml_clusters)

print("\n===== STABILITY COMPARISON =====")
print("Rule Lifetime:", rule_lifetime)
print("Rule Reclustering Events:", rule_recluster)

print("ML Lifetime:", ml_lifetime)
print("ML Reclustering Events:", ml_recluster)
