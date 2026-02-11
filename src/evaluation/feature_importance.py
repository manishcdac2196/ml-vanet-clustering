import joblib
import matplotlib.pyplot as plt

model = joblib.load("../../results/role_classifier.pkl")

features = [
    "avg_speed",
    "speed_variance",
    "acc_variance",
    "lane_changes",
    "stop_count"
]

importance = model.feature_importances_

plt.figure(figsize=(6,4))
plt.bar(features, importance)
plt.title("Feature Importance")
plt.ylabel("Importance Score")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig("../../results/feature_importance.png")
plt.show()
