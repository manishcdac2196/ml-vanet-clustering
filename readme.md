# ML-Based VANET Clustering Using Vehicle Mobility Behavior

## Problem Statement
Vehicular Ad Hoc Networks (VANETs) suffer from unstable cluster formation due to high mobility vehicles.
Traditional rule-based clustering uses static thresholds which fail to adapt to dynamic traffic behavior.

## Objective
To improve clustering stability by using machine learning to assign vehicle roles (Cluster Head, Member, Guest)
based on mobility behavior.

## System Pipeline
SUMO Simulation → Mobility Data Extraction → Feature Engineering →
Rule-based Labeling → ML Role Prediction → Clustering Simulation →
Stability Evaluation

## Methodology
- Vehicle mobility data generated using SUMO.
- Behavioral features extracted (speed variance, acceleration variance, lane changes).
- Rule-based logic used to generate initial labels.
- Random Forest model trained to predict vehicle roles.
- Clustering simulated using distance-based grouping.
- Stability compared using reclustering events and cluster lifetime.

## Result
ML-based role assignment reduced reclustering events compared to rule-based clustering, indicating 
improved cluster stability.

## Technologies Used
SUMO, Python, Pandas, NumPy, Scikit-learn, SQLite, Matplotlib

## Limitations
- Same mobility trace used for training and evaluation.
- Labels initially generated using rule-based thresholds.
- Network-layer packet simulation not included.
