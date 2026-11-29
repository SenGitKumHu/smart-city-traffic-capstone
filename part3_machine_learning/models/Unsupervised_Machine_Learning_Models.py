# ==========================================================
# TASK 2 - UNSUPERVISED MACHINE LEARNING
# Smart City Traffic Capstone
# ==========================================================

import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules

# ==========================================================
# LOAD CLEANED DATA
# ==========================================================

df = pd.read_csv("traffic_cleaned.csv")

print("Dataset Shape:", df.shape)

# ==========================================================
# CREATE TIME FEATURES
# ==========================================================

df["date_time"] = pd.to_datetime(df["date_time"])

df["hour"] = df["date_time"].dt.hour
df["day_of_week"] = df["date_time"].dt.dayofweek

# ==========================================================
# WEATHER SEVERITY SCORE
# ==========================================================

severity_map = {
    "Clear": 1,
    "Clouds": 2,
    "Drizzle": 3,
    "Rain": 4,
    "Mist": 4,
    "Haze": 4,
    "Fog": 5,
    "Snow": 5,
    "Thunderstorm": 6,
    "Squall": 6
}

df["weather_severity"] = (
    df["weather_main"]
    .map(severity_map)
    .fillna(2)
)

# ==========================================================
# TASK 2.1 - K-MEANS CLUSTERING
# ==========================================================

print("\n")
print("=" * 60)
print("K-MEANS CLUSTERING")
print("=" * 60)

cluster_features = df[
    [
        "hour",
        "weather_severity",
        "traffic_volume"
    ]
]

# Scale data
scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    cluster_features
)

# Fit KMeans
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(
    scaled_features
)

df["cluster"] = clusters

# Silhouette Score
score = silhouette_score(
    scaled_features,
    clusters
)

print("\nSilhouette Score:", round(score, 3))

# Cluster Summary
cluster_summary = df.groupby(
    "cluster"
)[
    [
        "hour",
        "weather_severity",
        "traffic_volume"
    ]
].mean()

print("\nCluster Profiles")
print(cluster_summary)

# ==========================================================
# INTERPRET CLUSTERS
# ==========================================================

for cluster in sorted(df["cluster"].unique()):

    subset = df[df["cluster"] == cluster]

    avg_hour = subset["hour"].mean()
    avg_traffic = subset["traffic_volume"].mean()
    avg_weather = subset["weather_severity"].mean()

    print(f"\nCluster {cluster}")

    print(f"Average Hour: {avg_hour:.1f}")
    print(f"Average Traffic: {avg_traffic:.0f}")
    print(f"Weather Severity: {avg_weather:.1f}")

# ==========================================================
# TASK 2.2 - ASSOCIATION RULE MINING
# ==========================================================

print("\n")
print("=" * 60)
print("ASSOCIATION RULE MINING")
print("=" * 60)

# ----------------------------------------------------------
# TIME OF DAY
# ----------------------------------------------------------

def time_bucket(hour):

    if hour < 6:
        return "Night"

    elif hour < 12:
        return "Morning"

    elif hour < 18:
        return "Afternoon"

    return "Evening"


df["time_period"] = df["hour"].apply(
    time_bucket
)

# ----------------------------------------------------------
# WEEKDAY TYPE
# ----------------------------------------------------------

df["weekday_type"] = np.where(
    df["day_of_week"] < 5,
    "Weekday",
    "Weekend"
)

# ----------------------------------------------------------
# WEATHER CATEGORY
# ----------------------------------------------------------

def weather_group(x):

    if x in ["Thunderstorm",
             "Snow",
             "Squall"]:
        return "Severe"

    elif x in ["Rain",
               "Drizzle",
               "Fog",
               "Mist"]:
        return "Poor"

    return "Normal"


df["weather_group"] = (
    df["weather_main"]
    .apply(weather_group)
)

# ----------------------------------------------------------
# CONGESTION CATEGORY
# ----------------------------------------------------------

q1, q2, q3 = df["traffic_volume"].quantile(
    [0.25, 0.50, 0.75]
)

def congestion_level(v):

    if v <= q1:
        return "Low"

    elif v <= q2:
        return "Medium"

    elif v <= q3:
        return "High"

    return "Severe"


df["congestion"] = (
    df["traffic_volume"]
    .apply(congestion_level)
)

# ----------------------------------------------------------
# TRANSACTIONS
# ----------------------------------------------------------

transactions = pd.get_dummies(
    df[
        [
            "time_period",
            "weekday_type",
            "weather_group",
            "congestion"
        ]
    ]
)

# ----------------------------------------------------------
# APRIORI
# ----------------------------------------------------------

frequent_items = apriori(
    transactions,
    min_support=0.05,
    use_colnames=True
)

rules = association_rules(
    frequent_items,
    metric="lift",
    min_threshold=1.0
)

rules = rules.sort_values(
    by="lift",
    ascending=False
)

# ----------------------------------------------------------
# TOP RULES
# ----------------------------------------------------------

top_rules = rules[
    [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift"
    ]
].head(10)

print("\nTop 10 Rules by Lift")
print(top_rules)