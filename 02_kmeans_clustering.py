import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os, warnings

warnings.filterwarnings("ignore")

rfm = pd.read_csv("data/cleaned/rfm_scored.csv")

rfm["Monetary"] = rfm["Monetary"].clip(upper=rfm["Monetary"].quantile(0.99))

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

km = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["Cluster"] = km.fit_predict(rfm_scaled)

summary = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(1)
print("\nCluster Summary:")
print(summary)

order = rfm.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False).index.tolist()

label_map = {
    order[0]: "Premium Loyalists",
    order[1]: "Regular Shoppers",
    order[2]: "Occasional Buyers",
    order[3]: "Inactive / Lost",
}

rfm["Cluster_Label"] = rfm["Cluster"].map(label_map)

print("\nFinal Segments:")
print(rfm["Cluster_Label"].value_counts())

colors = {
    "Premium Loyalists": "#e91e8c",
    "Regular Shoppers": "#ff6b35",
    "Occasional Buyers": "#2ec4b6",
    "Inactive / Lost": "#8b5cf6"
}

plt.figure(figsize=(10, 6))

for label, color in colors.items():
    subset = rfm[rfm["Cluster_Label"] == label]
    plt.scatter(
        subset["Recency"],
        subset["Monetary"],
        label=label,
        alpha=0.6,
        s=30,
        color=color
    )

plt.title("Customer Segments — Recency vs Monetary Value", fontsize=14)
plt.xlabel("Recency (days since last purchase)")
plt.ylabel("Monetary Value (£)")
plt.legend()
plt.tight_layout()

os.makedirs("output", exist_ok=True)
plt.savefig("output/cluster_scatter.png", dpi=150)
plt.show()

print("Scatter saved")

rfm.to_csv("data/cleaned/rfm_clustered.csv", index=False)
print("Saved to data/cleaned/rfm_clustered.csv")