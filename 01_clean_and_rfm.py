import pandas as pd
import numpy as np
from datetime import datetime

df = pd.read_csv("data.csv", encoding="ISO-8859-1")

print("Data loaded:", df.shape)
print(df.head(3))
print("\nColumns:", df.columns.tolist())
print("\nNulls:\n", df.isnull().sum())

df = df.dropna(subset=["CustomerID"])

df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["Revenue"] = df["Quantity"] * df["UnitPrice"]

df["CustomerID"] = df["CustomerID"].astype(int)

print("\nAfter cleaning:", df.shape)

snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
print(f"\nSnapshot date: {snapshot_date.date()}")

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("Revenue", "sum")
).reset_index()

rfm["R_Score"] = pd.qcut(rfm["Recency"], q=4, labels=[4, 3, 2, 1])
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), q=4, labels=[1, 2, 3, 4])
rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), q=4, labels=[1, 2, 3, 4])

rfm["RFM_Score"] = (
    rfm["R_Score"].astype(int) +
    rfm["F_Score"].astype(int) +
    rfm["M_Score"].astype(int)
)

def label_segment(score):
    if score >= 10:
        return "Champions"
    elif score >= 8:
        return "Loyal Customers"
    elif score >= 6:
        return "Potential Loyalists"
    elif score >= 4:
        return "At Risk"
    else:
        return "Lost"

rfm["Segment"] = rfm["RFM_Score"].apply(label_segment)

print("\nSegment distribution:")
print(rfm["Segment"].value_counts())

print("\nRFM Summary:")
print(rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().round(1))

import os
os.makedirs("data/cleaned", exist_ok=True)
rfm.to_csv("data/cleaned/rfm_scored.csv", index=False)
print("\nSaved to data/cleaned/rfm_scored.csv")