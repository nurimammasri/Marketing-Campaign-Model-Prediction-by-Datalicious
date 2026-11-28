"""RFM customer segmentation.

Notebook 3 scored each RFM dimension with `KMedoids` from `scikit-learn-extra`.
That package is unmaintained and does not build against current scikit-learn,
so the same one-dimensional clustering is done here with `KMeans`, which gives
equivalent ordered bands on single-column data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as cfg

N_SCORE_CLUSTERS = 5
RANDOM_STATE = 0

# Recency and Frequency scores (0-4 each) are concatenated into a two-digit
# code, which maps onto the standard RFM segment vocabulary. Taken verbatim
# from notebook 3 so the dashboard tells the same story as the report.
SEGMENT_MAP = {
    "44": "Champions",
    "43": "Loyal customers",
    "34": "Loyal customers",
    "33": "Loyal customers",
    "24": "Loyal customers",
    "23": "Loyal customers",
    "42": "Potential loyalist",
    "41": "Potential loyalist",
    "32": "Potential loyalist",
    "31": "Potential loyalist",
    "30": "Promising",
    "40": "New customers",
    "22": "Need attention",
    "21": "Need attention",
    "12": "Need attention",
    "11": "Need attention",
    "20": "About to sleep",
    "14": "Can't lose them",
    "04": "Can't lose them",
    "13": "At risk",
    "03": "At risk",
    "02": "At risk",
    "10": "Lost",
    "01": "Lost",
    "00": "Lost",
}

PRIORITY_SEGMENTS = [
    "Champions",
    "Loyal customers",
    "Potential loyalist",
    "Need attention",
]


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the three RFM columns from the engineered customer frame.

    The dataset has no transaction log, so Frequency and Monetary are read off
    the aggregate columns the retailer already provides: total purchases across
    all four channels, and total spend across all six product categories.
    """
    required = {"Recency", "Total_Purchases", "Spending"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"engineered features required for RFM: {sorted(missing)}")

    rfm = pd.DataFrame(
        {
            "Recency": df["Recency"].to_numpy(),
            "Frequency": df["Total_Purchases"].to_numpy(),
            "Monetary": df["Spending"].to_numpy(),
        },
        index=df.index,
    )
    if cfg.ID_COL in df.columns:
        rfm.insert(0, cfg.ID_COL, df[cfg.ID_COL].to_numpy())
    return rfm


def _ordered_score(values: np.ndarray, ascending: bool) -> np.ndarray:
    """Cluster one column, then relabel the clusters in value order.

    KMeans labels are arbitrary, so the raw labels are re-indexed by each
    cluster's mean. `ascending=True` means a higher value earns a higher score
    (Frequency, Monetary); Recency is reversed, because fewer days since the
    last purchase is better.
    """
    column = values.reshape(-1, 1)
    n_clusters = min(N_SCORE_CLUSTERS, len(np.unique(column)))
    if n_clusters < 2:
        return np.zeros(len(column), dtype=int)

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(column)

    means = pd.Series(column.ravel()).groupby(labels).mean()
    order = means.sort_values(ascending=ascending).index
    remap = {old: new for new, old in enumerate(order)}
    return np.array([remap[label] for label in labels], dtype=int)


def add_rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    rfm = rfm.copy()
    rfm["RecencyCluster"] = _ordered_score(rfm["Recency"].to_numpy(), ascending=False)
    rfm["FrequencyCluster"] = _ordered_score(
        rfm["Frequency"].to_numpy(), ascending=True
    )
    rfm["MonetaryCluster"] = _ordered_score(rfm["Monetary"].to_numpy(), ascending=True)
    rfm["RFM_Score"] = (
        rfm["RecencyCluster"] + rfm["FrequencyCluster"] + rfm["MonetaryCluster"]
    )
    code = rfm["RecencyCluster"].astype(str) + rfm["FrequencyCluster"].astype(str)
    rfm["Segment"] = code.map(SEGMENT_MAP).fillna("Others")
    return rfm


def kmeans_clusters(rfm: pd.DataFrame, n_clusters: int = 4):
    """A single K-Means run over all three scaled RFM dimensions at once."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    model = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(scaled)
    return labels, model, scaler


def cluster_diagnostics(rfm: pd.DataFrame, k_range=range(2, 11)) -> pd.DataFrame:
    """Elbow inertia and silhouette score for each candidate cluster count."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(scaled)
        rows.append(
            {
                "k": int(k),
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def segment_profile(df: pd.DataFrame, rfm: pd.DataFrame) -> pd.DataFrame:
    """Per-segment averages plus the actual response rate of each segment."""
    joined = df.copy()
    joined["Segment"] = rfm["Segment"].to_numpy()
    joined["Recency_rfm"] = rfm["Recency"].to_numpy()
    joined["Frequency"] = rfm["Frequency"].to_numpy()
    joined["Monetary"] = rfm["Monetary"].to_numpy()

    aggregations = {
        "Recency_rfm": "mean",
        "Frequency": "mean",
        "Monetary": "mean",
        "Income": "mean",
        "Age": "mean",
        "Total_Cmp": "mean",
    }
    if cfg.TARGET in joined.columns:
        aggregations[cfg.TARGET] = "mean"

    profile = joined.groupby("Segment").agg(aggregations).round(2)
    profile["Customers"] = joined.groupby("Segment").size()
    profile["Share"] = (profile["Customers"] / len(joined) * 100).round(2)
    profile = profile.rename(
        columns={
            "Recency_rfm": "Avg Recency (days)",
            "Frequency": "Avg Purchases",
            "Monetary": "Avg Spending",
            "Income": "Avg Income",
            "Age": "Avg Age",
            "Total_Cmp": "Avg Past Campaigns",
            cfg.TARGET: "Response Rate",
        }
    )
    if "Response Rate" in profile.columns:
        profile["Response Rate"] = (profile["Response Rate"] * 100).round(2)
    return profile.sort_values("Customers", ascending=False)


def run(df: pd.DataFrame, n_clusters: int = 4):
    """Convenience wrapper: RFM frame, scores, K-Means labels and profile."""
    rfm = add_rfm_scores(build_rfm(df))
    labels, model, scaler = kmeans_clusters(rfm, n_clusters=n_clusters)
    rfm["KMeans_Cluster"] = labels
    return rfm, segment_profile(df, rfm), model, scaler
