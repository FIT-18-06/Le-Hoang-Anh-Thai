

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def fit_kmeans(X, k, random_state=42):
    """Trả đối tượng KMeans đã fit, n_init=10."""
    model = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10
    )
    model.fit(X)
    return model


def evaluate_clusters(X, labels):
    """Trả điểm silhouette trung bình."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)

    n_clusters = len(np.unique(labels))

    if n_clusters < 2 or n_clusters >= len(labels):
        return np.nan

    return float(silhouette_score(X, labels))


def summarize_clusters(data, labels):
    """DataFrame trung bình theo Cluster, loại Customer_ID."""
    df = data.copy()

    df = df.drop(columns=['Customer_ID'], errors='ignore')
    df['Cluster'] = np.asarray(labels)

    result = df.groupby('Cluster').mean(numeric_only=True)

    return result

