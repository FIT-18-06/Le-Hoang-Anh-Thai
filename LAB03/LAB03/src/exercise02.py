
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier

def euclidean_distance(a, b):
    """Chuẩn L2 của hiệu hai vector."""
    return np.linalg.norm(np.array(a) - np.array(b))

def knn_predict(X, y, query, k):
    """Sắp xếp ổn định, bỏ phiếu nhị phân. Hòa chọn 0. K sai gây ValueError."""
    if not 1 <= k <= len(X):
        raise ValueError

    distances = [
        euclidean_distance(X[i], query)
        for i in range(len(X))
    ]

    indices = np.argsort(distances, kind='stable')[:k]
    neighbors = np.array(y)[indices]

    votes_1 = np.sum(neighbors == 1)
    votes_0 = np.sum(neighbors == 0)

    return 1 if votes_1 > votes_0 else 0

def compute_metrics(y_true, y_pred):
    """Trả dict accuracy, precision, recall, f1. Lớp dương 1, chia 0 trả 0."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average='binary',
        zero_division=0
    )

    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': p,
        'recall': r,
        'f1': f
    }

def build_classifiers():
    return dict(
        tree=DecisionTreeClassifier(max_depth=5, random_state=42),
        knn=make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(7)
        ),
        nb=GaussianNB(),
        baseline=DummyClassifier(strategy='most_frequent')
    )
