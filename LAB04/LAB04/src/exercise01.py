
import numpy as np

def assign_clusters(X, centroids):
    """Vector chỉ số tâm gần nhất, hòa chọn tâm đầu."""
    X = np.asarray(X, dtype=float)
    centroids = np.asarray(centroids, dtype=float)

    distances = np.sum((X[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


def update_centroids(X, labels, old_centroids):
    """Trung bình từng nhóm. Giữ tâm cũ khi rỗng."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    centroids = np.asarray(old_centroids, dtype=float).copy()

    for i in range(len(centroids)):
        points = X[labels == i]
        if len(points) > 0:
            centroids[i] = np.mean(points, axis=0)

    return centroids


def compute_wcss(X, labels, centroids):
    """Tổng bình phương khoảng cách tới tâm được gán."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    centroids = np.asarray(centroids, dtype=float)

    differences = X - centroids[labels]
    return np.sum(differences ** 2)


def kmeans_manual(X, initial_centroids, max_iter=100):
    if max_iter < 1:
        raise ValueError

    c = np.asarray(initial_centroids, float)

    for _ in range(max_iter):
        y = assign_clusters(X, c)
        new = update_centroids(X, y, c)

        if np.allclose(new, c):
            break

        c = new

    return (assign_clusters(X, c), c)
