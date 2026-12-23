import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier

def entropy(labels):
    """Trả về entropy theo bit. Tập rỗng trả 0."""
    p = pd.Series(labels).value_counts(normalize=True)
    if len(p) == 0:
        return 0
    return -np.sum(p * np.log2(p))

def gini_impurity(labels):
    """Trả 0 cho tập rỗng, còn lại dùng tổng bình phương tỷ lệ."""
    if not len(labels):
        return 0
    p = pd.Series(labels).value_counts(normalize=True)
    return 1 - np.sum(p ** 2)

def information_gain(data, feature, target):
    """Entropy cha trừ tổng entropy con có trọng số."""
    parent_entropy = entropy(data[target])
    weighted_entropy = 0

    for value, group in data.groupby(feature):
        weight = len(group) / len(data)
        weighted_entropy += weight * entropy(group[target])

    return parent_entropy - weighted_entropy

def train_decision_tree(X, y, max_depth):
    return DecisionTreeClassifier(
        max_depth=max_depth,
        criterion='entropy',
        random_state=42
    ).fit(X, y)