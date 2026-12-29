"""Explain a scikit-learn random forest's prediction, one answer at a time."""

import numpy as np

from .features import FEATURES


def explain(forest, row) -> tuple[float, np.ndarray]:
    """Split one prediction into a base rate plus one amount per feature.

    Walking down a tree, each split moves the approval probability from the
    parent's value to the child's. That move is credited to the feature that was
    split on. ``base + contributions.sum()`` equals the forest's probability.
    """
    row = np.asarray(row, dtype=float).reshape(1, -1)
    base, contributions = 0.0, np.zeros(row.shape[1])
    for estimator in forest.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0, :]
        approved = counts[:, 1] / counts.sum(axis=1)
        path = estimator.decision_path(row).indices  # root first
        base += approved[path[0]]
        for parent, child in zip(path, path[1:]):
            contributions[tree.feature[parent]] += approved[child] - approved[parent]
    return base / len(forest.estimators_), contributions / len(forest.estimators_)


def describe_forest(forest) -> dict:
    """The trained trees as plain lists, so that a browser can draw and follow them.

    Node 0 is the root. A row goes left when its feature is <= the threshold. A node
    with feature -1 is a leaf. ``approved`` is the share of approved applications.
    """
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0, :]
        trees.append({
            "feature": [int(f) if f >= 0 else -1 for f in tree.feature],
            "threshold": tree.threshold.tolist(),
            "left": tree.children_left.tolist(),
            "right": tree.children_right.tolist(),
            "approved": (counts[:, 1] / counts.sum(axis=1)).round(4).tolist(),
        })
    return {
        "features": FEATURES,
        "importance": forest.feature_importances_.round(4).tolist(),
        "trees": trees,
    }
