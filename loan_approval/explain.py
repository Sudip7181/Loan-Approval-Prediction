"""Explain a scikit-learn random forest's prediction, one answer at a time."""

import numpy as np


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
