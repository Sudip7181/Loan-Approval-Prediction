"""Decision tree and random forest classifiers written from scratch with NumPy.

The app itself uses scikit-learn's random forest. This version is the project's own
implementation, and ``train.py`` compares the two. It fixes three faults in the first
version, which was written in a notebook:

* the notebook saved the ``RandomForest`` class instead of the trained forest, so the
  saved file could not predict anything;
* ``n_estimators=20`` was stored but never used, so it trained 5 trees. ``n_trees``
  now sets the number of trees;
* every tree looked at all features. Each split now considers its own random subset
  (``max_features``), which is what separates a random forest from plain bagging.

Labels must be 0 or 1, and features must be numeric with no missing values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    probability: float  # share of class 1 among the training rows in this node
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = np.random.default_rng(rng)
        self.root: Node | None = None

    def fit(self, X, y) -> "DecisionTree":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.root = self._grow(X, y, depth=0)
        return self

    def _best_split(self, X, y):
        """Return (feature, threshold) with the lowest weighted Gini, or None."""
        n_rows, n_features = X.shape
        n_tried = min(self.max_features or n_features, n_features)
        features = self.rng.choice(n_features, size=n_tried, replace=False)

        p = y.mean()
        best_gini, best = 2 * p * (1 - p) - 1e-12, None
        n_left = np.arange(1, n_rows)
        n_right = n_rows - n_left

        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            values, labels = X[order, feature], y[order]
            ones_left = np.cumsum(labels)[:-1]
            p_left = ones_left / n_left
            p_right = (labels.sum() - ones_left) / n_right
            gini = (
                n_left * 2 * p_left * (1 - p_left)
                + n_right * 2 * p_right * (1 - p_right)
            ) / n_rows

            allowed = (
                (values[1:] > values[:-1])  # cannot split between equal values
                & (n_left >= self.min_samples_leaf)
                & (n_right >= self.min_samples_leaf)
            )
            gini = np.where(allowed, gini, np.inf)
            i = int(np.argmin(gini))
            if gini[i] < best_gini:
                best_gini = gini[i]
                best = int(feature), float((values[i] + values[i + 1]) / 2)
        return best

    def _grow(self, X, y, depth) -> Node:
        node = Node(float(y.mean()))
        pure = node.probability in (0.0, 1.0)
        if pure or len(y) < 2 or (self.max_depth is not None and depth >= self.max_depth):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node

        node.feature, node.threshold = split
        goes_left = X[:, node.feature] < node.threshold
        node.left = self._grow(X[goes_left], y[goes_left], depth + 1)
        node.right = self._grow(X[~goes_left], y[~goes_left], depth + 1)
        return node

    def _path(self, row) -> list[Node]:
        path = [self.root]
        while not path[-1].is_leaf:
            node = path[-1]
            path.append(node.left if row[node.feature] < node.threshold else node.right)
        return path

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._path(row)[-1].probability for row in X])

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class RandomForest:
    def __init__(self, n_trees=100, max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", random_state=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.trees: list[DecisionTree] = []

    def fit(self, X, y) -> "RandomForest":
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        max_features = self.max_features
        if max_features == "sqrt":
            max_features = max(1, int(np.sqrt(X.shape[1])))

        self.trees = []
        for _ in range(self.n_trees):
            sample = rng.integers(0, len(y), size=len(y))  # with replacement
            tree = DecisionTree(self.max_depth, self.min_samples_leaf, max_features, rng)
            self.trees.append(tree.fit(X[sample], y[sample]))
        return self

    def predict_proba(self, X):
        """Average probability of class 1 over the trees."""
        return np.mean([tree.predict_proba(X) for tree in self.trees], axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
