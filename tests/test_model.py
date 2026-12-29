import json

import numpy as np
import pytest

from loan_approval import train
from loan_approval.features import FEATURES, fill_missing, fill_values
from loan_approval.forest import DecisionTree, RandomForest


@pytest.fixture(scope="module")
def data():
    _, X, y = train.load_data()
    return fill_missing(X, fill_values(X)), y


@pytest.fixture(scope="module")
def shipped():
    return RandomForest.load(train.MODEL)[0]


def test_tree_learns_a_rule_that_needs_two_splits():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5)
    y = X[:, 0] & X[:, 1]
    assert (DecisionTree().fit(X, y).predict(X) == y).all()


def test_tree_respects_its_limits(data):
    X, y = data

    def walk(node, depth=0):
        yield depth
        if not node.is_leaf:
            yield from walk(node.left, depth + 1)
            yield from walk(node.right, depth + 1)

    tree = DecisionTree(max_depth=3, min_samples_leaf=20).fit(X, y)
    assert max(walk(tree.root)) == 3
    leaves = [id(tree._path(row)[-1]) for row in X]
    assert min(leaves.count(leaf) for leaf in set(leaves)) >= 20


def test_forest_has_the_requested_number_of_trees(data):
    X, y = data
    assert len(RandomForest(7, max_depth=2).fit(X, y).trees) == 7


def test_same_seed_gives_the_same_forest(data):
    X, y = data
    a, b = (RandomForest(5, max_depth=4, random_state=1).fit(X, y) for _ in range(2))
    assert (a.predict_proba(X) == b.predict_proba(X)).all()


def test_saved_forest_predicts_the_same(data, tmp_path):
    X, y = data
    forest = RandomForest(5, max_depth=4, random_state=1).fit(X, y)
    forest.save(tmp_path / "forest.json", features=FEATURES)
    loaded, metadata = RandomForest.load(tmp_path / "forest.json")
    assert (loaded.predict_proba(X) == forest.predict_proba(X)).all()
    assert metadata["features"] == FEATURES


def test_explanation_adds_up_to_the_prediction(data, shipped):
    X, _ = data
    for row in X[:50]:
        base, contributions = shipped.explain(row)
        assert base + contributions.sum() == pytest.approx(shipped.predict_proba([row])[0])


@pytest.mark.parametrize("feature", FEATURES)
def test_every_answer_can_change_a_prediction(data, shipped, feature):
    """The original app collected 11 answers and ignored 6 of them."""
    X, _ = data
    i = FEATURES.index(feature)
    low, high = X.copy(), X.copy()
    low[:, i], high[:, i] = X[:, i].min(), X[:, i].max()
    assert not np.allclose(shipped.predict_proba(low), shipped.predict_proba(high))


def test_fill_values_use_mode_and_median():
    X = np.zeros((3, len(FEATURES)))
    X[:, FEATURES.index("Married")] = [1, 1, np.nan]
    X[:, FEATURES.index("LoanAmount")] = [100, np.nan, 300]
    fills = fill_values(X)
    assert fills[FEATURES.index("Married")] == 1
    assert fills[FEATURES.index("LoanAmount")] == 200


def test_shipped_model_matches_the_training_code_and_its_published_score(shipped):
    _, X, y = train.load_data()
    rows, test = train.split(y)
    fills = fill_values(X[rows])
    X_test = fill_missing(X[test], fills)

    retrained = train.make_model("Random forest (from scratch)")
    retrained.fit(fill_missing(X[rows], fills), y[rows])
    assert np.allclose(retrained.predict_proba(X_test), shipped.predict_proba(X_test))

    models = {m["name"]: m for m in json.loads(train.METRICS.read_text())["models"]}
    published = models["Random forest (from scratch)"]
    assert (shipped.predict(X_test) == y[test]).mean() == pytest.approx(
        published["test"]["accuracy"], abs=1e-4)
    assert published["cv"]["accuracy"] > models["Always approve"]["cv"]["accuracy"] + 0.05
