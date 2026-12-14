import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from evaluation.hungarian import comparisons, legacy_strict_hits


def square_oracle(y, p):
    size = max(y.max(), p.max()) + 1
    table = np.zeros((size, size), dtype=int)
    np.add.at(table, (p, y), 1)
    _, mapping = linear_sum_assignment(table.max() - table)
    return mapping[p] == y


@pytest.mark.parametrize("seed", [7, 13, 41])
def test_square_ties_with_missing_ids(seed):
    rng = np.random.RandomState(seed)
    for _ in range(90):
        truth = rng.choice([0, 1, 2, 5, 7], 20)
        pred = rng.choice([0, 3, 4, 5, 8, 11], 20)
        expected = square_oracle(truth, pred)
        assert np.array_equal(legacy_strict_hits(truth, pred, 3), expected)
        result = comparisons(truth, pred, 3)
        assert result["strict_old"] == expected[truth < 3].mean()


def test_sparse_ids_unambiguous_and_ambiguous():
    for y, p in (([0, 0, 1], [3000, 3000, 0]), ([0, 1], [2049, 2049])):
        y, p = np.array(y), np.array(p)
        observed = legacy_strict_hits(y, p, 1)
        expected = square_oracle(y, p)
        assert all(observed[y == label].sum() == expected[y == label].sum() for label in (0, 1))
