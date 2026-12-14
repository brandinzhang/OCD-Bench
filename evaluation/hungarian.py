import numpy as np
from scipy.optimize import linear_sum_assignment


def assignment(matrix):
    if not matrix.size:
        return np.array([], dtype=int), np.array([], dtype=int)
    return linear_sum_assignment(matrix.max() - matrix)


def matched_hits(truth, pred):
    if not len(truth):
        return np.empty(0, dtype=bool)
    # Preserve the historical predicted-row / true-column orientation and ID order.
    true_labels, y = np.unique(truth, return_inverse=True)
    pred_labels, p = np.unique(pred, return_inverse=True)
    table = np.zeros((len(pred_labels), len(true_labels)), dtype=int)
    np.add.at(table, (p, y), 1)
    row, col = assignment(table)
    mapping = np.full(len(pred_labels), -1, dtype=int)
    mapping[row] = col
    return mapping[p] == y


def legacy_strict_hits(truth, pred, k):
    """Reproduce the old square contingency assignment, including SciPy ties."""
    size = int(max(truth.max(), pred.max())) + 1
    if size > 2048:
        # A compact solution suffices if all optimal matchings have the same
        # number of old hits. Lexicographically minimize/maximize that count.
        labels, y = np.unique(truth, return_inverse=True)
        codes, p = np.unique(pred, return_inverse=True)
        table = np.zeros((len(codes), len(labels)), dtype=np.int64)
        np.add.at(table, (p, y), 1)
        old = table * (labels < k)
        primary = table * (len(truth) + 1)
        lo = assignment(primary - old)
        hi = assignment(primary + old)
        if old[lo].sum() == old[hi].sum():
            mapping = np.full(len(codes), -1, dtype=int)
            mapping[hi[0]] = hi[1]
            return mapping[p] == y

    # Subtracting the same constant from every cost preserves all reduced-cost
    # comparisons in the integer assignment. Unobserved cells can stay zero.
    def solve(cost):
        np.add.at(cost, (pred, truth), -1.0)
        row, column = linear_sum_assignment(cost)
        return column[pred] == truth  # square assignment returns every row in order

    if size <= 2048:
        return solve(np.zeros((size, size), dtype=np.float64))
    # Only observed cells dirty pages in this sparse temporary file. SciPy reads
    # a contiguous float64 matrix without materializing a dense second copy.
    import tempfile

    with tempfile.TemporaryFile() as file:
        file.truncate(size * size * 8)
        cost = np.memmap(file, dtype=np.float64, mode="r+", shape=(size, size))
        try:
            return solve(cost)
        finally:
            del cost


def comparisons(truth, pred, k):
    old = truth < k
    hits = legacy_strict_hits(truth, pred, k)
    greedy = np.zeros_like(old)
    for mask in (old, ~old):
        greedy[mask] = matched_hits(truth[mask], pred[mask])
    return {
        f"{method}_{group}": float(values[mask].mean()) if mask.any() else 0.0
        for method, values in (("strict", hits), ("greedy", greedy))
        for group, mask in (("all", np.ones_like(old)), ("old", old), ("new", ~old))
    }
