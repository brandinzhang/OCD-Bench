import numpy as np
from .hungarian import assignment
from .semantic import harmonic


def prefix_scores(y, p, k, interval=1):
    """Exact at sampled prefixes, right-endpoint integration over actual block widths."""
    if not isinstance(interval, int) or interval < 1:
        raise ValueError("aauc_interval must be a positive integer")
    novel = (y >= k) & (p >= k)
    true_labels = np.unique(y[novel])
    pred_labels = np.unique(p[novel])
    # Empty future rows/columns have zero weight and cannot alter the score.
    matrix = np.zeros((len(true_labels), len(pred_labels)), dtype=np.int64)
    row_id = {int(c): i for i, c in enumerate(true_labels)}
    col_id = {int(c): i for i, c in enumerate(pred_labels)}
    old_union = new_union = old_correct = matched = previous = 0
    matched_pairs = set()
    dirty = False
    areas = np.zeros(2)
    curve = []
    for t, (target, prediction) in enumerate(zip(y, p), 1):
        old, known = target < k, prediction < k
        old_union += int(old or known)
        new_union += int(not old or not known)
        old_correct += int(old and target == prediction)
        if not old and not known:
            pair = (row_id[target], col_id[prediction])
            matrix[pair] += 1
            if pair in matched_pairs and not dirty:
                matched += 1  # optimality preserved by incrementing a matched cell
            else:
                dirty = True
        if t % interval and t != len(y):
            continue
        if dirty:
            r, c = assignment(matrix)
            matched = int(matrix[r, c].sum())
            matched_pairs = set(zip(r, c))
            dirty = False
        a = old_correct / old_union if old_union else 0.0
        b = matched / new_union if new_union else 0.0
        areas += (t - previous) * np.array([a, b])
        previous = t
        curve.append((t, a, b, areas[0] / t, areas[1] / t, harmonic(areas[0] / t, areas[1] / t)))
    a, b = areas / max(1, len(y))
    weight = float((y < k).mean()) if len(y) else 0.0
    return (
        dict(
            aauc_old=a,
            aauc_new=b,
            aauc_h=harmonic(a, b),
            aauc_avg=weight * a + (1 - weight) * b,
            aauc_interval=interval,
        ),
        curve,
    )
