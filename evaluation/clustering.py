from collections import Counter
from .semantic import harmonic


def novel_b3(y, p, k):
    truth = Counter(int(t) for t in y if t >= k)
    predicted = Counter(int(v) for v in p if v >= k)
    cells = Counter((int(t), int(v)) for t, v in zip(y, p) if t >= k and v >= k)
    union = int(((y >= k) | (p >= k)).sum())
    precision = sum(n * n / predicted[v] for (t, v), n in cells.items()) / union if union else 0.0
    recall = sum(n * n / truth[t] for (t, v), n in cells.items()) / union if union else 0.0
    return dict(
        b3_precision=precision,
        b3_recall=recall,
        b3_f1=harmonic(precision, recall),
        num_novel_clusters=len(predicted),
    )
