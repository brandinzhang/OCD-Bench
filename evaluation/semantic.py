import numpy as np


def harmonic(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def old_f1(y, p, k):
    tp = np.bincount(y[(y == p) & (y < k)], minlength=k)
    denom = np.bincount(y[y < k], minlength=k) + np.bincount(p[p < k], minlength=k)
    return float(np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0).mean())
