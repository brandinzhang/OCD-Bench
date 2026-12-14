from dataclasses import dataclass
from math import isfinite


@dataclass
class EarlyStopping:
    min_epochs: int = 20
    patience: int = 4
    min_delta: float = 0.002
    best_score: float = -1.0
    best_epoch: int = 0
    patience_reference: float = -1.0
    wait: int = 0
    stopped: bool = False

    def observe(self, epoch, score):
        if self.stopped:
            raise RuntimeError("candidate has already stopped")
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("validation AAUC-H must be finite in [0,1]")
        best = score > self.best_score
        if best:
            self.best_score, self.best_epoch = score, epoch
        if score > self.patience_reference + self.min_delta:
            self.patience_reference, self.wait = score, 0
        else:
            self.wait += 1
        self.stopped = epoch >= self.min_epochs and self.wait >= self.patience
        return best
