"""Average point precision (APP), identical to RIPPLE's paper_code/common/ripple_io.py."""
import numpy as np

THRESHOLDS = (1, 2, 4, 8, 16)


def app(gt: np.ndarray, pred: np.ndarray, thresholds=THRESHOLDS) -> float:
    """Fraction of frames within tau px, averaged over tau in {1,2,4,8,16}. Returns 0..1."""
    d = np.linalg.norm(np.asarray(gt, float) - np.asarray(pred, float), axis=-1)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0
    return float(np.mean([np.mean(d <= t) for t in thresholds]))
