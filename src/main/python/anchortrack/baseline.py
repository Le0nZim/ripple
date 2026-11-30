"""Faithful port of RIPPLE's CPU interpolation (`segment_flow_blend` in
src/main/python/tracking_server.py, commit of 2026-10-07), kept as the
reference to beat. Nearest-pixel flow lookup and the backward pass that
subtracts forward flow are reproduced on purpose, including their quirks.
"""
from __future__ import annotations

import numpy as np


def ripple_flow_blend(flows: np.ndarray, anchors) -> np.ndarray:
    Tm1, H, W, _ = flows.shape
    T = Tm1 + 1
    out = np.zeros((T, 2), np.float32)
    if not anchors:
        return out
    anchors = sorted({(int(t), float(x), float(y)) for t, x, y in anchors})

    def f(t, x, y):
        return flows[t, int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))]

    for (t0, x0, y0), (t1, x1, y1) in zip(anchors[:-1], anchors[1:]):
        n = t1 - t0 + 1
        fw = np.zeros((n, 2), np.float32)
        p = np.array([x0, y0], np.float32)
        for i, t in enumerate(range(t0, t1 + 1)):
            fw[i] = p
            if t < t1:
                p = p + f(t, *p)
        bw = np.zeros((n, 2), np.float32)
        p = np.array([x1, y1], np.float32)
        for t in range(t1, t0 - 1, -1):
            bw[t - t0] = p
            if t > t0:
                p = p - f(t - 1, *p)
        a = np.linspace(0, 1, n)[:, None]
        out[t0:t1 + 1] = (1 - a) * fw + a * bw

    t, x, y = anchors[0]
    p = np.array([x, y], np.float32)
    for s in range(t - 1, -1, -1):
        p = p - f(s, *p)
        out[s] = p
    t, x, y = anchors[-1]
    p = np.array([x, y], np.float32)
    for s in range(t, T):
        out[s] = p
        if s < T - 1:
            p = p + f(s, *p)
    return out


def flow_blend_disagreement(flows: np.ndarray, anchors) -> np.ndarray:
    """Per-frame |forward - backward| inside each segment: a simple, fair
    'where to click next' signal for the baseline (RIPPLE itself has no
    suggestion feature that I found; users scrub the video)."""
    Tm1, H, W, _ = flows.shape
    T = Tm1 + 1
    score = np.zeros(T, np.float32)
    anchors = sorted({(int(t), float(x), float(y)) for t, x, y in anchors})

    def f(t, x, y):
        return flows[t, int(np.clip(round(y), 0, H - 1)), int(np.clip(round(x), 0, W - 1))]

    for (t0, x0, y0), (t1, x1, y1) in zip(anchors[:-1], anchors[1:]):
        n = t1 - t0 + 1
        fw = np.zeros((n, 2)); bw = np.zeros((n, 2))
        p = np.array([x0, y0])
        for i, t in enumerate(range(t0, t1 + 1)):
            fw[i] = p
            if t < t1:
                p = p + f(t, *p)
        p = np.array([x1, y1])
        for t in range(t1, t0 - 1, -1):
            bw[t - t0] = p
            if t > t0:
                p = p - f(t - 1, *p)
        score[t0:t1 + 1] = np.linalg.norm(fw - bw, axis=1)
    # one-sided tails: uncertainty grows with distance from the anchor
    tf, tl = anchors[0][0], anchors[-1][0]
    score[:tf] = np.arange(tf, 0, -1) * 1.0
    score[tl + 1:] = np.arange(1, T - tl) * 1.0
    for t, _, _ in anchors:
        score[t] = -np.inf
    return score
