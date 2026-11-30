"""Dense optical flow (OpenCV DIS, same preset RIPPLE uses in CPU mode)."""
from __future__ import annotations

import cv2
import numpy as np


def to_uint8(frames: np.ndarray) -> np.ndarray:
    if frames.dtype == np.uint8:
        return frames
    f = frames.astype(np.float32)
    if f.max() > 1.0:
        lo, hi = np.percentile(f, 0.1), np.percentile(f, 99.9)
        f = np.clip((f - lo) / (hi - lo + 1e-8), 0, 1)
    return (f * 255).astype(np.uint8)


def dis_flow(frames: np.ndarray, preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) -> np.ndarray:
    """Forward flow, flows[t] maps frame t -> t+1. Shape (T-1, H, W, 2), (dx, dy)."""
    v = to_uint8(frames)
    dis = cv2.DISOpticalFlow_create(preset)
    T, H, W = v.shape
    out = np.empty((T - 1, H, W, 2), np.float32)
    for t in range(T - 1):
        out[t] = dis.calc(v[t], v[t + 1], None)
    return out


def sample_flow(flow_t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear lookup of one flow field at float positions xy (N, 2)."""
    H, W = flow_t.shape[:2]
    x = np.clip(xy[:, 0], 0, W - 1.001)
    y = np.clip(xy[:, 1], 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    f00 = flow_t[y0, x0]
    f01 = flow_t[y0, x0 + 1]
    f10 = flow_t[y0 + 1, x0]
    f11 = flow_t[y0 + 1, x0 + 1]
    return (f00 * (1 - fx) * (1 - fy) + f01 * fx * (1 - fy) + f10 * (1 - fx) * fy + f11 * fx * fy)
