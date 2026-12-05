"""Synthetic microscopy videos with exact ground-truth tracks.

Four regimes loosely modelled on the datasets in the RIPPLE paper:

  pinned  - tethered tissue, small periodic contraction (easy for optical flow)
  neural  - dense GCaMP-like blobs that blink, in smoothly deforming tissue
  freely  - whole animal swims: sudden contraction pulses, big jumps + rotation
  sperm   - small fast particles on circular, wobbling paths over static background

These are NOT the paper's data. They exist so both trackers can be compared on
identical inputs with known answers. Real-data performance must be checked
separately.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class SynthVideo:
    name: str
    frames: np.ndarray            # (T, H, W) float32 in [0, 1]
    tracks: np.ndarray            # (N, T, 2) float32 ground-truth (x, y)
    object_radius: float          # approximate blob radius in px
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def _texture(rng, H, W, scales=(12, 4), amps=(1.0, 0.5)):
    tex = np.zeros((H, W), np.float32)
    for s, a in zip(scales, amps):
        tex += a * gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), s)
    tex -= tex.min()
    tex /= tex.max() + np.float32(1e-8)
    return tex


def _render_blobs(H, W, xy, sigma, amp):
    """Render isotropic gaussians at sub-pixel positions (vectorised by tile)."""
    img = np.zeros((H, W), np.float32)
    r = int(np.ceil(3.5 * float(np.max(sigma))))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    sig = np.broadcast_to(np.asarray(sigma, np.float32), (len(xy),))
    for (x, y), s, a in zip(xy, sig, amp):
        cx, cy = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - np.floor(x), y - np.floor(y)  # keeps the dtype of x and y
        g = a * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (np.float32(2) * s * s))
        x0, x1 = cx - r, cx + r + 1
        y0, y1 = cy - r, cy + r + 1
        gx0, gy0 = max(0, -x0), max(0, -y0)
        gx1 = g.shape[1] - max(0, x1 - W)
        gy1 = g.shape[0] - max(0, y1 - H)
        if gx1 <= gx0 or gy1 <= gy0:
            continue
        img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] += g[gy0:gy1, gx0:gx1]
    return img


def _noise(rng, img, photons, read):
    img = np.clip(img, 0, None)
    shot = rng.poisson(img * photons).astype(np.float32) / photons
    return shot + rng.normal(0, read, img.shape).astype(np.float32)


def _finish(frames):
    frames = np.asarray(frames, np.float32)
    # NumPy 1 returns float64 percentiles of float32 data; NumPy 2 returns float32.
    lo, hi = np.float32(np.percentile(frames, 0.1)), np.float32(np.percentile(frames, 99.9))
    return np.clip((frames - lo) / (hi - lo + np.float32(1e-8)), 0, 1).astype(np.float32)


class _Warp:
    """Backward map W_t: image coords x -> tissue coords u (global + nonrigid)."""

    def __init__(self, rng, H, W, T, trans, rot, scale, n_modes, mode_amp, mode_period):
        self.c = np.array([W / 2, H / 2], np.float32)
        self.trans, self.rot, self.scale = trans, rot, scale
        k = rng.uniform(2 * np.pi / 180, 2 * np.pi / 70, (n_modes, 2)) * rng.choice([-1, 1], (n_modes, 2))
        self.k = k.astype(np.float32)
        self.phi = rng.uniform(0, 2 * np.pi, n_modes).astype(np.float32)
        d = rng.standard_normal((n_modes, 2)).astype(np.float32)
        self.dir = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.amp = mode_amp
        self.tphase = rng.uniform(0, 2 * np.pi, n_modes)
        self.period = rng.uniform(0.7, 1.3, n_modes) * mode_period

    def backward(self, t, x):
        """x: (..., 2) image coords -> tissue coords."""
        th, s = self.rot[t], self.scale[t]
        R = np.array([[np.cos(-th), -np.sin(-th)], [np.sin(-th), np.cos(-th)]], np.float32)
        u = ((x - self.c - self.trans[t]) @ R.T).astype(np.float64) / s + self.c  # s is float64
        a = self.amp * np.sin(2 * np.pi * t / self.period + self.tphase).astype(np.float32)
        ph = u @ self.k.T + self.phi                       # (..., M)
        u = u + (np.sin(ph) * a) @ self.dir
        return u

    def forward(self, t, u, iters=30):
        """Invert backward() by fixed-point iteration."""
        x = u.copy()
        for _ in range(iters):
            x = x - (self.backward(t, x) - u) * self.scale[t]
        return x


def _tissue_video(rng, H, W, T, warp, n_blobs, blob_sigma, blink, photons, read,
                  tex_amp, margin):
    tex = _texture(rng, H * 2, W * 2)                    # oversized tissue canvas
    off = np.array([W / 2, H / 2], np.float32)           # canvas offset
    u_blobs = rng.uniform([0, 0], [W, H], (n_blobs, 2)).astype(np.float32)
    base = rng.uniform(0.5, 1.0, n_blobs).astype(np.float32)
    sig = rng.uniform(0.85, 1.15, n_blobs).astype(np.float32) * blob_sigma

    # GCaMP-like transients
    act = np.zeros((T, n_blobs), np.float32)
    if blink > 0:
        for i in range(n_blobs):
            for t0 in np.flatnonzero(rng.random(T) < blink):
                tt = np.arange(T - t0)
                act[t0:, i] += rng.uniform(0.8, 2.0) * np.exp(-tt / rng.uniform(4, 12)) * (1 - np.exp(-tt / 1.5))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grid = np.stack([xx, yy], -1)
    frames, pos = [], np.zeros((T, n_blobs, 2), np.float32)
    for t in range(T):
        u = warp.backward(t, grid) + off
        bg = map_coordinates(tex, [u[..., 1], u[..., 0]], order=1, mode="reflect")
        x = warp.forward(t, u_blobs)
        pos[t] = x
        amp = base * (0.3 + act[t]) if blink > 0 else base
        img = tex_amp * bg + _render_blobs(H, W, x, sig, amp)
        frames.append(_noise(rng, img, photons, read))

    inside = np.all((pos[..., 0] > margin) & (pos[..., 0] < W - margin) &
                    (pos[..., 1] > margin) & (pos[..., 1] < H - margin), axis=0)
    return _finish(frames), pos, inside


def _pick_tracks(rng, pos, ok, n):
    idx = np.flatnonzero(ok)
    if len(idx) < n:
        raise RuntimeError("not enough valid tracks; try another seed")
    pick = rng.choice(idx, n, replace=False)
    return np.transpose(pos[:, pick], (1, 0, 2)).astype(np.float32)


# ----------------------------------------------------------------------------
# regimes
# ----------------------------------------------------------------------------

def make_pinned(seed=0, T=200, H=256, W=256, n_tracks=8):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    trans = np.stack([1.5 * np.sin(2 * np.pi * t / 90), 1.0 * np.sin(2 * np.pi * t / 70)], 1).astype(np.float32)
    rot = 0.01 * np.sin(2 * np.pi * t / 120)
    scale = 1 + 0.03 * np.sin(2 * np.pi * t / 40)
    warp = _Warp(rng, H, W, T, trans, rot, scale, 3, 2.0, 50)
    frames, pos, ok = _tissue_video(rng, H, W, T, warp, 60, 2.5, 0.0, 400, 0.02, 0.5, 20)
    return SynthVideo("pinned", frames, _pick_tracks(rng, pos, ok, n_tracks), 3.5)


def make_neural(seed=0, T=200, H=256, W=256, n_tracks=8):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    drift = np.cumsum(rng.normal(0, 0.6, (T, 2)), 0)
    drift = gaussian_filter(drift, (6, 0)).astype(np.float32)
    rot = 0.03 * np.sin(2 * np.pi * t / 150)
    scale = 1 + 0.06 * np.sin(2 * np.pi * t / 55)
    warp = _Warp(rng, H, W, T, drift, rot, scale, 4, 4.0, 35)
    frames, pos, ok = _tissue_video(rng, H, W, T, warp, 180, 2.2, 0.02, 120, 0.04, 0.35, 20)
    return SynthVideo("neural", frames, _pick_tracks(rng, pos, ok, n_tracks), 3.0)


def make_freely(seed=0, T=200, H=256, W=256, n_tracks=8):
    rng = np.random.default_rng(seed)
    # swim pulses: every ~30 frames a 5-frame contraction with a big jump
    period = 30
    trans = np.zeros((T, 2), np.float32)
    rot = np.zeros(T, np.float32)
    scale = np.ones(T, np.float32)
    v = np.zeros(2, np.float32)
    heading = rng.uniform(0, 2 * np.pi)
    th = 0.0
    for t in range(1, T):
        ph = t % period
        if ph == 0:
            heading += rng.normal(0, 1.2)
        if ph < 5:
            v = 7.0 * np.array([np.cos(heading), np.sin(heading)], np.float32)
            th += rng.normal(0, 0.03)
        else:
            v *= 0.75
        p = trans[t - 1] + v
        trans[t] = np.clip(p, -45, 45)                   # keep animal roughly in view
        rot[t] = th
        scale[t] = 1 - 0.12 * np.sin(np.pi * ph / 5) if ph < 5 else 1.0
    warp = _Warp(rng, H, W, T, trans, rot, scale, 3, 3.0, 30)
    frames, pos, ok = _tissue_video(rng, H, W, T, warp, 90, 2.5, 0.01, 150, 0.03, 0.45, 15)
    return SynthVideo("freely", frames, _pick_tracks(rng, pos, ok, n_tracks), 3.5)


def make_sperm(seed=0, T=200, H=256, W=256, n_tracks=8, n_particles=18):
    rng = np.random.default_rng(seed)
    bg = 0.35 * _texture(rng, H, W, (20, 6), (1.0, 0.4))
    pos = np.zeros((T, n_particles, 2), np.float32)
    for i in range(n_particles):
        R = rng.uniform(28, 55)
        c = rng.uniform(R + 18, [W - R - 18, H - R - 18])
        speed = rng.uniform(4.0, 7.0)                    # px / frame along the circle
        w = speed / R * rng.choice([-1, 1])
        a0 = rng.uniform(0, 2 * np.pi)
        wob_a, wob_p = rng.uniform(1.0, 2.5), rng.uniform(3, 6)
        drift = rng.normal(0, 0.15, 2)
        for t in range(T):
            a = a0 + w * t
            r = R + wob_a * np.sin(2 * np.pi * t / wob_p)
            pos[t, i] = c + drift * t + r * np.array([np.cos(a), np.sin(a)])
    amp = rng.uniform(0.6, 1.0, n_particles)
    frames = []
    for t in range(T):
        img = bg + _render_blobs(H, W, pos[t], 1.6, amp)
        # faint motion-blurred tail opposite to direction of travel
        tail = pos[t] - 0.5 * (pos[min(t + 1, T - 1)] - pos[t])
        img += _render_blobs(H, W, tail, 2.2, 0.25 * amp)
        frames.append(_noise(rng, img, 60, 0.05))
    ok = np.all((pos[..., 0] > 12) & (pos[..., 0] < W - 12) & (pos[..., 1] > 12) & (pos[..., 1] < H - 12), 0)
    return SynthVideo("sperm", _finish(frames), _pick_tracks(rng, pos, ok, n_tracks), 2.5)


REGIMES = {"pinned": make_pinned, "neural": make_neural, "freely": make_freely, "sperm": make_sperm}


def make(name, seed=0, **kw):
    return REGIMES[name](seed=seed, **kw)
