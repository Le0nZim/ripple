"""RIPTIDE: Robust Interpolation of Point Tracks via Image-Driven Evidence.

A correction style for RIPPLE. Full-Blend fills the frames between two clicks by pushing the point along
the optical flow from both clicks and cross-fading the two paths; nothing looks at the image again, so the
path drifts until the next click. RIPTIDE keeps the flow as its motion model and adds the evidence the
image and the clicks themselves carry:

1. Pattern lock. Every click stores a small template of what was clicked. Its size comes from the scale
   of the structure under the click (strongest normalised Laplacian-of-Gaussian), and it is the mean of
   the clicked patch and its rotation average, so it re-centres on the object and tolerates rotation.
   A chain leaves each click in both directions: at every frame it predicts with the flow, then moves to
   the best template match near the prediction (ZNCC against a quadratic penalty on the offset). The
   chain cannot drift while the object is recognisable. When the match is poor it looks further out, and
   when nothing matches it coasts on the flow and remembers that it did.

2. Flow trust learned from the clicks. How far plain flow misses the next click gives the per-frame
   scale of the flow error on this track. It sets how far from the prediction a chain may look, so fast
   or erratic objects get a wide search and slow ones a narrow one, with no setting to tune.

3. Splice. Between two clicks the forward chain and the backward chain are joined by one hand-over.
   Its time has a posterior: likely where the chains agree, and, where they do not, where each chain has
   had the cleaner run. The result is the posterior mean. With no information this is exactly the
   linear cross-fade of Full-Blend; with agreement in one place it is a clean switch there.

4. Bridging. On tracks whose flow is unreliable, a segment whose chains never meet is bridged by a
   small Viterbi pass over appearance peaks between the two chains.

5. Fall-back. If on a track plain flow predicts the user's clicks at least as well as the template
   chains (large deforming cells, featureless points), that track is solved with flow alone, which is
   Full-Blend with sub-pixel flow sampling.

Every chain is cached under the click it starts from, so a new click only computes the two chains that
leave it. The per-frame expected error that falls out of the splice also names the frame most worth
checking next.

Coordinates are (x, y) in video pixels with pixel centres at integers. Needs numpy and OpenCV only.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import cv2
import numpy as np

METHOD_ID = "riptide"
_LOG_SIGMAS = (1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0)
_NMS_KERNEL = np.ones((5, 5), np.uint8)
_GRAY_WEIGHTS = np.full((1, 3), 1.0 / 3.0, np.float32)     # channel mean, as RIPPLE's video accessor


class Params:
    """Tuning constants. The defaults were chosen on 20 datasets with ground truth (RIPPLE's paper data,
    Cell Tracking Challenge sequences, synthetic scenes); results move little when any one is halved or
    doubled."""

    def __init__(self, **overrides):
        # template
        self.k_r = 1.4            # template half-size = k_r * object radius (px)
        self.r_min, self.r_max = 2, 16
        # chain step
        self.sigma0 = 2.0         # px; default scale of the flow-prediction error
        self.levels = (2.0, 4.0, 8.0, 16.0)   # allowed calibrated scales (coarse steps keep caches valid)
        self.calibrate = True     # learn the scale per track from how far plain flow misses the next click
        self.adapt = True         # let a chain's scale follow the offsets it has needed
        self.sigma_min, self.sigma_max = 1.5, 12.0
        self.beta = 0.15          # rate of the running offset variance
        self.gamma = 1.6          # scale = gamma * rms offset
        self.w_app = 2.0          # weight of ZNCC against the offset penalty
        self.z_min = 0.3          # ZNCC needed to accept a match ...
        self.z_noise = 3.0        # ... and at least z_noise / sqrt(pixels in the template)
        self.wide = (2.5, 6.0)    # wider searches (multiples of the scale) tried when the match is poor
        self.rho = 0.75           # "poor" = ZNCC below rho * the chain's usual ZNCC
        self.psr_min = 4.5        # a wide match must stand this many SDs above its search map
        self.wide_margin = 0.1    # ... and beat any other peak of that map by this much ZNCC
        self.r_search_max = 16    # px; no search reaches further than this from the prediction
        self.zref_rate = 0.1      # rate of the running "usual ZNCC"
        # hazards (per step, in nats) that say a chain may have left the object
        self.h_lost = 1.0         # no acceptable match (the chain coasts on flow)
        self.h_weak = 2.0         # match weaker than usual (scaled by how much)
        self.h_wide = 0.5         # match found only by a wide search
        # splice
        self.delta = 1.5          # px; chains closer than this agree
        self.eps = 1e-3           # weight of a hand-over where the chains disagree
        # plain-flow fall-back
        self.flow_penalty = 0.5   # px; per segment, flow chains must come this much closer to replace guided
        self.fam_ratio = 0.95     # track falls back when guided misses the clicks more than this x flow's miss
        self.fam_n0 = 1.0         # weight of the prior "both are equally good"
        self.fam_tau = 1.5        # px; segments where both land this close to the click are no evidence
        self.fam_min = 2          # informative segments needed before a track may fall back
        # bridging
        self.gap_level = 4.0      # only on tracks whose calibrated flow scale is at least this
        self.gap_d = 3.0          # px; chains this far apart over the hand-over zone leave a gap
        self.gap_radius = 20      # px; search radius around the spliced path
        self.gap_peaks = 6        # appearance peaks kept per frame
        self.gap_sigma = 3.0      # px at the default scale; flow-residual scale in the Viterbi pass
        self.gap_cap = 4.5        # truncation of the flow-residual cost
        self.gap_jump = 0.04      # cost per px moved against the flow
        self.gap_z = 0.3          # ZNCC a peak needs
        # expected error (for "check this frame next")
        self.u_lost = 3.0         # error of a chain that has lost the object, in units of the flow scale
        self.u_drift = 0.15       # drift per sqrt(frame) from a click, in units of the flow scale
        # cache limits
        self.max_chain_steps = 600_000   # cached chain positions over all chains (about 80 MB)
        self.max_segments = 8000
        for key, value in overrides.items():
            if not hasattr(self, key):
                raise TypeError(f"unknown RIPTIDE parameter: {key}")
            setattr(self, key, value)


# --------------------------------------------------------------------------------------------- clip access
class Clip:
    """Frames and optical flow of one clip.

    read_window(t, y0, y1, x0, x1) returns the grayscale pixels of frame t in that in-bounds rectangle
    (any numeric dtype). flows is (T-1, h, w, 2) with vectors already in video pixels; the grid may be
    coarser than the video (flow_scale video pixels per grid cell).
    """

    def __init__(self, n_frames, height, width, read_window, flows, flow_scale=1.0):
        self.T, self.H, self.W = int(n_frames), int(height), int(width)
        self._read = read_window
        self.flows = flows.get_raw() if hasattr(flows, "get_raw") else flows
        if self.flows.ndim != 4 or self.flows.shape[-1] != 2:
            raise ValueError(f"flow must be (T-1, h, w, 2), got {self.flows.shape}")
        if self.flows.shape[0] != self.T - 1:
            raise ValueError(f"Flow has {self.flows.shape[0]} steps but the clip has {self.T} frames")
        self.fh, self.fw = int(self.flows.shape[1]), int(self.flows.shape[2])
        self.s = float(flow_scale)
        self._fx_max = max(0.0, self.fw - 1.001)
        self._fy_max = max(0.0, self.fh - 1.001)

    @classmethod
    def from_array(cls, frames, flows, flow_scale=1.0):
        """Clip over a (T, H, W) or (T, H, W, C) array (or memmap) of frames."""
        if frames.ndim not in (3, 4):
            raise ValueError(f"RIPTIDE needs (T, H, W) or (T, H, W, C) frames, got shape {frames.shape}")
        return cls(frames.shape[0], frames.shape[1], frames.shape[2],
                   lambda t, y0, y1, x0, x1: frames[t, y0:y1, x0:x1], flows, flow_scale)

    @classmethod
    def from_accessor(cls, accessor, height, width, flows, flow_scale=1.0):
        """Clip over RIPPLE's video accessor (get_patch reads only the requested pixels)."""
        return cls(accessor.shape[0], height, width, accessor.get_patch, flows, flow_scale)

    # ---- flow
    def flow(self, t, x, y):
        """Bilinear flow sample (dx, dy) at one point of frame t."""
        fx = x / self.s
        fy = y / self.s
        if fx < 0.0:
            fx = 0.0
        elif fx > self._fx_max:
            fx = self._fx_max
        if fy < 0.0:
            fy = 0.0
        elif fy > self._fy_max:
            fy = self._fy_max
        x0 = int(fx)
        y0 = int(fy)
        ax = fx - x0
        ay = fy - y0
        q = np.asarray(self.flows[t, y0:y0 + 2, x0:x0 + 2], dtype=np.float32)
        if q.shape[0] == 2 and q.shape[1] == 2:
            v = q.ravel().tolist()
            w00 = (1 - ax) * (1 - ay)
            w01 = ax * (1 - ay)
            w10 = (1 - ax) * ay
            w11 = ax * ay
            return (v[0] * w00 + v[2] * w01 + v[4] * w10 + v[6] * w11,
                    v[1] * w00 + v[3] * w01 + v[5] * w10 + v[7] * w11)
        return float(q[0, 0, 0]), float(q[0, 0, 1])      # flow grid one cell wide or high

    def back_step(self, t, x, y):
        """Position in frame t that flow[t] carries to (x, y) in frame t+1 (fixed-point inversion)."""
        ex, ey = x, y
        for _ in range(3):
            dx, dy = self.flow(t, ex, ey)
            ex, ey = x - dx, y - dy
        return ex, ey

    def flow_many(self, t, pts):
        """Bilinear flow at (K, 2) points of frame t."""
        fx = np.clip(pts[:, 0] / self.s, 0.0, self._fx_max)
        fy = np.clip(pts[:, 1] / self.s, 0.0, self._fy_max)
        x0 = fx.astype(np.intp)
        y0 = fy.astype(np.intp)
        x1 = np.minimum(x0 + 1, self.fw - 1)
        y1 = np.minimum(y0 + 1, self.fh - 1)
        ax = (fx - x0)[:, None].astype(np.float32)
        ay = (fy - y0)[:, None].astype(np.float32)
        field = self.flows[t]
        a = np.asarray(field[y0, x0], np.float32)
        b = np.asarray(field[y0, x1], np.float32)
        c = np.asarray(field[y1, x0], np.float32)
        d = np.asarray(field[y1, x1], np.float32)
        return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay

    # ---- image
    def window(self, t, cx, cy, half):
        """(2*half+1)^2 float32 window centred on integer pixel (cx, cy); edges are replicated."""
        x0, x1, y0, y1 = cx - half, cx + half + 1, cy - half, cy + half + 1
        if x0 >= 0 and y0 >= 0 and x1 <= self.W and y1 <= self.H:
            return self._gray(self._read(t, y0, y1, x0, x1))
        ax0 = min(max(x0, 0), self.W - 1)
        ay0 = min(max(y0, 0), self.H - 1)
        ax1 = max(min(x1, self.W), ax0 + 1)
        ay1 = max(min(y1, self.H), ay0 + 1)
        crop = self._gray(self._read(t, ay0, ay1, ax0, ax1))
        n = 2 * half + 1
        left = min(max(ax0 - x0, 0), n - (ax1 - ax0))      # a window wholly outside repeats the edge pixels
        top = min(max(ay0 - y0, 0), n - (ay1 - ay0))
        return cv2.copyMakeBorder(crop, top, n - (ay1 - ay0) - top, left, n - (ax1 - ax0) - left,
                                  cv2.BORDER_REPLICATE)

    @staticmethod
    def _gray(patch):
        if patch.ndim == 3:
            rgb = np.array(patch[..., :3], dtype=np.float32, order="C")
            if rgb.shape[2] == 3:
                return cv2.transform(rgb, _GRAY_WEIGHTS)
            return np.ascontiguousarray(rgb.mean(axis=-1))
        return np.array(patch, dtype=np.float32, order="C")

    def patch(self, t, x, y, half):
        """(2*half+1)^2 patch centred on the sub-pixel position (x, y)."""
        cx, cy = int(round(x)), int(round(y))
        win = self.window(t, cx, cy, half + 1)
        n = 2 * half + 1
        return cv2.getRectSubPix(win, (n, n), (half + 1 + (x - cx), half + 1 + (y - cy)))


def object_radius(clip, t, x, y):
    """Radius (px) of the blob or ridge under a click.

    Scale of the normalised Laplacian-of-Gaussian response at the click: the smallest scale that is a
    local maximum over scales and at least half as strong as the strongest one, so a small object on a
    large structure is measured as the small object.
    """
    half = 28
    win = clip.window(t, int(round(x)), int(round(y)), half)
    resp = []
    for s in _LOG_SIGMAS:
        lap = cv2.Laplacian(cv2.GaussianBlur(win, (0, 0), s), cv2.CV_32F, ksize=3)
        resp.append(float(lap[half - 1:half + 2, half - 1:half + 2].mean()) * s * s)
    best = max(range(len(resp)), key=lambda k: abs(resp[k]))
    sign = 1.0 if resp[best] >= 0 else -1.0
    u = [sign * v for v in resp]
    for k in range(len(u)):
        left = u[k - 1] if k > 0 else -math.inf
        right = u[k + 1] if k + 1 < len(u) else -math.inf
        if u[k] >= left and u[k] >= right and u[k] >= 0.5 * u[best]:
            best = k
            break
    return _LOG_SIGMAS[best] * math.sqrt(2.0)


def lock_template(patch):
    """Template of a click: mean of the standardised patch and its standardised rotation average.

    The rotation average is the object's radial profile, so the match peaks on the object's centre and
    survives rotation; the plain patch keeps what distinguishes this object from its neighbours.
    Returns None for a patch without contrast (nothing to lock on).
    """
    sd = float(patch.std())
    if not math.isfinite(sd) or sd < 1e-6:
        return None
    n = patch.shape[0]
    c = (n - 1) / 2.0
    acc = np.zeros_like(patch)
    turns = 16
    for k in range(turns):
        rot = cv2.getRotationMatrix2D((c, c), 360.0 * k / turns, 1.0)
        acc += cv2.warpAffine(patch, rot, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    acc /= turns
    sd_iso = float(acc.std())
    a = (patch - patch.mean()) / sd
    if sd_iso < 1e-6:
        return a.astype(np.float32)
    b = (acc - acc.mean()) / sd_iso
    return (0.5 * (a + b)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- chain
class Chain:
    """A point followed frame by frame from one click, forwards or backwards in time.

    guided=False gives the plain flow chain (what Full-Blend integrates). Positions are computed lazily:
    segment(n) extends the chain to n frames from the click and returns that part.
    """

    def __init__(self, clip, params, t0, x0, y0, direction, guided=True, sigma0=None, cancel_check=None):
        self.clip, self.P = clip, params
        self.t0, self.dir = int(t0), int(direction)
        self.cancel_check = cancel_check
        self.sigma0 = float(sigma0 if sigma0 is not None else params.sigma0)
        self.sigma = self.sigma0
        self.var = (self.sigma0 / params.gamma) ** 2
        self.pos = [(float(x0), float(y0))]
        self.hz = [0.0]
        self.tpl = None
        self.r = 0
        if guided:
            radius = object_radius(clip, self.t0, x0, y0)
            self.r = int(min(params.r_max, max(params.r_min, round(params.k_r * radius))))
            self.tpl = lock_template(clip.patch(self.t0, x0, y0, self.r))
            self.zref = 0.8
            self.z_acc = max(params.z_min, params.z_noise / (2 * self.r + 1))
        self.guided = self.tpl is not None
        self._grids = {}

    def _grid(self, R):
        g = self._grids.get(R)
        if g is None:
            a = np.arange(-R, R + 1, dtype=np.float32)
            gx = np.ascontiguousarray(np.broadcast_to(a[None, :], (2 * R + 1, 2 * R + 1)))
            gy = np.ascontiguousarray(np.broadcast_to(a[:, None], (2 * R + 1, 2 * R + 1)))
            g = self._grids[R] = (gx * gx + gy * gy, gx, gy)
        return g

    def _search(self, t, qx, qy, sigma, want_psr=False):
        """Best match around the prediction: (x, y, ZNCC, peak-to-sidelobe ratio)."""
        clip, P = self.clip, self.P
        R = max(1, min(int(P.r_search_max), int(math.ceil(1.5 * sigma))))
        cx, cy = int(round(qx)), int(round(qy))
        z = cv2.matchTemplate(clip.window(t, cx, cy, self.r + R), self.tpl, cv2.TM_CCOEFF_NORMED)
        if not math.isfinite(float(z.sum())):
            np.nan_to_num(z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        base, gx, gy = self._grid(R)
        fx, fy = qx - cx, qy - cy
        score = P.w_app * z - (base - (2 * fx) * gx - (2 * fy) * gy) * (0.5 / (sigma * sigma))
        iy, ix = divmod(int(score.argmax()), 2 * R + 1)
        zb = float(z[iy, ix])
        sx = sy = 0.0
        c = float(score[iy, ix])
        if 0 < ix < 2 * R:
            a, b = float(score[iy, ix - 1]), float(score[iy, ix + 1])
            den = a - 2 * c + b
            if den < -1e-9:
                sx = min(0.5, max(-0.5, 0.5 * (a - b) / den))
        if 0 < iy < 2 * R:
            a, b = float(score[iy - 1, ix]), float(score[iy + 1, ix])
            den = a - 2 * c + b
            if den < -1e-9:
                sy = min(0.5, max(-0.5, 0.5 * (a - b) / den))
        nx = min(max(cx + ix - R + sx, 0.0), clip.W - 1.0)
        ny = min(max(cy + iy - R + sy, 0.0), clip.H - 1.0)
        psr = 0.0
        if want_psr:
            sd = float(z.std())
            psr = (zb - float(z.mean())) / sd if sd > 1e-6 else 0.0
            if P.wide_margin > 0 and psr >= P.psr_min:
                # the match must also be the only one of its kind in the window: a look-alike
                # elsewhere (a neighbouring cell while this one is dim) makes it ambiguous
                m = max(2, self.r)
                rest = z.copy()
                rest[max(0, iy - m):iy + m + 1, max(0, ix - m):ix + m + 1] = -1.0
                if zb - float(rest.max()) < P.wide_margin:
                    psr = 0.0
        return nx, ny, zb, psr

    def extend(self, n_steps):
        clip, P = self.clip, self.P
        last = clip.T - 1 if self.dir > 0 else 0
        n_steps = min(int(n_steps), abs(last - self.t0))
        w1, h1 = clip.W - 1.0, clip.H - 1.0
        while len(self.pos) - 1 < n_steps:
            i = len(self.pos) - 1
            if self.cancel_check is not None and i % 32 == 0:
                self.cancel_check()
            t = self.t0 + self.dir * i
            x, y = self.pos[-1]
            if self.dir > 0:
                dx, dy = clip.flow(t, x, y)
                qx, qy = x + dx, y + dy
            else:
                qx, qy = clip.back_step(t - 1, x, y)
            t += self.dir
            qx = min(max(qx, 0.0), w1)
            qy = min(max(qy, 0.0), h1)
            if not self.guided:
                self.pos.append((qx, qy))
                self.hz.append(0.0)
                continue
            nx, ny, zb, _ = self._search(t, qx, qy, self.sigma)
            z_good = max(self.z_acc, P.rho * self.zref)
            hazard = 0.0
            if zb < z_good:
                for mult in P.wide:
                    sigma_w = min(mult * self.sigma0, P.r_search_max / 1.5)
                    if sigma_w <= self.sigma * 1.2:
                        continue
                    wx, wy, wz, psr = self._search(t, qx, qy, sigma_w, want_psr=True)
                    if wz >= z_good and wz > zb + 0.05 and psr >= P.psr_min:
                        nx, ny, zb = wx, wy, wz
                        hazard += P.h_wide
                        break
            if zb < z_good:
                hazard += P.h_weak * (1.0 - zb / z_good) if zb > 0 else P.h_weak
            if zb < self.z_acc:                      # nothing recognisable: coast on the flow
                self.pos.append((qx, qy))
                self.hz.append(max(hazard, P.h_lost))
                continue
            if P.adapt:
                off2 = (nx - qx) ** 2 + (ny - qy) ** 2
                self.var += P.beta * (off2 - self.var)
                self.sigma = min(max(P.sigma_max, self.sigma0),
                                 max(P.sigma_min * self.sigma0 / P.sigma0, P.gamma * math.sqrt(self.var)))
            self.zref += P.zref_rate * (zb - self.zref)
            self.pos.append((nx, ny))
            self.hz.append(hazard)

    def segment(self, n_steps):
        """Positions (n+1, 2) and step hazards (n+1,) for the first n frames from the click."""
        self.extend(n_steps)
        n = min(int(n_steps), len(self.pos) - 1)
        return np.array(self.pos[:n + 1], np.float32), np.array(self.hz[:n + 1], np.float64)


# --------------------------------------------------------------------------------------------------- fusion
def splice(f, b, hz_f, hz_b, delta, eps):
    """Join a forward chain f and a backward chain b of one segment (index 0 = left click).

    The path follows f, then b, with one hand-over between frames s and s+1 whose weight is
    w(s) = A(s) + eps * S(s): A(s) is 1 where the chains agree (both are on the object there, and one
    hand-over is as good as another), and S(s), the chance that f survived up to s and b down to s+1,
    decides among hand-overs where they disagree. Returns the posterior mean
    x(t) = (1 - a(t)) f(t) + a(t) b(t) and a(t) = P(hand-over before t). hz_f[k] and hz_b[k] are the
    hazards of the step into frame k of each chain.
    """
    n = len(f)
    if n < 3:
        a = np.linspace(0.0, 1.0, n).astype(np.float32)
        return ((1 - a[:, None]) * f + a[:, None] * b).astype(np.float32), a
    d2 = ((f - b) ** 2).sum(1).astype(np.float64)
    agree = np.exp(-d2 / (2 * delta * delta))
    A = np.maximum(agree[:-1], agree[1:])
    logs = -(np.cumsum(hz_f)[:-1] + np.cumsum(hz_b[::-1])[::-1][1:])
    w = A + eps * np.exp(logs - logs.max())
    c = np.cumsum(w)
    a = np.empty(n, np.float32)
    a[0] = 0.0
    a[1:] = c / c[-1]
    return (1 - a[:, None]) * f + a[:, None] * b, a


def peak_trellis(clip, params, a, b, ref, extra, templates, sigma, cancel_check=None):
    """Min-cost path from (t, x, y) a to b through appearance peaks near the reference path.

    Candidates per frame: the strongest local maxima of the ZNCC map (max over the two clicks'
    templates) within gap_radius of ref, plus the positions in extra (the chains and their splice).
    Transition cost: truncated squared flow residual plus a small cost per pixel; unary: w_app (1 - ZNCC).
    """
    P = params
    t0 = a[0]
    n = b[0] - t0 + 1
    R, K = int(P.gap_radius), int(P.gap_peaks)
    r_max = max(tp.shape[0] // 2 for tp in templates)
    cands = [np.array([[a[1], a[2]]], np.float32)]
    unary = [np.zeros(1, np.float32)]
    for i in range(1, n - 1):
        if cancel_check is not None and i % 16 == 0:
            cancel_check()
        cx, cy = int(round(float(ref[i, 0]))), int(round(float(ref[i, 1])))
        win = clip.window(t0 + i, cx, cy, r_max + R)
        z = None
        for tp in templates:
            cut = r_max - tp.shape[0] // 2
            sub = win if cut == 0 else win[cut:win.shape[0] - cut, cut:win.shape[1] - cut]
            m = cv2.matchTemplate(sub, tp, cv2.TM_CCOEFF_NORMED)
            z = m if z is None else np.maximum(z, m)
        np.nan_to_num(z, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        ys, xs = np.nonzero((z >= cv2.dilate(z, _NMS_KERNEL)) & (z >= P.gap_z))
        if len(xs) > K:
            top = np.argpartition(-z[ys, xs], K - 1)[:K]
            ys, xs = ys[top], xs[top]
        peaks = np.stack([np.clip(xs + (cx - R), 0, clip.W - 1), np.clip(ys + (cy - R), 0, clip.H - 1)],
                         1).astype(np.float32)      # windows at the frame edge are padded: keep peaks inside
        ex = extra[:, i, :]
        ix = np.clip(np.rint(ex[:, 0]).astype(np.intp) - (cx - R), 0, 2 * R)
        iy = np.clip(np.rint(ex[:, 1]).astype(np.intp) - (cy - R), 0, 2 * R)
        inside = (np.abs(ex[:, 0] - cx) <= R) & (np.abs(ex[:, 1] - cy) <= R)
        cands.append(np.concatenate([peaks, ex], 0))
        unary.append((P.w_app * (1.0 - np.concatenate([z[ys, xs], np.where(inside, z[iy, ix], 0.0)])))
                     .astype(np.float32))
    cands.append(np.array([[b[1], b[2]]], np.float32))
    unary.append(np.zeros(1, np.float32))

    inv = 1.0 / (2 * sigma * sigma)
    alpha = unary[0].astype(np.float64)
    back = []
    for i in range(1, n):
        prev, cur = cands[i - 1], cands[i]
        pred = prev + clip.flow_many(t0 + i - 1, prev)
        d2 = ((cur[None, :, :] - pred[:, None, :]) ** 2).sum(-1)
        total = alpha[:, None] + np.minimum(d2 * inv, P.gap_cap) + P.gap_jump * np.sqrt(d2)
        best = total.argmin(0)
        alpha = total[best, np.arange(len(cur))] + unary[i]
        back.append(best)
    k = int(alpha.argmin())
    path = np.empty((n, 2), np.float32)
    for i in range(n - 1, -1, -1):
        path[i] = cands[i][k]
        if i:
            k = int(back[i - 1][k])
    return path


# --------------------------------------------------------------------------------------------------- solver
class Riptide:
    """Solves tracks of one clip. Chains and segments are cached and shared by all tracks and requests."""

    def __init__(self, clip, params=None, cancel_check=None):
        self.clip = clip
        self.P = params or Params()
        self.cancel_check = cancel_check
        self._chains = OrderedDict()
        self._segments = OrderedDict()
        # results of the last solve
        self.level = self.P.sigma0     # calibrated flow-error scale (px per frame)
        self.family = "guided"         # "guided" or "flow"
        self.expected_error = None     # (T,) px

    # ---- caches
    def _chain(self, t, x, y, direction, guided, level):
        key = (t, x, y, direction, guided, level if guided else 0.0)
        chain = self._chains.get(key)
        if chain is None:
            chain = Chain(self.clip, self.P, t, x, y, direction, guided, sigma0=level)
            self._chains[key] = chain
        else:
            self._chains.move_to_end(key)
        chain.cancel_check = self.cancel_check
        return chain

    def _pair(self, a, b, guided, level):
        """Forward chain from a and backward chain from b over the segment, both indexed from a."""
        n = b[0] - a[0]
        fwd = self._chain(a[0], a[1], a[2], 1, guided, level)
        bwd = self._chain(b[0], b[1], b[2], -1, guided, level)
        f, hf = fwd.segment(n)
        k, hk = bwd.segment(n)
        return f, k[::-1], hf, hk[::-1], fwd, bwd

    # ---- what the clicks say about this track
    def _closure(self, a, b, guided, level):
        """Mean distance by which the two chains of a segment miss the click at their far end."""
        f, k = self._pair(a, b, guided, level)[:2]
        return 0.5 * (math.hypot(f[-1, 0] - b[1], f[-1, 1] - b[2]) + math.hypot(k[0, 0] - a[1], k[0, 1] - a[2]))

    def _calibrate(self, A):
        """Per-frame scale of the flow error on this track.

        Plain flow started on one click misses the next by e after n frames; e / sqrt(n) is the scale
        under random-walk drift. The median over segments is shrunk towards the default while clicks
        are few and snapped to a coarse level.
        """
        P = self.P
        rates = [self._closure(a, b, False, 0.0) / math.sqrt(b[0] - a[0])
                 for a, b in zip(A[:-1], A[1:]) if b[0] - a[0] >= 2]
        if not rates or not P.calibrate:
            return P.sigma0
        w = len(rates) / (len(rates) + 1.0)
        s = math.exp(w * math.log(max(float(np.median(rates)), 0.25)) + (1 - w) * math.log(P.sigma0))
        return min(P.levels, key=lambda lv: abs(math.log(lv) - math.log(s)))

    def _choose_family(self, A, level):
        """Guided chains, unless plain flow predicts this track's clicks at least as well.

        For every pair of consecutive clicks: how far a chain started on one ends from the other, guided
        against plain flow. Segments where both land on the click say nothing. The clipped log ratios are
        averaged with a prior of one segment at ratio 1, and at least fam_min segments must have spoken.
        """
        P = self.P
        total, weight, seen = 0.0, P.fam_n0, 0
        for a, b in zip(A[:-1], A[1:]):
            if b[0] - a[0] < 2:
                continue
            eg, ef = self._closure(a, b, True, level), self._closure(a, b, False, 0.0)
            if max(eg, ef) < P.fam_tau:
                continue
            total += min(1.0, max(-1.0, math.log((eg + 0.5) / (ef + 0.5))))
            weight += 1.0
            seen += 1
        if seen >= P.fam_min and math.exp(total / weight) > P.fam_ratio:
            return "flow"
        return "guided"

    # ---- segments
    def _expected_error(self, f, k, hf, hk, a, level):
        """Spread between the chains where the hand-over is open, chance that the chain in use has lost
        the object, and drift away from the clicks."""
        P = self.P
        n = len(f)
        d = np.sqrt(((f - k) ** 2).sum(1))
        lost = (1 - a) * (1 - np.exp(-np.cumsum(hf))) + a * (1 - np.exp(-np.cumsum(hk[::-1])[::-1]))
        steps = np.minimum(np.arange(n), np.arange(n)[::-1])
        return (2 * a * (1 - a) * d + P.u_lost * level * lost + P.u_drift * level * np.sqrt(steps)).astype(np.float32)

    def _segment(self, a, b, family, level):
        P = self.P
        if family == "flow":
            f, k, hf, hk = self._pair(a, b, False, 0.0)[:4]
            path, al = splice(f, k, hf, hk, P.delta, P.eps)
            return path, self._expected_error(f, k, hf, hk, al, level)
        f, k, hf, hk, fwd, bwd = self._pair(a, b, True, level)
        if not (fwd.guided and bwd.guided):
            f, k, hf, hk = self._pair(a, b, False, 0.0)[:4]
            path, al = splice(f, k, hf, hk, P.delta, P.eps)
            return path, self._expected_error(f, k, hf, hk, al, level)
        closest = float(np.sqrt(((f - k) ** 2).sum(1)).min())
        if closest > P.delta:
            # the guided chains never meet: plain flow chains take the segment if they come clearly closer
            f2, k2, hf2, hk2 = self._pair(a, b, False, 0.0)[:4]
            if float(np.sqrt(((f2 - k2) ** 2).sum(1)).min()) + P.flow_penalty < closest:
                path, al = splice(f2, k2, hf2, hk2, P.delta, P.eps)
                return path, self._expected_error(f2, k2, hf2, hk2, al, level)
        path, al = splice(f, k, hf, hk, P.delta, P.eps)
        err = self._expected_error(f, k, hf, hk, al, level)
        if level >= P.gap_level and len(f) > 4:
            zone = np.flatnonzero((al > 0.05) & (al < 0.95))       # where it is still open which chain to follow
            if len(zone) >= 2:
                u, v = max(0, int(zone[0]) - 1), min(len(f) - 1, int(zone[-1]) + 1)
                apart = np.sqrt(((f[u:v + 1] - k[u:v + 1]) ** 2).sum(1))
                if float(np.median(apart)) > P.gap_d:
                    ga = (a[0] + u, float(path[u, 0]), float(path[u, 1]))
                    gb = (a[0] + v, float(path[v, 0]), float(path[v, 1]))
                    path = path.copy()
                    path[u:v + 1] = peak_trellis(
                        self.clip, P, ga, gb, path[u:v + 1], np.stack([f[u:v + 1], k[u:v + 1], path[u:v + 1]]),
                        [fwd.tpl, bwd.tpl], sigma=P.gap_sigma * level / P.sigma0, cancel_check=self.cancel_check)
        return path, err

    def _open_end(self, anchor, direction, n, family, level):
        """Frames before the first or after the last click: one chain, nothing to splice with."""
        P = self.P
        chain = self._chain(anchor[0], anchor[1], anchor[2], direction, family != "flow", level)
        pos, hz = chain.segment(n)
        err = P.u_lost * level * (1 - np.exp(-np.cumsum(hz))) + P.u_drift * level * np.sqrt(np.arange(len(hz)))
        return pos, err.astype(np.float32)

    # ---- public
    def solve(self, anchors):
        """Track through the clicks. anchors: iterable of (frame, x, y), or {frame: (x, y)}.

        Returns a (T, 2) float32 array of (x, y). Sets level, family and expected_error.
        """
        clip, P = self.clip, self.P
        if isinstance(anchors, dict):
            anchors = [(t, xy[0], xy[1]) for t, xy in anchors.items()]
        A = sorted({int(t): (int(t), float(x), float(y)) for t, x, y in anchors}.values())
        if not A:
            raise ValueError("Provide at least one anchor, e.g. (t, x, y).")
        if A[0][0] < 0 or A[-1][0] >= clip.T:
            raise ValueError(f"Anchor frame outside the clip (0..{clip.T - 1})")
        level = self._calibrate(A)
        family = self._choose_family(A, level)
        path = np.zeros((clip.T, 2), np.float32)
        err = np.zeros(clip.T, np.float32)
        for a, b in zip(A[:-1], A[1:]):
            key = (a, b, level, family)
            hit = self._segments.get(key)
            if hit is None:
                hit = self._segments[key] = self._segment(a, b, family, level)
                while len(self._segments) > P.max_segments:
                    self._segments.popitem(last=False)
            else:
                self._segments.move_to_end(key)
            path[a[0]:b[0] + 1] = hit[0]
            err[a[0]:b[0] + 1] = hit[1]
        t = A[0][0]
        if t > 0:
            pos, e = self._open_end(A[0], -1, t, family, level)
            path[:t + 1] = pos[::-1]
            err[:t + 1] = e[::-1]
        t = A[-1][0]
        if t < clip.T - 1:
            pos, e = self._open_end(A[-1], 1, clip.T - 1 - t, family, level)
            path[t:] = pos
            err[t:] = e
        for t, x, y in A:
            path[t] = (x, y)
            err[t] = 0.0
        self.level, self.family, self.expected_error = level, family, err
        self._last_anchor_frames = [a[0] for a in A]
        self._trim_chains()
        return path

    def _trim_chains(self):
        """Forget the chains used longest ago once the cache holds more positions than allowed."""
        total = sum(len(chain.pos) for chain in self._chains.values())
        while total > self.P.max_chain_steps and len(self._chains) > 1:
            _, chain = self._chains.popitem(last=False)
            total -= len(chain.pos)

    def suggest(self, first=None, last=None):
        """Frame of the last solve most worth checking next (largest expected error, not next to a
        click), or None when every frame is a click.

        first/last (clip-local, inclusive) limit the choice to the frames the track keeps, for a
        trimmed track or the mother or a daughter of a cell division.
        """
        if self.expected_error is None:
            return None
        n = len(self.expected_error)
        lo = 0 if first is None else max(0, int(first))
        hi = n - 1 if last is None else min(n - 1, int(last))
        if hi < lo:
            return None
        outside = np.ones(n, dtype=bool)
        outside[lo:hi + 1] = False
        e = self.expected_error.astype(np.float64).copy()
        for t in self._last_anchor_frames:
            e[max(0, t - 1):t + 2] = -1.0
        e[outside] = -1.0
        if e.max() < 0:
            e = self.expected_error.astype(np.float64).copy()
            e[self._last_anchor_frames] = -1.0
            e[outside] = -1.0
            if e.max() < 0:
                return None
        return int(np.argmax(e))

    def cache_stats(self):
        return {"chains_cached": len(self._chains), "segments_cached": len(self._segments)}

    def clear(self):
        """Drop every cached chain and segment."""
        self._chains.clear()
        self._segments.clear()


class RiptideBuilder:
    """Track builder with the interface of RIPPLE's other correction styles."""

    def __init__(self, solver, input_dims):
        self.solver = solver
        self.input_dims = (int(input_dims[0]), int(input_dims[1]))
        self.last_suggestion = None

    def build_track(self, anchors, suggest_range=None):
        """anchors: list of (frame, x, y) in clip-local frames and video pixels. Returns (T, 2) int32.

        suggest_range: optional (first, last) clip-local frames the frame to check next must lie in.
        """
        if not anchors:
            raise ValueError("Provide at least one anchor, e.g. (t, x, y).")
        path = self.solver.solve(anchors)
        first, last = suggest_range if suggest_range is not None else (None, None)
        self.last_suggestion = self.solver.suggest(first, last)
        h, w = self.input_dims
        track = np.zeros((self.solver.clip.T, 2), dtype=np.int32)
        track[:, 0] = np.clip(np.round(path[:, 0]), 0, w - 1).astype(np.int32)
        track[:, 1] = np.clip(np.round(path[:, 1]), 0, h - 1).astype(np.int32)
        return track

    def get_cache_stats(self):
        stats = self.solver.cache_stats()
        stats.update({"cache_hit_rate": 0.0, "method": METHOD_ID,
                      "flow_scale_px": self.solver.level, "model": self.solver.family})
        return stats
