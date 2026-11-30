"""AnchorTrack: sparse-correction point tracking with a global path solver.

RIPPLE fills the gap between two user clicks ("anchors") by pushing the point
forward from the first click and backward from the second along optical flow,
then cross-fading the two. Nothing ever looks at the image again, so once the
flow is wrong (fast or small objects, sudden jumps) the track is wrong until the
user clicks again.

AnchorTrack keeps RIPPLE's flow and its flow-blend path, and adds three things:

1. Appearance anchoring. Each click also stores what the object looks like
   (a small template). Every in-between frame is scored by normalised
   cross-correlation (ZNCC) against the templates of the two surrounding clicks,
   so the path is pulled back onto the object instead of drifting.

2. A global solve instead of a blend. For every frame we gather candidate
   positions (a dense window around the current estimate, plus blob detections
   further away so large jumps are reachable, plus the flow-blend position
   itself). A Viterbi pass picks the single path between the two clicks that
   best balances "looks like the object" against "moves the way the flow says".
   The flow term is truncated, so when the flow is simply wrong the solver can
   overrule it. A second pass re-centres on the first result and also lets the
   object keep its recent velocity, which is what rescues fast swimmers.

3. "Click here next". Forward and backward Viterbi passes give min-marginals:
   for every frame, how much worse the best path would be if it were forced
   somewhere else. A small margin means the frame is ambiguous. The tracker
   suggests the most ambiguous frame, so the user's next click lands where it
   helps most instead of wherever they happen to notice an error.

Everything runs on CPU with numpy + OpenCV.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter

from .baseline import ripple_flow_blend
from .flow import dis_flow, sample_flow


@dataclass
class Params:
    object_radius: float = 3.0     # rough object radius in px (sets detector scale)
    patch_radius: int | None = None  # template half-size; default ~2.3x object radius
    grid_radius: int = 10          # dense candidate window half-size (px)
    grid_step: int = 2
    det_radius: float = 48.0       # how far from the estimate to accept detections
    n_det: int = 24                # detections kept per frame
    w_app: float = 2.0             # weight of 'looks like the clicked object' (vs. anchor templates)
    flow_sigma: float = 2.0        # px; default scale of the flow residual (before any calibration)
    vel_sigma: float = 2.0         # px; scale of the 'keep recent velocity' residual
    calibrate: bool = True         # learn flow trust from how well flow predicted your own clicks
    min_flow_sigma: float = 1.0    # floor for the learned scale
    fine_radius: int = 3           # 1-px candidate grid within this radius of the estimate
    unreliable_sigma: float = 3.0  # learned scale above this = 'flow is unreliable here':
                                   # only then search far-away detections and add the velocity pass
    flow_cap: float = 4.5          # truncation of the motion cost (lets solver overrule flow)
    w_jump: float = 0.03           # small cost per px moved (tie-breaker against jumps)
    passes: int = 2
    use_velocity: bool = True      # pass >= 2: also allow 'keep recent velocity' as a predictor
    subpixel: bool = True
    ambiguity_dist: float = 4.0    # alternatives closer than this don't count as ambiguity

    def resolved_patch_radius(self) -> int:
        if self.patch_radius is not None:
            return int(self.patch_radius)
        return int(max(4, round(2.3 * self.object_radius)))


class AnchorTracker:
    """Track one point through a video from sparse clicks.

    >>> trk = AnchorTracker(frames)            # frames: (T, H, W) array
    >>> trk.add_anchor(0, 120.5, 88.0)
    >>> path = trk.solve()                     # (T, 2) x, y
    >>> t_next = trk.suggest()                 # frame the user should check next
    """

    def __init__(self, frames: np.ndarray, flows: np.ndarray | None = None,
                 params: Params | None = None, detections=None):
        self.p = params or Params()
        f = np.asarray(frames, np.float32)
        if f.max() > 1.0:
            lo, hi = np.percentile(f, 0.1), np.percentile(f, 99.9)
            f = np.clip((f - lo) / (hi - lo + 1e-8), 0, 1)
        self.frames = f
        self.T, self.H, self.W = f.shape
        self.flows = dis_flow(f) if flows is None else flows
        self.r = self.p.resolved_patch_radius()
        r = self.r
        self.padded = np.pad(f, ((0, 0), (r, r), (r, r)), mode="reflect")
        self.detections = detections if detections is not None else detect_blobs(f, self.p.object_radius)
        self.anchors: dict[int, tuple[float, float]] = {}
        self._templates: dict[tuple, np.ndarray] = {}
        self._seg_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.path: np.ndarray | None = None
        self.margin: np.ndarray | None = None

    # ------------------------------------------------------------------ API
    def add_anchor(self, t: int, x: float, y: float):
        self.anchors[int(t)] = (float(x), float(y))

    def remove_anchor(self, t: int):
        self.anchors.pop(int(t), None)

    def solve(self) -> np.ndarray:
        if not self.anchors:
            raise ValueError("add at least one anchor")
        A = sorted((t, x, y) for t, (x, y) in self.anchors.items())
        self.flow_sigma = self._calibrated_sigma(A)
        # Until the clicks show the flow is reliable, keep the long-range search on.
        self.flow_unreliable = (len(A) < 2) or (self.flow_sigma > self.p.unreliable_sigma) or not self.p.calibrate
        init = ripple_flow_blend(self.flows, A)
        path = init.copy()
        margin = np.full(self.T, np.inf, np.float32)

        for (t0, x0, y0), (t1, x1, y1) in zip(A[:-1], A[1:]):
            if t1 - t0 < 2:
                path[t0:t1 + 1] = np.linspace([x0, y0], [x1, y1], t1 - t0 + 1)
                continue
            key = ("seg", t0, x0, y0, t1, x1, y1, self.flow_sigma, self.flow_unreliable)
            if key not in self._seg_cache:
                self._seg_cache[key] = self._solve_span(list(range(t0, t1 + 1)), (x0, y0), (x1, y1),
                                                        init[t0:t1 + 1], [(t0, x0, y0), (t1, x1, y1)])
            path[t0:t1 + 1], margin[t0:t1 + 1] = self._seg_cache[key]

        t, x, y = A[0]
        if t > 0:
            key = ("head", t, x, y, self.flow_sigma, self.flow_unreliable)
            if key not in self._seg_cache:
                ts = list(range(t, -1, -1))
                self._seg_cache[key] = self._solve_span(ts, (x, y), None, init[ts], [(t, x, y)])
            p, m = self._seg_cache[key]
            path[t::-1], margin[t::-1] = p, m
        t, x, y = A[-1]
        if t < self.T - 1:
            key = ("tail", t, x, y, self.flow_sigma, self.flow_unreliable)
            if key not in self._seg_cache:
                ts = list(range(t, self.T))
                self._seg_cache[key] = self._solve_span(ts, (x, y), None, init[t:], [(t, x, y)])
            path[t:], margin[t:] = self._seg_cache[key]

        for t, (x, y) in self.anchors.items():
            path[t] = (x, y)
            margin[t] = np.inf
        self.path, self.margin = path, margin
        return path

    def suggest(self, exclude=()) -> int:
        """Frame where the solution is least certain (smallest min-marginal gap)."""
        if self.margin is None:
            self.solve()
        m = self.margin.astype(np.float64).copy()
        for t in list(self.anchors) + list(exclude):
            m[max(0, t - 1):t + 2] = np.inf
        if not np.isfinite(m).any():
            m = self.margin.astype(np.float64).copy()
            for t in self.anchors:
                m[t] = np.inf
        return int(np.argmin(m))

    def confidence(self) -> np.ndarray:
        """Per-frame margin in cost units (higher = more certain; inf at anchors)."""
        if self.margin is None:
            self.solve()
        return self.margin

    # ------------------------------------------------------------- internals
    def _calibrated_sigma(self, A):
        """How far does pure flow drift per frame between consecutive clicks?
        Push each click forward along the flow to the next click (and back), and
        convert the miss distance into a per-frame residual scale assuming
        random-walk drift (err ~ sigma * sqrt(n)). Few clicks -> stay near default."""
        p = self.p
        if not p.calibrate or len(A) < 2:
            return p.flow_sigma
        rates = []
        for (t0, x0, y0), (t1, x1, y1) in zip(A[:-1], A[1:]):
            n = t1 - t0
            if n < 2:
                continue
            q = np.array([[x0, y0]], np.float32)
            for t in range(t0, t1):
                q = q + sample_flow(self.flows[t], q)
            e_f = float(np.hypot(*(q[0] - (x1, y1))))
            q = np.array([[x1, y1]], np.float32)
            for t in range(t1 - 1, t0 - 1, -1):
                q = q - sample_flow(self.flows[t], q)
            e_b = float(np.hypot(*(q[0] - (x0, y0))))
            rates.append(0.5 * (e_f + e_b) / np.sqrt(n))
        if not rates:
            return p.flow_sigma
        k = len(rates)
        est = float(np.median(rates))
        # shrink toward the default when evidence is thin (k=1 -> half weight)
        w = k / (k + 1.0)
        s = np.exp(w * np.log(max(est, 0.5)) + (1 - w) * np.log(p.flow_sigma))
        s = float(np.clip(s, p.min_flow_sigma, 40.0))
        return float(1.25 ** np.round(np.log(s) / np.log(1.25)))   # coarse steps keep the cache warm

    def _template(self, t, x, y):
        key = (t, round(x, 2), round(y, 2))
        if key not in self._templates:
            r = self.r
            self._templates[key] = cv2.getRectSubPix(self.padded[t], (2 * r + 1, 2 * r + 1),
                                                     (float(x) + r, float(y) + r))
        return self._templates[key]

    def _detections_near(self, t, center):
        """Detections the candidate search around `center` may use (RIPPLE hook:
        RIPPLE can override this to detect only inside the search window)."""
        return self.detections[t]

    def _candidates(self, t, center, extra):
        p = self.p
        cx, cy = int(round(center[0])), int(round(center[1]))
        g = np.arange(-p.grid_radius, p.grid_radius + 1, p.grid_step)
        gx, gy = np.meshgrid(g + cx, g + cy)
        pts = [np.stack([gx.ravel(), gy.ravel()], 1)]
        if p.fine_radius > 0:
            f = np.arange(-p.fine_radius, p.fine_radius + 1)
            fx, fy = np.meshgrid(f + cx, f + cy)
            pts.append(np.stack([fx.ravel(), fy.ravel()], 1))
        # RIPPLE patch: read detections only when they are used. RIPPLE computes
        # them lazily per frame, so reading them first cost a full-frame blob
        # detection on every frame even when the flow is trusted.
        det = self._detections_near(t, center) if self.flow_unreliable else ()
        if len(det) and self.flow_unreliable:
            d = np.hypot(det[:, 0] - center[0], det[:, 1] - center[1])
            sel = det[d <= p.det_radius][: p.n_det, :2]
            pts.append(np.round(sel))
        if extra is not None:
            pts.append(np.round(np.asarray(extra, np.float32).reshape(-1, 2)))
        c = np.concatenate(pts, 0)
        c[:, 0] = np.clip(c[:, 0], 0, self.W - 1)
        c[:, 1] = np.clip(c[:, 1], 0, self.H - 1)
        return np.unique(c.astype(np.int32), axis=0)

    def _zncc_map(self, t, cand, templates):
        """ZNCC (max over templates) on the bounding box of the candidates (+1 px border)."""
        r = self.r
        x0 = max(0, cand[:, 0].min() - 1); x1 = min(self.W - 1, cand[:, 0].max() + 1)
        y0 = max(0, cand[:, 1].min() - 1); y1 = min(self.H - 1, cand[:, 1].max() + 1)
        crop = self.padded[t, y0:y1 + 2 * r + 1, x0:x1 + 2 * r + 1]
        z = None
        for tpl in templates:
            m = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
            z = m if z is None else np.maximum(z, m)
        z = np.nan_to_num(z, nan=0.0)
        return z, x0, y0

    def _solve_span(self, ts, start, end, init, anchor_list):
        """Viterbi over frames ts (ordered in solving direction). start is fixed;
        end is fixed if given, otherwise free. Returns (path, margin) in ts order."""
        p = self.p
        forward_in_time = len(ts) < 2 or ts[1] > ts[0]
        templates = [self._template(t, x, y) for (t, x, y) in anchor_list]
        center = np.asarray(init, np.float32)
        vel = None
        out_path = out_margin = None
        passes = p.passes if self.flow_unreliable else 1
        for it in range(passes):
            path, margin = self._viterbi(ts, start, end, center, templates, forward_in_time, vel, init)
            out_path, out_margin = path, margin
            if it + 1 < passes:
                center = path
                if p.use_velocity:
                    sm = gaussian_filter1d(path.astype(np.float64), 1.5, axis=0, mode="nearest")
                    vel = np.diff(sm, axis=0)               # vel[i]: step from ts[i] to ts[i+1]
        return out_path, out_margin

    def _viterbi(self, ts, start, end, center, templates, fwd, vel, init):
        p = self.p
        n = len(ts)
        C, U, Z = [], [], []
        for i, t in enumerate(ts):
            if i == 0:
                C.append(np.array([start], np.float32)); U.append(np.zeros(1, np.float32)); Z.append(None)
                continue
            if i == n - 1 and end is not None:
                C.append(np.array([end], np.float32)); U.append(np.zeros(1, np.float32)); Z.append(None)
                continue
            cand = self._candidates(t, center[i], init[i])
            z, x0, y0 = self._zncc_map(t, cand, templates)
            zc = z[cand[:, 1] - y0, cand[:, 0] - x0]
            C.append(cand.astype(np.float32))
            U.append((p.w_app * (1.0 - zc)).astype(np.float32))
            Z.append((z, x0, y0))

        inv2s2 = 1.0 / (2 * self.flow_sigma ** 2)
        inv2v2 = 1.0 / (2 * p.vel_sigma ** 2)
        alpha = [U[0]]
        back, pair = [None], [None]
        for i in range(1, n):
            prev, cur = C[i - 1], C[i]
            t_prev = ts[i - 1]
            if fwd:
                pred = prev + sample_flow(self.flows[t_prev], prev)
            else:                                       # stepping back in time: undo flow t-1 -> t
                pred = prev - sample_flow(self.flows[t_prev - 1], prev)
            res = np.sum((cur[None, :, :] - pred[:, None, :]) ** 2, -1) * inv2s2
            if vel is not None:
                pv = prev + vel[i - 1].astype(np.float32)
                res = np.minimum(res, np.sum((cur[None] - pv[:, None]) ** 2, -1) * inv2v2)
            P = np.minimum(res, p.flow_cap)
            P += p.w_jump * np.sqrt(np.sum((cur[None] - prev[:, None]) ** 2, -1))
            tot = alpha[-1][:, None] + P
            bi = np.argmin(tot, 0)
            alpha.append(tot[bi, np.arange(len(cur))] + U[i])
            back.append(bi)
            pair.append(P.astype(np.float32))

        # backtrack
        idx = np.empty(n, np.int64)
        idx[-1] = int(np.argmin(alpha[-1]))
        for i in range(n - 1, 0, -1):
            idx[i - 1] = back[i][idx[i]]
        path = np.stack([C[i][idx[i]] for i in range(n)]).astype(np.float32)

        # min-marginals -> ambiguity margin
        beta = [None] * n
        beta[-1] = np.zeros(len(C[-1]), np.float32)
        for i in range(n - 1, 0, -1):
            beta[i - 1] = np.min(pair[i] + (U[i] + beta[i])[None, :], 1)
        margin = np.full(n, np.inf, np.float32)
        for i in range(1, n if end is None else n - 1):
            M = alpha[i] + beta[i]
            best = M[idx[i]]
            far = np.hypot(*(C[i] - C[i][idx[i]]).T) > p.ambiguity_dist
            if far.any():
                margin[i] = float(M[far].min() - best)
            else:
                margin[i] = 1e6

        if p.subpixel:
            for i in range(1, n):
                if Z[i] is None:
                    continue
                path[i] = _refine(Z[i], path[i])
        return path, margin


def _refine(zinfo, xy):
    """Parabolic sub-pixel peak of the ZNCC map around an integer position (<= 0.5 px)."""
    z, x0, y0 = zinfo
    j, i = int(xy[0]) - x0, int(xy[1]) - y0
    if not (1 <= i < z.shape[0] - 1 and 1 <= j < z.shape[1] - 1):
        return xy
    c = z[i, j]
    if c < 0.3:
        return xy
    out = xy.astype(np.float32).copy()
    for axis, (a, b) in enumerate(((z[i, j - 1], z[i, j + 1]), (z[i - 1, j], z[i + 1, j]))):
        den = a - 2 * c + b
        if den < 0:
            out[axis] += float(np.clip(0.5 * (a - b) / den, -0.5, 0.5))
    return out


def detect_blobs(frames: np.ndarray, radius: float, max_per_frame: int = 400):
    """TrackMate-style DoG peaks per frame -> list of (K, 3) arrays [x, y, response],
    sorted by response (strongest first)."""
    s = radius / np.sqrt(2)
    out = []
    for f in frames:
        dog = gaussian_filter(f, 0.9 * s) - gaussian_filter(f, 1.1 * s)
        mx = maximum_filter(dog, size=3)
        thr = np.percentile(dog, 97)
        ys, xs = np.nonzero((dog == mx) & (dog > thr))
        resp = dog[ys, xs]
        order = np.argsort(-resp)[:max_per_frame]
        out.append(np.stack([xs[order], ys[order], resp[order]], 1).astype(np.float32))
    return out
