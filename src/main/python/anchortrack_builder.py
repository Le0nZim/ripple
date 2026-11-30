"""AnchorTrack correction style for RIPPLE.

AnchorTrack (vendored in ``anchortrack/``) fills the frames between the user's
clicks with a global path solver that also checks what the object looks like,
instead of only blending forward and backward optical flow. This module adapts
it to RIPPLE's tracking server:

* It reuses the optical flow RIPPLE already computed (DIS, downsampled DIS,
  RAFT, ...). RIPPLE may store flow on a coarser grid than the video; the
  vectors are already in video pixels, so the grid is upsampled one frame at a
  time on demand (``ScaledFlows``) instead of holding a full-resolution copy.
* Blob detections are computed per frame only when the solver asks for them.
* One ``AnchorTrackContext`` per clip holds the frames and the solver caches.
  Every track and every correction reuses it, so adding a click only
  recomputes the segments next to that click.
* Optional "search window only" mode (``crop_detection``): when AnchorTrack
  searches for the object far from the flow's prediction, it looks for blobs
  only in a window around the prediction instead of the whole frame. That
  keeps the cost independent of image size. The detection threshold then
  comes from the window rather than the whole frame, so results can differ
  slightly from the default.
"""
from __future__ import annotations

import copy
from collections import OrderedDict

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from anchortrack import AnchorTracker, Params
from anchortrack.tracker import detect_blobs

DEFAULT_OBJECT_RADIUS = 3.0
MIN_OBJECT_RADIUS = 1.0
MAX_OBJECT_RADIUS = 50.0


def normalize_object_radius(value, default=DEFAULT_OBJECT_RADIUS):
    """Object radius in pixels from a request value; invalid values use the default."""
    try:
        radius = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(radius):
        return float(default)
    return float(min(MAX_OBJECT_RADIUS, max(MIN_OBJECT_RADIUS, radius)))


class ScaledFlows:
    """RIPPLE's flow array seen at video resolution.

    ``flows[t]`` returns the (H, W, 2) field for t -> t+1 at video resolution
    (bilinear upsampling of the stored grid; a few frames are cached).
    ``flows[t, y, x]`` returns one vector by nearest-grid lookup, the same rule
    RIPPLE's own flow blend uses. ``cancel_check`` runs every few frame reads,
    which lets the user cancel a long solve.
    """

    def __init__(self, flows, flow_scale, input_hw, cancel_check=None, cache_frames=8):
        self.flows = flows
        Tm1, flow_h, flow_w, _ = flows.shape
        self.H, self.W = int(input_hw[0]), int(input_hw[1])
        self.flow_h, self.flow_w = int(flow_h), int(flow_w)
        self.scale_x = self.flow_w / float(self.W)
        self.scale_y = self.flow_h / float(self.H)
        self.same_grid = (self.flow_h, self.flow_w) == (self.H, self.W)
        self.shape = (int(Tm1), self.H, self.W, 2)
        self.cancel_check = cancel_check
        self._cache = OrderedDict()
        self._cache_frames = cache_frames
        self._reads = 0

    def __len__(self):
        return self.shape[0]

    def _frame(self, t):
        t = int(t)
        if not 0 <= t < self.shape[0]:
            raise IndexError(f"flow frame {t} out of range 0..{self.shape[0] - 1}")
        self._reads += 1
        if self.cancel_check is not None and self._reads % 8 == 0:
            self.cancel_check()
        cached = self._cache.get(t)
        if cached is not None:
            self._cache.move_to_end(t)
            return cached
        field = np.asarray(self.flows[t], dtype=np.float32)
        if not self.same_grid:
            field = cv2.resize(field, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        self._cache[t] = field
        while len(self._cache) > self._cache_frames:
            self._cache.popitem(last=False)
        return field

    def __getitem__(self, index):
        if isinstance(index, tuple):
            t, y, x = index
            if self.same_grid:
                return np.asarray(self.flows[int(t), int(y), int(x)], dtype=np.float32)
            fy = int(np.clip(round(float(y) * self.scale_y), 0, self.flow_h - 1))
            fx = int(np.clip(round(float(x) * self.scale_x), 0, self.flow_w - 1))
            return np.asarray(self.flows[int(t), fy, fx], dtype=np.float32)
        return self._frame(index)


class LazyDetections:
    """Per-frame blob detections, computed the first time the solver needs a frame."""

    def __init__(self, frames, radius):
        self.frames = frames
        self.radius = radius
        self._cache = {}

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, t):
        t = int(t)
        if t not in self._cache:
            self._cache[t] = detect_blobs(self.frames[t:t + 1], self.radius)[0]
        return self._cache[t]


class WindowedDetections:
    """Blob detections inside a window around a position (``crop_detection``).

    Upstream ``detect_blobs`` runs on the whole frame: difference of Gaussians,
    3x3 local maxima above the frame's 97th percentile, then only the 400
    strongest peaks of the whole frame are kept. On large frames that
    400-peak cap is the effective threshold. This class reproduces it at a
    cost that does not grow with image size:

    * Frames up to ``EXACT_MAX_PIXELS`` use the exact whole-frame detections
      (they are cheap there), so results are identical.
    * Larger frames estimate both thresholds (97th percentile and the
      400th-strongest peak) from a fixed sample of tiles spread over the
      frame, once per frame, then detect only in the window around the
      requested position.

    Window centres are snapped to a coarse grid so nearby requests share work.
    """

    SNAP = 8                      # px
    TILE = 64                     # px, inner size of each sample tile
    EXACT_MAX_PIXELS = 512 * 512  # at or below this, use exact whole-frame detection
    SAMPLE_PIXELS = 256 * 256     # pixels sampled per frame to estimate thresholds

    def __init__(self, frames, radius, search_radius, full_detections, max_per_frame=400):
        self.frames = frames
        self.T, self.H, self.W = frames.shape
        self.sigma = radius / math.sqrt(2)
        self.margin = int(math.ceil(4 * 1.1 * self.sigma)) + 2   # filter reach
        self.half = int(math.ceil(search_radius)) + self.SNAP    # covers radius from any snapped centre
        self.full = full_detections
        self.max_per_frame = max_per_frame
        self.exact = self.H * self.W <= self.EXACT_MAX_PIXELS
        self._cache = {}
        self._thresholds = {}

    def _dog(self, t, y0, y1, x0, x1):
        """DoG and its 3x3 local maximum on [y0:y1, x0:x1] (computed with margin)."""
        oy0, oy1 = max(0, y0 - self.margin), min(self.H, y1 + self.margin)
        ox0, ox1 = max(0, x0 - self.margin), min(self.W, x1 + self.margin)
        crop = np.asarray(self.frames[t, oy0:oy1, ox0:ox1], dtype=np.float32)
        s = self.sigma
        dog = gaussian_filter(crop, 0.9 * s) - gaussian_filter(crop, 1.1 * s)
        mx = maximum_filter(dog, size=3)
        sl = (slice(y0 - oy0, y1 - oy0), slice(x0 - ox0, x1 - ox0))
        return dog[sl], mx[sl]

    def frame_threshold(self, t):
        """Estimated whole-frame detection threshold for frame t (cached)."""
        t = int(t)
        thr = self._thresholds.get(t)
        if thr is not None:
            return thr
        tile = min(self.TILE, self.H, self.W)
        grid = max(1, int(math.ceil(math.sqrt(self.SAMPLE_PIXELS / float(tile * tile)))))
        values, peak_resp = [], []
        for ty in np.unique(np.linspace(0, self.H - tile, grid).round().astype(int)):
            for tx in np.unique(np.linspace(0, self.W - tile, grid).round().astype(int)):
                dog, mx = self._dog(t, ty, ty + tile, tx, tx + tile)
                values.append(dog.ravel())
                peak_resp.append(dog[dog == mx])
        values = np.concatenate(values)
        pct = float(np.percentile(values, 97))
        peaks = np.concatenate(peak_resp)
        peaks = np.sort(peaks[peaks > pct])[::-1]
        fraction = values.size / float(self.H * self.W)
        thr = pct
        if peaks.size / fraction > self.max_per_frame:
            k = max(1, int(round(self.max_per_frame * fraction)))
            thr = max(pct, float(peaks[min(k, peaks.size) - 1]))
        self._thresholds[t] = thr
        return thr

    def __call__(self, t, center):
        t = int(t)
        if self.exact:
            return self.full[t]
        cx = int(round(float(center[0]) / self.SNAP)) * self.SNAP
        cy = int(round(float(center[1]) / self.SNAP)) * self.SNAP
        key = (t, cx, cy)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        ix0, ix1 = max(0, cx - self.half), min(self.W, cx + self.half + 1)
        iy0, iy1 = max(0, cy - self.half), min(self.H, cy + self.half + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            out = np.zeros((0, 3), np.float32)
        else:
            dog, mx = self._dog(t, iy0, iy1, ix0, ix1)
            ys, xs = np.nonzero((dog == mx) & (dog > self.frame_threshold(t)))
            resp = dog[ys, xs]
            order = np.argsort(-resp)[:self.max_per_frame]
            out = np.stack([xs[order] + ix0, ys[order] + iy0, resp[order]], 1).astype(np.float32)
        self._cache[key] = out
        return out


class _RippleAnchorTracker(AnchorTracker):
    """AnchorTracker that can take its blob detections from a search window."""

    window_detector = None

    def _detections_near(self, t, center):
        if self.window_detector is not None:
            return self.window_detector(t, center)
        return self.detections[t]


def load_gray_frames(accessor, height, width, cancel_check=None):
    """Read every frame of a RIPPLE video accessor as a (T, H, W) float32 array."""
    T = int(accessor.shape[0])
    frames = np.empty((T, height, width), dtype=np.float32)
    for t in range(T):
        if cancel_check is not None and t % 16 == 0:
            cancel_check()
        patch = np.asarray(accessor.get_patch(t, 0, height, 0, width), dtype=np.float32)
        if patch.ndim == 3:
            patch = patch[..., :3].mean(axis=-1)
        if patch.shape != (height, width):
            patch = cv2.resize(patch, (width, height), interpolation=cv2.INTER_LINEAR)
        frames[t] = patch
    return frames


class AnchorTrackContext:
    """Frames, flow and solver caches for one clip, shared by all its tracks."""

    def __init__(self, frames, flows, flow_scale=1, object_radius=DEFAULT_OBJECT_RADIUS,
                 cancel_check=None, crop_detection=False):
        frames = np.asarray(frames, dtype=np.float32)
        if frames.ndim != 3:
            raise ValueError(f"AnchorTrack needs (T, H, W) frames, got shape {frames.shape}")
        T, H, W = frames.shape
        if flows.shape[0] != T - 1:
            raise ValueError(f"Flow has {flows.shape[0]} steps but the clip has {T} frames")
        self.T, self.H, self.W = T, H, W
        self.object_radius = normalize_object_radius(object_radius)
        self.crop_detection = bool(crop_detection)
        self.flows = ScaledFlows(flows, flow_scale, (H, W), cancel_check=cancel_check)
        params = Params(object_radius=self.object_radius)
        # Detections are filled in lazily below; pass an empty list so the
        # constructor skips its whole-video detection pass.
        self._proto = _RippleAnchorTracker(frames, flows=self.flows, params=params, detections=[])
        del frames
        # After construction the solver reads only the padded copy. Detect on a
        # view of it and drop the second full copy of the clip to halve memory.
        r = self._proto.r
        self._proto.frames = None
        unpadded = self._proto.padded[:, r:r + H, r:r + W]
        self._proto.detections = LazyDetections(unpadded, self.object_radius)
        if self.crop_detection:
            self._proto.window_detector = WindowedDetections(
                unpadded, self.object_radius, params.det_radius, self._proto.detections)

    def set_cancel_check(self, cancel_check):
        self.flows.cancel_check = cancel_check

    def new_tracker(self):
        """A tracker with no anchors that shares this clip's caches.

        The template and segment caches are keyed by the anchor positions
        themselves, so sharing them between tracks is safe.
        """
        tracker = copy.copy(self._proto)
        tracker.anchors = {}
        tracker.path = None
        tracker.margin = None
        return tracker


class AnchorTrackBuilder:
    """Track builder with the same interface as RIPPLE's other builders."""

    def __init__(self, context, input_dims=None):
        self.context = context
        self.input_dims = input_dims if input_dims else (context.H, context.W)
        self.last_suggestion = None
        self.tracks_built = 0

    def build_track(self, anchors):
        """anchors: list of (frame, x, y) in clip-local frames and video pixels.

        Returns a (T, 2) int32 track. ``last_suggestion`` is set to the
        clip-local frame AnchorTrack is least sure about (None if every frame
        is an anchor).
        """
        if not anchors:
            raise ValueError("Provide at least one anchor, e.g. (t, x, y).")
        tracker = self.context.new_tracker()
        for t, x, y in anchors:
            t = int(t)
            if not 0 <= t < self.context.T:
                raise ValueError(f"Anchor frame {t} is outside the clip (0..{self.context.T - 1})")
            tracker.add_anchor(t, float(x), float(y))
        path = tracker.solve()
        self.tracks_built += 1

        self.last_suggestion = None
        if len(tracker.anchors) < self.context.T:
            suggestion = int(tracker.suggest())
            if suggestion not in tracker.anchors:
                self.last_suggestion = suggestion

        input_h, input_w = self.input_dims
        track = np.zeros((self.context.T, 2), dtype=np.int32)
        track[:, 0] = np.clip(np.round(path[:, 0]), 0, input_w - 1).astype(np.int32)
        track[:, 1] = np.clip(np.round(path[:, 1]), 0, input_h - 1).astype(np.int32)
        return track

    def get_cache_stats(self):
        return {
            "segments_cached": len(self.context._proto._seg_cache),
            "cache_hit_rate": 0.0,
            "method": "anchortrack",
            "object_radius": self.context.object_radius,
            "crop_detection": self.context.crop_detection,
        }
