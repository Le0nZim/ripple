# Vendored AnchorTrack

Copied from https://github.com/Le0nZim/AnchorTrack
(commit 381d099, package `anchortrack/`, version 0.1.0) with one local change:

- `tracker.py`, `AnchorTracker._candidates`: blob detections are read only when
  the long-range search is on. Upstream computes every frame's detections at
  start-up, so the early read cost nothing there. RIPPLE computes them lazily,
  and the early read ran a full-frame detector on every frame. Results are
  identical. Keep this change (or upstream it) when updating.
- `tracker.py`, `AnchorTracker._detections_near`: a one-method hook that
  `_candidates` calls instead of indexing `self.detections` directly, so
  RIPPLE's "search window only" option can detect blobs in a crop around the
  predicted position. Without the option it returns `self.detections[t]`.

RIPPLE uses it as the "AnchorTrack" correction style through
`src/main/python/anchortrack_builder.py`. It needs only numpy, scipy and
OpenCV, which RIPPLE already installs.

To update, copy the package files over these ones and run
`python -m unittest discover -s src/test/python -p "test_*.py"`.
`synth.py` is used only by the tests.
