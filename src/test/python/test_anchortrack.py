"""AnchorTrack correction style, tested through the real tracking server.

Synthetic videos with exact ground truth come from the vendored
anchortrack.synth generator; optical flow is RIPPLE's own DIS flow.
"""

import contextlib
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "main" / "python"))
import anchortrack_builder  # noqa: E402
import tracking_server as backend  # noqa: E402
from anchortrack import synth  # noqa: E402
from anchortrack.metrics import app  # noqa: E402


def quiet():
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return stack


class ScaledFlowsTest(unittest.TestCase):
    def test_upsamples_grid_without_rescaling_vectors(self):
        # RIPPLE stores downsampled DIS flow with vectors already in video pixels.
        flows = np.zeros((2, 4, 5, 2), np.float32)
        flows[..., 0] = 3.0
        flows[1, :, :, 1] = np.arange(5, dtype=np.float32)[None, :]
        scaled = anchortrack_builder.ScaledFlows(flows, 2, (8, 10))
        self.assertEqual((2, 8, 10, 2), scaled.shape)
        self.assertEqual((8, 10, 2), scaled[0].shape)
        np.testing.assert_allclose(scaled[0][..., 0], 3.0)
        # Nearest-grid single lookups follow RIPPLE's rule: video x / scale.
        self.assertEqual(4.0, float(scaled[1, 0, 8][1]))
        self.assertEqual(4.0, float(scaled[1, 7, 9][1]))

    def test_same_grid_is_passthrough(self):
        flows = np.random.default_rng(0).normal(size=(3, 6, 7, 2)).astype(np.float32)
        scaled = anchortrack_builder.ScaledFlows(flows, 1, (6, 7))
        np.testing.assert_array_equal(flows[2], scaled[2])
        np.testing.assert_array_equal(flows[1, 4, 5], scaled[1, 4, 5])
        with self.assertRaises(IndexError):
            scaled[3]

    def test_object_radius_is_clamped(self):
        n = anchortrack_builder.normalize_object_radius
        self.assertEqual(3.0, n(None))
        self.assertEqual(3.0, n("not a number"))
        self.assertEqual(3.0, n(float("nan")))
        self.assertEqual(1.0, n(0))
        self.assertEqual(50.0, n(500))
        self.assertEqual(4.5, n("4.5"))


class WindowedDetectionsTest(unittest.TestCase):
    """'Search window only' blob detection must match whole-frame detection."""

    @staticmethod
    def frames_with_blobs(T, H, W, seed=0):
        rng = np.random.default_rng(seed)
        from scipy.ndimage import gaussian_filter
        frames = np.empty((T, H, W), np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        centers = rng.uniform(20, [W - 20, H - 20], size=(30, 2))
        for t in range(T):
            f = gaussian_filter(rng.normal(0, 1, (H, W)).astype(np.float32), 4) * 0.2
            for cx, cy in centers + t:
                f += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 2.0 ** 2)).astype(np.float32)
            frames[t] = f
        return frames, centers

    def test_small_frames_use_exact_whole_frame_detections(self):
        frames, _ = self.frames_with_blobs(2, 256, 256)
        full = anchortrack_builder.LazyDetections(frames, 3.0)
        window = anchortrack_builder.WindowedDetections(frames, 3.0, 48.0, full)
        self.assertTrue(window.exact)
        np.testing.assert_array_equal(full[1], window(1, (100.0, 100.0)))

    def test_large_frames_find_the_same_blobs_near_the_window(self):
        frames, centers = self.frames_with_blobs(1, 768, 768, seed=1)
        full = anchortrack_builder.LazyDetections(frames, 3.0)
        window = anchortrack_builder.WindowedDetections(frames, 3.0, 48.0, full)
        self.assertFalse(window.exact)
        strong = 0.1 * float(full[0][:, 2].max())  # ignore background peaks right at the threshold

        def near(dets, center):
            return {tuple(p[:2].astype(int)) for p in dets
                    if p[2] >= strong and np.hypot(*(p[:2] - center)) <= 48}

        for cx, cy in centers[:10]:
            center = np.array([cx + 5, cy - 7])
            near_full = near(full[0], center)
            near_window = near(window(0, center), center)
            # every blob centre within reach is found by both
            for bx, by in centers:
                if np.hypot(bx - center[0], by - center[1]) <= 44:
                    self.assertTrue(any(np.hypot(bx - x, by - y) <= 1.5 for x, y in near_window),
                                    f"window missed blob at {(bx, by)}")
                    self.assertTrue(any(np.hypot(bx - x, by - y) <= 1.5 for x, y in near_full))
            self.assertEqual(near_full, near_window, f"detections differ near {center}")

    def test_option_changes_the_cached_context(self):
        from tracking_server import _request_flag
        self.assertTrue(_request_flag(True))
        self.assertTrue(_request_flag("true"))
        self.assertTrue(_request_flag(" On "))
        self.assertFalse(_request_flag("false"))
        self.assertFalse(_request_flag(None))
        self.assertFalse(_request_flag(0))


class AnchorTrackServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.videos = {}
        for regime in ("neural", "sperm"):
            video = synth.make(regime, seed=1, T=80, H=256, W=256, n_tracks=3)
            path = root / f"{regime}.tif"
            tifffile.imwrite(path, (video.frames * 60000).astype(np.uint16))
            cls.videos[regime] = (str(path), video)
        cls.output = root

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        with quiet():
            self.server = backend.TrackingServer(None)
        self.addCleanup(self.server._clear_video_accessor_cache)

    def exchange(self, request):
        # Serve on another thread, as the engine does for a client in another
        # process: macOS socket buffers hold only 8 KB, so a larger reply waits
        # in sendall until the client reads it.
        client, server = socket.socketpair()
        handler = threading.Thread(target=self.server._handle_client, args=(server,), daemon=True)
        with client, quiet():
            handler.start()
            client.settimeout(600)
            client.sendall(json.dumps(request).encode("utf-8") + b"\n")
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                pass  # the engine already answered and closed; the reply is buffered
            with client.makefile("r", encoding="utf-8") as response:
                reply = json.load(response)
            handler.join(timeout=60)
        return reply

    def compute_flow(self, path, downsample, **extra):
        flow = self.exchange({"command": "compute_dis_flow", "video_path": path, "save_to_disk": False,
                              "downsample_factor": downsample, **extra})
        self.assertEqual("ok", flow["status"], flow)

    def optimize(self, path, video, method, every, **extra):
        tracks = []
        for i, gt in enumerate(video.tracks):
            anchors = [{"frame": t, "x": float(gt[t, 0]), "y": float(gt[t, 1])}
                       for t in range(0, video.frames.shape[0], every)]
            tracks.append({"track_id": f"cell {i}", "anchors": anchors})
        result = self.exchange({"command": "optimize_tracks", "video_path": path,
                                "correction_method": method, "object_radius": video.object_radius,
                                "tracks": tracks, **extra})
        self.assertEqual("ok", result["status"], result)
        return tracks, result

    def score(self, video, result):
        scores = []
        for gt, track in zip(video.tracks, result["tracks"]):
            pred = np.array([[p["x"], p["y"]] for p in track["frames"]], float)
            scores.append(app(gt, pred))
        return float(np.mean(scores))

    def assert_anchors_kept(self, tracks, result):
        for spec, track in zip(tracks, result["tracks"]):
            by_frame = {p["frame"]: (p["x"], p["y"]) for p in track["frames"]}
            for a in spec["anchors"]:
                self.assertEqual((int(round(a["x"])), int(round(a["y"]))), by_frame[a["frame"]])

    def test_beats_full_blend_on_dense_cells_with_downsampled_flow(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=2)
        tracks, blend = self.optimize(path, video, "full_blend", every=20)
        tracks, anchor = self.optimize(path, video, "anchortrack", every=20)
        self.assert_anchors_kept(tracks, anchor)
        self.assertEqual("anchortrack", anchor["correction_method"])
        at, fb = self.score(video, anchor), self.score(video, blend)
        self.assertGreater(at, 0.85, f"AnchorTrack APP {at:.3f}")
        self.assertGreater(at, fb + 0.10, f"AnchorTrack {at:.3f} vs Full-Blend {fb:.3f}")
        for info in anchor["per_track"]:
            self.assertIn(info["suggested_frame"], range(80))
            self.assertEqual("anchortrack", info["cache_stats"]["method"])

    def test_beats_full_blend_on_fast_particles(self):
        path, video = self.videos["sperm"]
        self.compute_flow(path, downsample=1)
        tracks, blend = self.optimize(path, video, "full_blend", every=20)
        tracks, anchor = self.optimize(path, video, "anchortrack", every=20)
        self.assert_anchors_kept(tracks, anchor)
        at, fb = self.score(video, anchor), self.score(video, blend)
        self.assertGreater(at, fb + 0.30, f"AnchorTrack {at:.3f} vs Full-Blend {fb:.3f}")

    def test_single_track_in_a_clip_uses_global_frame_numbers(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=1, frame_start=10, frame_end=49)
        gt = video.tracks[0]
        anchors = [{"frame": t, "x": float(gt[t, 0]), "y": float(gt[t, 1])} for t in (10, 30, 49)]
        out = self.output / "clip_result.json"
        result = self.exchange({"command": "optimize_track", "video_path": path,
                                "frame_start": 10, "frame_end": 49, "anchors": anchors,
                                "correction_method": "anchortrack", "object_radius": 3.0,
                                "output_path": str(out)})
        self.assertEqual("ok", result["status"], result)
        self.assertIn(result["suggested_frame"], range(10, 50))
        frames = json.loads(out.read_text())["tracks"][0]["frames"]
        self.assertEqual(list(range(10, 50)), [p["frame"] for p in frames])
        by_frame = {p["frame"]: (p["x"], p["y"]) for p in frames}
        for a in anchors:
            self.assertEqual((int(round(a["x"])), int(round(a["y"]))), by_frame[a["frame"]])
        pred = np.array([[p["x"], p["y"]] for p in frames], float)
        self.assertGreater(app(gt[10:50], pred), 0.85)

    def test_first_click_uses_anchortrack_when_selected(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=1)
        gt = video.tracks[1]
        out = self.output / "seed_result.json"
        result = self.exchange({"command": "propagate_track", "video_path": path,
                                "seed_x": float(gt[40, 0]), "seed_y": float(gt[40, 1]), "seed_frame": 40,
                                "correction_method": "anchortrack", "object_radius": 3.0,
                                "output_path": str(out)})
        self.assertEqual("ok", result["status"], result)
        self.assertNotEqual(40, result["suggested_frame"])
        frames = json.loads(out.read_text())["tracks"][0]["frames"]
        self.assertEqual(80, len(frames))
        self.assertEqual((int(round(gt[40, 0])), int(round(gt[40, 1]))), (frames[40]["x"], frames[40]["y"]))

        # Without the option, propagation stays the plain optical-flow path.
        plain = self.exchange({"command": "propagate_track", "video_path": path,
                               "seed_x": float(gt[40, 0]), "seed_y": float(gt[40, 1]), "seed_frame": 40,
                               "output_path": str(out)})
        self.assertEqual("ok", plain["status"], plain)
        self.assertNotIn("suggested_frame", plain)

    def test_context_is_reused_then_released(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=1)
        self.optimize(path, video, "anchortrack", every=40)
        context = self.server._anchortrack_context
        self.assertIsNotNone(context)
        self.optimize(path, video, "anchortrack", every=20)
        self.assertIs(context, self.server._anchortrack_context, "second request must reuse the clip cache")

        # A different object radius rebuilds it; so does "search window only".
        self.optimize(path, video, "anchortrack", every=20, object_radius=5.0)
        self.assertIsNot(context, self.server._anchortrack_context)
        self.assertEqual(5.0, self.server._anchortrack_context.object_radius)
        self.assertFalse(self.server._anchortrack_context.crop_detection)
        context = self.server._anchortrack_context
        _, cropped = self.optimize(path, video, "anchortrack", every=20, object_radius=5.0,
                                   crop_detection="true")
        self.assertIsNot(context, self.server._anchortrack_context)
        self.assertTrue(self.server._anchortrack_context.crop_detection)
        self.assertTrue(cropped["per_track"][0]["cache_stats"]["crop_detection"])
        self.server._clear_video_accessor_cache()
        self.assertIsNone(self.server._anchortrack_context)

    def test_cancel_stops_loading_and_solving(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=1)
        flows = self.server._get_cached_flow(path, {"video_path": path})["flows_np"]
        state = {"armed": False, "calls": 0}

        def cancel_check():
            if state["armed"]:
                state["calls"] += 1
                if state["calls"] > 3:
                    raise backend.OperationCancelledError("Track optimization cancelled")

        # Cancelled while the clip's frames load: nothing half-built is kept.
        state["armed"] = True
        with quiet(), self.assertRaises(backend.OperationCancelledError):
            self.server._anchortrack_builder({"object_radius": 3.0}, path, flows, 1, 256, 256,
                                             None, None, cancel_check)
        self.assertIsNone(self.server._anchortrack_context)

        # Cancelled in the middle of a solve.
        state.update(armed=False, calls=0)
        with quiet():
            builder = self.server._anchortrack_builder({"object_radius": 3.0}, path, flows, 1, 256, 256,
                                                       None, None, cancel_check)
        state["armed"] = True
        gt = video.tracks[0]
        with self.assertRaises(backend.OperationCancelledError):
            builder.build_track([(0, float(gt[0, 0]), float(gt[0, 1])),
                                 (79, float(gt[79, 0]), float(gt[79, 1]))])

        # The cached context is still usable afterwards.
        state["armed"] = False
        track = builder.build_track([(0, float(gt[0, 0]), float(gt[0, 1])),
                                     (79, float(gt[79, 0]), float(gt[79, 1]))])
        self.assertEqual((80, 2), track.shape)

if __name__ == "__main__":
    unittest.main()
