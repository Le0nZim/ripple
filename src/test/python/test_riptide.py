"""RIPTIDE correction style: the algorithm on small scenes with known answers, then through the server.

The scenes are rendered here (bright Gaussian spots on a noisy background, exact tracks). The flow handed
to the solver is the true motion plus a constant bias, so plain flow integration drifts at a known rate
and the template lock has something to correct. Server tests use the synthetic videos of synth_video.py
and RIPPLE's own DIS flow.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import riptide  # noqa: E402
import tracking_server as backend  # noqa: E402
import synth_video as synth  # noqa: E402
from synth_video import app  # noqa: E402


def quiet():
    stack = contextlib.ExitStack()
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
    return stack


def spot_scene(T=60, H=96, W=112, bias=(0.25, -0.15), seed=0, sigma=1.6, noise=0.03):
    """Three spots on smooth paths. Returns frames, biased flow (T-1, H, W, 2) and tracks (3, T, 2)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float32)
    tracks = np.stack([
        np.stack([30 + 0.6 * t, 30 + 8 * np.sin(t / 9.0)], 1),
        np.stack([80 - 0.4 * t, 60 + 0.3 * t], 1),
        np.stack([42 + 6 * np.cos(t / 7.0), 70 - 0.35 * t], 1),      # passes within 12 px of track 0
    ]).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    frames = np.empty((T, H, W), np.float32)
    for k in range(T):
        img = rng.normal(0.0, noise, (H, W)).astype(np.float32)
        for x, y in tracks[:, k]:
            img += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma * sigma))
        frames[k] = img
    # Flow: each pixel takes the motion of the nearest spot, plus the bias.
    flows = np.empty((T - 1, H, W, 2), np.float32)
    for k in range(T - 1):
        d2 = np.stack([(xx - x) ** 2 + (yy - y) ** 2 for x, y in tracks[:, k]])
        nearest = d2.argmin(0)
        step = tracks[:, k + 1] - tracks[:, k]
        flows[k, ..., 0] = step[nearest, 0] + bias[0]
        flows[k, ..., 1] = step[nearest, 1] + bias[1]
    return frames, flows, tracks


def flow_blend(clip, anchors, T):
    """Full-Blend with sub-pixel flow sampling: what RIPTIDE must reduce to without image evidence."""
    P = riptide.Params()
    A = sorted(anchors)
    out = np.zeros((T, 2), np.float32)
    for a, b in zip(A[:-1], A[1:]):
        n = b[0] - a[0]
        f, _ = riptide.Chain(clip, P, a[0], a[1], a[2], 1, guided=False).segment(n)
        k, _ = riptide.Chain(clip, P, b[0], b[1], b[2], -1, guided=False).segment(n)
        w = np.linspace(0, 1, n + 1, dtype=np.float32)[:, None]
        out[a[0]:b[0] + 1] = (1 - w) * f + w * k[::-1]
    first, last = A[0], A[-1]
    if first[0] > 0:
        out[:first[0] + 1] = riptide.Chain(clip, P, first[0], first[1], first[2], -1, guided=False).segment(first[0])[0][::-1]
    if last[0] < T - 1:
        out[last[0]:] = riptide.Chain(clip, P, last[0], last[1], last[2], 1, guided=False).segment(T - 1 - last[0])[0]
    return out


class ClipTest(unittest.TestCase):
    def test_window_replicates_the_frame_edge(self):
        frames = np.arange(2 * 5 * 6, dtype=np.float32).reshape(2, 5, 6)
        clip = riptide.Clip.from_array(frames, np.zeros((1, 5, 6, 2), np.float32))
        win = clip.window(1, 0, 0, 2)
        self.assertEqual((5, 5), win.shape)
        self.assertEqual(np.float32, win.dtype)
        np.testing.assert_array_equal(win[2:, 2:], frames[1, :3, :3])
        np.testing.assert_array_equal(win[0, :], win[2, :])           # rows above the frame repeat row 0
        np.testing.assert_array_equal(win[:, 0], win[:, 2])
        far = clip.window(0, 40, 40, 1)                               # wholly outside: the corner pixel
        np.testing.assert_array_equal(far, np.full((3, 3), frames[0, -1, -1]))

    def test_colour_frames_are_averaged_and_integers_accepted(self):
        frames = np.zeros((2, 8, 8, 3), np.uint8)
        frames[..., 0], frames[..., 1], frames[..., 2] = 30, 60, 90
        clip = riptide.Clip.from_array(frames, np.zeros((1, 8, 8, 2), np.float32))
        np.testing.assert_allclose(clip.window(0, 4, 4, 1), 60.0)

    def test_flow_is_sampled_bilinearly_on_a_coarser_grid(self):
        flows = np.zeros((1, 4, 5, 2), np.float32)
        flows[0, ..., 0] = np.arange(5, dtype=np.float32)[None, :] * 2.0     # dx grows 2 px per grid cell
        flows[0, ..., 1] = 1.5
        clip = riptide.Clip.from_array(np.zeros((2, 8, 10), np.float32), flows, flow_scale=2)
        dx, dy = clip.flow(0, 3.0, 2.0)                                        # grid x = 1.5
        self.assertAlmostEqual(3.0, dx, places=5)
        self.assertAlmostEqual(1.5, dy, places=5)
        many = clip.flow_many(0, np.array([[3.0, 2.0], [0.0, 0.0], [100.0, 100.0]], np.float32))
        np.testing.assert_allclose(many[:, 0], [3.0, 0.0, 8.0], atol=1e-2)

    def test_stepping_back_undoes_a_forward_step(self):
        yy, xx = np.mgrid[0:20, 0:24].astype(np.float32)
        flows = np.stack([1.5 + 0.08 * xx, -0.7 + 0.05 * yy], -1)[None]       # smooth, spatially varying
        clip = riptide.Clip.from_array(np.zeros((2, 20, 24), np.float32), flows)
        fx, fy = 9.3, 6.6
        dx, dy = clip.flow(0, fx, fy)
        bx, by = clip.back_step(0, fx + dx, fy + dy)
        self.assertAlmostEqual(fx, bx, places=2)
        self.assertAlmostEqual(fy, by, places=2)

    def test_flow_and_clip_must_agree_on_length(self):
        with self.assertRaises(ValueError):
            riptide.Clip.from_array(np.zeros((5, 8, 8), np.float32), np.zeros((3, 8, 8, 2), np.float32))


class TemplateTest(unittest.TestCase):
    def test_object_radius_follows_the_size_of_the_spot(self):
        yy, xx = np.mgrid[0:80, 0:80].astype(np.float32)
        radii = []
        for sigma in (1.4, 2.8, 5.6):
            frame = np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / (2 * sigma * sigma))[None]
            clip = riptide.Clip.from_array(np.repeat(frame, 2, 0), np.zeros((1, 80, 80, 2), np.float32))
            radii.append(riptide.object_radius(clip, 0, 40, 40))
        self.assertLess(radii[0], radii[1])
        self.assertLess(radii[1], radii[2])
        self.assertTrue(1.4 <= radii[0] <= 3.0, radii)

    def test_a_small_spot_on_a_large_one_is_measured_as_small(self):
        yy, xx = np.mgrid[0:80, 0:80].astype(np.float32)
        frame = (np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / (2 * 14.0 ** 2))
                 + 0.8 * np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / (2 * 1.4 ** 2)))[None]
        clip = riptide.Clip.from_array(np.repeat(frame, 2, 0), np.zeros((1, 80, 80, 2), np.float32))
        self.assertLess(riptide.object_radius(clip, 0, 40, 40), 4.0)

    def test_flat_patch_gives_no_template(self):
        self.assertIsNone(riptide.lock_template(np.full((7, 7), 3.0, np.float32)))

    def test_template_matches_the_object_after_rotation(self):
        import cv2
        yy, xx = np.mgrid[0:21, 0:21].astype(np.float32) - 10
        rod = np.exp(-(xx ** 2 / (2 * 5.0 ** 2) + yy ** 2 / (2 * 1.5 ** 2))).astype(np.float32)   # elongated
        turned = np.ascontiguousarray(rod.T)
        raw = (rod - rod.mean()) / rod.std()
        locked = riptide.lock_template(rod)
        score = lambda tpl: float(cv2.matchTemplate(turned, tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)[0, 0])
        self.assertGreater(score(locked), score(raw) + 0.2)


class SpliceTest(unittest.TestCase):
    def setUp(self):
        self.n = 21
        t = np.arange(self.n, dtype=np.float32)
        self.f = np.stack([t, np.zeros(self.n, np.float32)], 1)
        self.zero = np.zeros(self.n)

    def test_chains_that_never_agree_are_cross_faded_like_full_blend(self):
        b = self.f + np.array([0.0, 30.0], np.float32)
        path, a = riptide.splice(self.f, b, self.zero, self.zero, delta=1.5, eps=1e-3)
        np.testing.assert_allclose(a, np.linspace(0, 1, self.n), atol=1e-6)
        np.testing.assert_allclose(path[:, 1], 30.0 * np.linspace(0, 1, self.n), atol=1e-4)

    def test_chains_that_agree_everywhere_give_that_path(self):
        path, _ = riptide.splice(self.f, self.f.copy(), self.zero, self.zero, delta=1.5, eps=1e-3)
        np.testing.assert_allclose(path, self.f, atol=1e-6)

    def test_hand_over_happens_where_the_chains_meet(self):
        b = self.f + np.array([0.0, 30.0], np.float32)
        b[8:12] = self.f[8:12]                                  # they coincide on frames 8-11 only
        path, a = riptide.splice(self.f, b, self.zero, self.zero, delta=1.5, eps=1e-3)
        np.testing.assert_allclose(path[:8], self.f[:8], atol=0.05)   # forward chain before
        np.testing.assert_allclose(path[12:], b[12:], atol=0.05)      # backward chain after
        self.assertEqual(0.0, a[0])
        self.assertEqual(1.0, a[-1])

    def test_a_chain_that_lost_the_object_hands_over_before_that(self):
        b = self.f + np.array([0.0, 30.0], np.float32)
        hz_f = self.zero.copy()
        hz_f[6:] = 3.0                                          # forward chain coasts from frame 6 on
        path, a = riptide.splice(self.f, b, hz_f, self.zero, delta=1.5, eps=1e-3)
        self.assertGreater(a[7], 0.85)                          # by frame 7 the backward chain is in charge
        np.testing.assert_allclose(path[10:], b[10:], atol=0.5)

    def test_segments_of_two_frames(self):
        f = np.array([[0, 0], [1, 1]], np.float32)
        b = np.array([[5, 5], [2, 2]], np.float32)
        path, a = riptide.splice(f, b, np.zeros(2), np.zeros(2), delta=1.5, eps=1e-3)
        np.testing.assert_allclose(path, [[0, 0], [2, 2]])


class SolverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.flows, cls.tracks = spot_scene()
        cls.T = cls.frames.shape[0]

    def clip(self):
        return riptide.Clip.from_array(self.frames, self.flows)

    def test_one_click_stays_on_the_spot_while_flow_drifts(self):
        clip = self.clip()
        solver = riptide.Riptide(clip)
        for gt in self.tracks:
            click = [(0, float(gt[0, 0]), float(gt[0, 1]))]
            locked = solver.solve(click)
            drift = flow_blend(clip, click, self.T)
            self.assertLess(np.abs(locked - gt).max(), 1.0)
            self.assertGreater(np.linalg.norm(drift[-1] - gt[-1]), 12.0)     # bias * 59 frames
            self.assertGreater(app(gt, locked), app(gt, drift) + 0.3)
            np.testing.assert_array_equal(locked[0], np.float32(click[0][1:]))
        self.assertEqual("guided", solver.family)

    def test_clicks_are_kept_and_a_wrong_stretch_is_repaired(self):
        clip = self.clip()
        solver = riptide.Riptide(clip)
        gt = self.tracks[1]
        anchors = [(t, float(gt[t, 0]), float(gt[t, 1])) for t in (0, 25, 59)]
        path = solver.solve(anchors)
        for t, x, y in anchors:
            np.testing.assert_allclose(path[t], (x, y), atol=1e-5)
        self.assertLess(np.abs(path - gt).max(), 1.0)
        # dict input is accepted and gives the same answer
        np.testing.assert_array_equal(path, solver.solve({t: (x, y) for t, x, y in anchors}))

    def test_without_image_evidence_it_is_the_flow_blend(self):
        flat = np.full_like(self.frames, 0.5)                    # nothing to lock on
        clip = riptide.Clip.from_array(flat, self.flows)
        solver = riptide.Riptide(clip)
        gt = self.tracks[0]
        anchors = [(t, float(gt[t, 0]), float(gt[t, 1])) for t in (5, 30, 50)]
        np.testing.assert_allclose(solver.solve(anchors), flow_blend(clip, anchors, self.T), atol=1e-3)

    def test_track_falls_back_to_flow_when_flow_predicts_the_clicks_better(self):
        # The image shows spots that do NOT move with the flow: the flow is exact for the clicked
        # point, the template pulls towards a stationary spot.
        T, H, W = 50, 64, 64
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        still = np.exp(-((xx - 20) ** 2 + (yy - 32) ** 2) / (2 * 1.6 ** 2))
        frames = np.repeat(still[None], T, 0) + np.random.default_rng(1).normal(0, 0.02, (T, H, W)).astype(np.float32)
        flows = np.zeros((T - 1, H, W, 2), np.float32)
        flows[..., 0] = 0.5                                          # the tracked point moves right
        gt = np.stack([20 + 0.5 * np.arange(T), np.full(T, 32.0)], 1).astype(np.float32)
        clip = riptide.Clip.from_array(frames, flows)
        solver = riptide.Riptide(clip)
        anchors = [(t, float(gt[t, 0]), float(gt[t, 1])) for t in (0, 16, 33, 49)]
        path = solver.solve(anchors)
        self.assertEqual("flow", solver.family)
        self.assertLess(np.abs(path - gt).max(), 0.5)
        # one click alone has no evidence yet and stays with the guided chain
        solver.solve(anchors[:1])
        self.assertEqual("guided", solver.family)

    def test_flow_trust_is_learned_from_the_clicks(self):
        # Same scene, but the flow carries no motion at all: plain flow misses every next click by far.
        clip = riptide.Clip.from_array(self.frames, np.zeros_like(self.flows))
        solver = riptide.Riptide(clip)
        gt = self.tracks[0]
        solver.solve([(0, float(gt[0, 0]), float(gt[0, 1]))])
        self.assertEqual(2.0, solver.level)
        path = solver.solve([(t, float(gt[t, 0]), float(gt[t, 1])) for t in (0, 20, 40, 59)])
        self.assertGreater(solver.level, 2.0)
        self.assertGreater(app(gt, path), 0.6)

    def test_a_new_click_reuses_the_chains_of_the_others(self):
        clip = self.clip()
        solver = riptide.Riptide(clip)
        gt = self.tracks[2]
        two = [(t, float(gt[t, 0]), float(gt[t, 1])) for t in (0, 59)]
        first = solver.solve(two)
        chains = dict(solver._chains)
        again = solver.solve(two)
        np.testing.assert_array_equal(first, again)
        self.assertEqual(set(chains), set(solver._chains))
        solver.solve(two + [(30, float(gt[30, 0]), float(gt[30, 1]))])
        new = [k for k in solver._chains if k not in chains]
        self.assertTrue(all(k[0] == 30 for k in new), new)           # only chains leaving the new click
        for key, chain in chains.items():
            self.assertIs(chain, solver._chains[key])

    def test_cache_stays_within_its_budget(self):
        clip = self.clip()
        solver = riptide.Riptide(clip, riptide.Params(max_chain_steps=150, max_segments=2))
        gt = self.tracks[0]
        for last in (59, 50, 40, 30):
            solver.solve([(0, float(gt[0, 0]), float(gt[0, 1])), (last, float(gt[last, 0]), float(gt[last, 1]))])
        self.assertLessEqual(len(solver._segments), 2)
        self.assertLessEqual(sum(len(c.pos) for c in solver._chains.values()), 150 + 61)

    def test_suggests_a_frame_away_from_the_clicks(self):
        clip = self.clip()
        solver = riptide.Riptide(clip)
        gt = self.tracks[0]
        self.assertIsNone(solver.suggest())
        solver.solve([(0, float(gt[0, 0]), float(gt[0, 1])), (20, float(gt[20, 0]), float(gt[20, 1]))])
        frame = solver.suggest()
        self.assertIn(frame, range(self.T))
        self.assertNotIn(frame, (0, 1, 19, 20, 21))
        self.assertEqual((self.T,), solver.expected_error.shape)
        self.assertEqual(0.0, solver.expected_error[20])
        # the open end after the last click is less certain than the bridged part
        self.assertGreater(solver.expected_error[59], solver.expected_error[10])
        tiny = riptide.Clip.from_array(self.frames[:2], self.flows[:1])
        s2 = riptide.Riptide(tiny)
        s2.solve([(0, 30.0, 30.0), (1, 30.5, 30.0)])
        self.assertIsNone(s2.suggest())

    def test_suggestion_stays_inside_the_frames_the_track_keeps(self):
        # A track trimmed to frames 25-40 (say, a daughter that leaves the field of view):
        # the least certain frame of the whole clip is not one it has.
        clip = self.clip()
        builder = riptide.RiptideBuilder(riptide.Riptide(clip), input_dims=self.frames.shape[1:3])
        gt = self.tracks[0]
        click = [(25, float(gt[25, 0]), float(gt[25, 1]))]
        builder.build_track(click)
        self.assertNotIn(builder.last_suggestion, range(25, 41))
        builder.build_track(click, suggest_range=(25, 40))
        self.assertIn(builder.last_suggestion, range(27, 41), "not next to the click, inside the range")
        builder.build_track(click, suggest_range=(25, 26))
        self.assertEqual(26, builder.last_suggestion, "next to the click when nothing else is left")
        builder.build_track(click, suggest_range=(25, 25))
        self.assertIsNone(builder.last_suggestion, "the only frame left is the click")

    def test_rejects_bad_anchors(self):
        solver = riptide.Riptide(self.clip())
        with self.assertRaises(ValueError):
            solver.solve([])
        with self.assertRaises(ValueError):
            solver.solve([(self.T, 10.0, 10.0)])
        with self.assertRaises(TypeError):
            riptide.Params(no_such_setting=1)

    def test_clicks_at_the_frame_edge(self):
        solver = riptide.Riptide(self.clip())
        path = solver.solve([(0, 0.0, 0.0), (59, 111.0, 95.0)])
        self.assertTrue(np.isfinite(path).all())
        self.assertGreaterEqual(path.min(), 0.0)
        self.assertLessEqual(path[:, 0].max(), 111.0)
        self.assertLessEqual(path[:, 1].max(), 95.0)

    def test_cancel_stops_a_solve_and_leaves_the_solver_usable(self):
        class Cancelled(Exception):
            pass

        state = {"armed": True}

        def cancel_check():
            if state["armed"]:
                raise Cancelled()

        solver = riptide.Riptide(self.clip(), cancel_check=cancel_check)
        gt = self.tracks[0]
        anchors = [(0, float(gt[0, 0]), float(gt[0, 1])), (59, float(gt[59, 0]), float(gt[59, 1]))]
        with self.assertRaises(Cancelled):
            solver.solve(anchors)
        state["armed"] = False
        self.assertLess(np.abs(solver.solve(anchors) - gt).max(), 1.0)


class RiptideServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.videos = {}
        for regime in ("pinned", "neural"):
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
        client, server = socket.socketpair()
        handler = threading.Thread(target=self.server._handle_client, args=(server,), daemon=True)
        with client, quiet():
            handler.start()
            client.settimeout(600)
            client.sendall(json.dumps(request).encode("utf-8") + b"\n")
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            with client.makefile("r", encoding="utf-8") as response:
                reply = json.load(response)
            handler.join(timeout=60)
        return reply

    def compute_flow(self, path, downsample, **extra):
        flow = self.exchange({"command": "compute_dis_flow", "video_path": path, "save_to_disk": False,
                              "downsample_factor": downsample, **extra})
        self.assertEqual("ok", flow["status"], flow)

    def optimize(self, path, video, method, frames):
        tracks = []
        for i, gt in enumerate(video.tracks):
            anchors = [{"frame": t, "x": float(gt[t, 0]), "y": float(gt[t, 1])} for t in frames]
            tracks.append({"track_id": f"cell {i}", "anchors": anchors})
        result = self.exchange({"command": "optimize_tracks", "video_path": path,
                                "correction_method": method, "tracks": tracks})
        self.assertEqual("ok", result["status"], result)
        return tracks, result

    def score(self, video, result):
        return float(np.mean([app(gt, np.array([[p["x"], p["y"]] for p in track["frames"]], float))
                              for gt, track in zip(video.tracks, result["tracks"])]))

    def test_tutorial_clip_one_correction_on_the_last_frame_fixes_the_dim_neuron(self):
        """The tutorial's story, on the clip that ships with RIPPLE and with its settings (DIS at full resolution,
        RIPTIDE): one click on the dim neuron at (98, 33) slips off it in the middle of the clip, and one correction
        at (118, 6) on the last frame puts the whole track back. On-target means within 3 px of the reference
        positions in jellyfish_neurons_truth.json, as Tutorial.accuracy counts it."""
        resources = Path(__file__).resolve().parents[2] / "main" / "resources" / "tutorial"
        clip = str(resources / "jellyfish_neurons.tif")
        target = json.loads((resources / "jellyfish_neurons_truth.json").read_text(encoding="utf-8"))["objects"][0]
        self.assertIn("tutorial target", target["name"])
        truth = np.array(target["positions"], float)
        self.compute_flow(clip, downsample=1)

        def on_target(anchors):
            result = self.exchange({"command": "optimize_tracks", "video_path": clip, "correction_method": "riptide",
                                    "tracks": [{"track_id": "tutorial", "anchors": [
                                        {"frame": f, "x": x, "y": y} for f, x, y in anchors]}]})
            self.assertEqual("ok", result["status"], result)
            track = np.full_like(truth, np.nan)
            for p in result["tracks"][0]["frames"]:
                track[p["frame"]] = (p["x"], p["y"])
            return float(np.mean(np.hypot(*(track - truth).T) <= 3.0))

        one_click = on_target([(0, 98.0, 33.0)])
        corrected = on_target([(0, 98.0, 33.0), (len(truth) - 1, 118.0, 6.0)])
        self.assertLess(one_click, 0.6, f"one click stays on the dim neuron on {one_click:.0%} of frames")
        self.assertGreaterEqual(corrected, 0.95, f"after the correction: {corrected:.0%} of frames")

    def test_beats_full_blend_with_few_clicks_on_downsampled_flow(self):
        for regime, floor in (("pinned", 0.95), ("neural", 0.70)):
            path, video = self.videos[regime]
            self.compute_flow(path, downsample=2)
            tracks, blend = self.optimize(path, video, "full_blend", frames=(0, 79))
            tracks, rip = self.optimize(path, video, "riptide", frames=(0, 79))
            self.assertEqual("riptide", rip["correction_method"])
            for spec, track in zip(tracks, rip["tracks"]):
                by_frame = {p["frame"]: (p["x"], p["y"]) for p in track["frames"]}
                self.assertEqual(80, len(by_frame))
                for a in spec["anchors"]:
                    self.assertEqual((int(round(a["x"])), int(round(a["y"]))), by_frame[a["frame"]])
            rt, fb = self.score(video, rip), self.score(video, blend)
            self.assertGreater(rt, floor, f"{regime}: RIPTIDE APP {rt:.3f}")
            self.assertGreater(rt, fb + 0.05, f"{regime}: RIPTIDE {rt:.3f} vs Full-Blend {fb:.3f}")
            for info in rip["per_track"]:
                self.assertIn(info["suggested_frame"], range(80))
                self.assertEqual("riptide", info["cache_stats"]["method"])
                self.assertIn(info["cache_stats"]["model"], ("guided", "flow"))

    def test_single_track_in_a_clip_uses_global_frame_numbers(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=1, frame_start=10, frame_end=49)
        gt = video.tracks[0]
        anchors = [{"frame": t, "x": float(gt[t, 0]), "y": float(gt[t, 1])} for t in (10, 30, 49)]
        out = self.output / "clip_result.json"
        result = self.exchange({"command": "optimize_track", "video_path": path,
                                "frame_start": 10, "frame_end": 49, "anchors": anchors,
                                "correction_method": "riptide", "output_path": str(out)})
        self.assertEqual("ok", result["status"], result)
        self.assertIn(result["suggested_frame"], range(10, 50))
        frames = json.loads(out.read_text())["tracks"][0]["frames"]
        self.assertEqual(list(range(10, 50)), [p["frame"] for p in frames])
        pred = np.array([[p["x"], p["y"]] for p in frames], float)
        self.assertGreater(app(gt[10:50], pred), 0.75)
        by_frame = {p["frame"]: (p["x"], p["y"]) for p in frames}
        for a in anchors:
            self.assertEqual((int(round(a["x"])), int(round(a["y"]))), by_frame[a["frame"]])

    def test_first_click_uses_riptide_by_default(self):
        path, video = self.videos["pinned"]
        self.compute_flow(path, downsample=2)
        gt = video.tracks[1]
        out = self.output / "seed_result.json"
        seed = {"command": "propagate_track", "video_path": path, "seed_x": float(gt[40, 0]),
                "seed_y": float(gt[40, 1]), "seed_frame": 40, "output_path": str(out)}

        def track(result):
            self.assertEqual("ok", result["status"], result)
            return [(p["x"], p["y"]) for p in json.loads(out.read_text())["tracks"][0]["frames"]]

        result = self.exchange({**seed, "correction_method": "riptide"})
        frames = track(result)
        self.assertNotIn(result["suggested_frame"], (39, 40, 41))
        self.assertEqual(80, len(frames))
        self.assertEqual((int(round(gt[40, 0])), int(round(gt[40, 1]))), frames[40])
        locked = app(gt, np.array(frames, float))

        default = self.exchange(seed)                     # no style named: RIPTIDE
        self.assertEqual(frames, track(default))
        self.assertEqual(result["suggested_frame"], default["suggested_frame"])

        plain = self.exchange({**seed, "correction_method": "full_blend"})    # plain optical flow
        drift = app(gt, np.array(track(plain), float))
        self.assertNotIn("suggested_frame", plain)
        self.assertGreaterEqual(locked, drift)

    def test_cache_is_reused_then_released(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=2)
        self.optimize(path, video, "riptide", frames=(0, 79))
        context = self.server._riptide_context
        self.assertIsNotNone(context)
        chains = context["solver"].cache_stats()["chains_cached"]
        self.optimize(path, video, "riptide", frames=(0, 40, 79))
        self.assertIs(context, self.server._riptide_context, "second request must reuse the clip cache")
        self.assertGreater(context["solver"].cache_stats()["chains_cached"], chains)
        self.server._clear_video_accessor_cache()
        self.assertIsNone(self.server._riptide_context)

    def test_freeing_memory_releases_the_cache_and_the_video_file(self):
        # The app frees the engine's memory before it computes or loads another clip's flow
        # (clear_memory) and when it opens another video (clear_cache). The cache holds the
        # old flow and keeps the video file open, which Windows then cannot delete.
        path, video = self.videos["pinned"]
        for command in ("clear_memory", "clear_cache"):
            self.compute_flow(path, downsample=2)
            self.optimize(path, video, "riptide", frames=(0, 79))
            reader = self.server._riptide_context["reader"]
            self.assertEqual("ok", self.exchange({"command": command})["status"])
            self.assertIsNone(self.server._riptide_context, command)
            self.assertIsNone(reader._fh, f"{command} left the video file open")

    def test_a_new_flow_never_reuses_the_cache_of_the_old_one(self):
        # Large flows are kept in a float16 wrapper that the solver does not reference (it reads
        # the raw array). Matching the flow by id() let a new wrapper, allocated where the freed
        # old one was, pick up the cache built on the old flow.
        frames, flows, _ = spot_scene(T=12)
        path = str(self.output / "spots.tif")
        tifffile.imwrite(path, frames)
        _, H, W = frames.shape
        with quiet():
            for _ in range(20):
                old = backend.MemoryEfficientFlowArray(flows)
                self.server._riptide_builder(path, old, 1, H, W, None, None, None)
                context = self.server._riptide_context
                del old
                new = backend.MemoryEfficientFlowArray(flows + 1.0)
                self.server._riptide_builder(path, new, 1, H, W, None, None, None)
                self.assertIsNot(context, self.server._riptide_context)
                self.assertIs(new, self.server._riptide_context["flows"])

    def test_compressed_tiff_gives_the_same_track(self):
        # An uncompressed stack is read a window at a time straight from the file; a compressed one
        # goes through the video accessor. Same pixels, so the same track.
        path, video = self.videos["pinned"]
        packed = str(self.output / "pinned_zlib.tif")
        tifffile.imwrite(packed, (video.frames * 60000).astype(np.uint16), compression="zlib")
        results = []
        for source in (path, packed):
            self.compute_flow(source, downsample=2)
            _, rip = self.optimize(source, video, "riptide", frames=(0, 40, 79))
            results.append([[(p["x"], p["y"]) for p in track["frames"]] for track in rip["tracks"]])
            reader = self.server._riptide_context["reader"]
            # Both are read frame by frame from the file; neither is loaded whole.
            self.assertEqual("TiffFrameReader", type(reader).__name__)
        self.assertEqual(results[0], results[1])

    def test_cancel_stops_a_solve(self):
        path, video = self.videos["neural"]
        self.compute_flow(path, downsample=2)
        flows = self.server._get_cached_flow(path, {"video_path": path})["flows_np"]
        state = {"armed": False}

        def cancel_check():
            if state["armed"]:
                raise backend.OperationCancelledError("Track optimization cancelled")

        with quiet():
            builder = self.server._riptide_builder(path, flows, 2, 256, 256, None, None, cancel_check)
        gt = video.tracks[0]
        anchors = [(0, float(gt[0, 0]), float(gt[0, 1])), (79, float(gt[79, 0]), float(gt[79, 1]))]
        state["armed"] = True
        with self.assertRaises(backend.OperationCancelledError):
            builder.build_track(anchors)
        state["armed"] = False
        track = builder.build_track(anchors)
        self.assertEqual((80, 2), track.shape)
        self.assertEqual(np.int32, track.dtype)


if __name__ == "__main__":
    unittest.main()
