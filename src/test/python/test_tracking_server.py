"""Regression tests against the real CPU tracking backend (no model downloads)."""

import contextlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "main" / "python"))
import tracking_server as backend


class TrackingServerRegressionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.video = str(self.output / "neurons.tif")
        with contextlib.redirect_stdout(io.StringIO()):
            self.server = backend.TrackingServer(None)
        self.addCleanup(self.server._clear_video_accessor_cache)

    def cache_flow(self, start=10, end=13, dx=1):
        flows = np.zeros((end - start, 32, 32, 2), dtype=np.float32)
        flows[..., 0] = dx
        entry = {"flows_np": flows, "metadata": {
            "method": "dis", "frame_start": start, "frame_end": end,
            "resized_shape": (end - start + 1, 32, 32),
            "original_shape": (20, 32, 32), "flow_to_input_scale": 1,
        }}
        self.server._remember_flow(self.video, entry, frame_start=start, frame_end=end)
        return entry

    def request(self, **kwargs):
        return {"video_path": self.video, "frame_start": 10, "frame_end": 13,
                "output_path": str(self.output / "result.json"), **kwargs}

    # Tests on cache_flow() have optical flow but no video file. RIPTIDE, the default
    # correction style, reads the video, so they name the flow-only style they test.
    def flow_only_request(self, **kwargs):
        return self.request(correction_method="full_blend", **kwargs)

    def exchange(self, request):
        # Serve on another thread, as the engine does for a client in another
        # process: macOS socket buffers hold only 8 KB, so a larger reply waits
        # in sendall until the client reads it.
        client, server = socket.socketpair()
        handler = threading.Thread(target=self.server._handle_client, args=(server,), daemon=True)
        with client:
            handler.start()
            client.settimeout(120)
            client.sendall(json.dumps(request).encode("utf-8") + b"\n")
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                pass  # the engine already answered and closed (quick errors); the reply is buffered
            with client.makefile("r", encoding="utf-8") as response:
                reply = json.load(response)
            handler.join(timeout=60)
        return reply

    def test_cache_never_substitutes_another_clip_or_full_video(self):
        entry = self.cache_flow()
        self.assertIs(entry, self.server._get_cached_flow(self.video, self.request()))
        self.assertIsNone(self.server._get_cached_flow(
            self.video, {"frame_start": 13, "frame_end": 16}))
        self.assertIsNone(self.server._get_cached_flow(self.video, {}))

    def test_memory_status_counts_shared_flow_only_once(self):
        entry = self.cache_flow()
        self.assertEqual(entry["flows_np"].nbytes,
                         self.server._memory_status({})["flow_cache_bytes"])

    def test_full_video_disk_lookup_rejects_clip_only_cache(self):
        (self.output / "neurons_dis_32x32_ds2_f10-13_optical_flow.npz").touch()
        found = self.server._find_existing_flow_file(
            str(self.output / "neurons_dis_optical_flow.npz"), "dis", downsample_factor=2)
        self.assertIsNone(found)

    def test_batch_anchors_keep_global_frame_numbers(self):
        self.cache_flow()
        result = self.server._optimize_tracks(self.flow_only_request(tracks=[{
            "track_id": "neuron α", "anchors": [
                {"frame": 10, "x": 8, "y": 8},
                {"frame": 13, "x": 11, "y": 8},
            ],
        }]))
        frames = result["tracks"][0]["frames"]
        self.assertEqual(list(range(10, 14)), [p["frame"] for p in frames])
        self.assertEqual(list(range(8, 12)), [p["x"] for p in frames])
        with open(result["output_path"]) as handle:
            self.assertEqual(result["tracks"], json.load(handle)["tracks"])

    def test_batch_seed_uses_clip_local_index(self):
        self.cache_flow()
        result = self.server._optimize_tracks(self.flow_only_request(tracks=[{
            "track_id": "neuron", "seed": {"frame": 11, "x": 9, "y": 8},
        }]))
        frames = result["tracks"][0]["frames"]
        self.assertEqual(list(range(8, 12)), [p["x"] for p in frames])

    def test_invalid_anchor_reports_track_and_range(self):
        self.cache_flow()
        with self.assertRaisesRegex(ValueError, "neuron.*frame.*9.*10.*13"):
            self.server._optimize_tracks(self.flow_only_request(tracks=[{
                "track_id": "neuron", "anchors": [{"frame": 9, "x": 8, "y": 8}],
            }]))

    def test_empty_anchors_report_validation_error(self):
        self.cache_flow()
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.server._optimize_track(self.request(anchors=[]))

    def test_blob_accessor_reads_only_requested_clip(self):
        volume = np.stack([np.full((32, 32), i, dtype=np.uint16) for i in range(20)])
        for compression in (None, "deflate"):
            with self.subTest(compression=compression):
                tifffile.imwrite(self.video, volume, photometric="minisblack", compression=compression)
                accessor = self.server._get_or_create_video_accessor(
                    self.video, 16, 16, use_cache=False, frame_start=10, frame_end=13)
                try:
                    self.assertEqual((4, 16, 16), accessor.shape)
                    np.testing.assert_array_equal(accessor.get_patch(0, 0, 2, 0, 2), 10)
                    np.testing.assert_array_equal(accessor.get_patch(3, 0, 2, 0, 2), 13)
                finally:
                    accessor.close()

    def test_full_video_accessor_still_resizes_patches(self):
        tifffile.imwrite(self.video, np.ones((5, 32, 32), np.uint8), photometric="minisblack")
        accessor = self.server._get_or_create_video_accessor(self.video, 16, 16, use_cache=False)
        try:
            self.assertEqual((5, 16, 16), accessor.shape)
            self.assertEqual((16, 16), accessor.get_patch(0, 0, 32, 0, 32).shape)
        finally:
            accessor.close()

    def test_blob_accessor_cache_does_not_reuse_previous_clip(self):
        volume = np.stack([np.full((32, 32), i, dtype=np.uint16) for i in range(20)])
        tifffile.imwrite(self.video, volume, photometric="minisblack")
        first = self.server._get_or_create_video_accessor(
            self.video, 32, 32, frame_start=0, frame_end=10)
        second = self.server._get_or_create_video_accessor(
            self.video, 32, 32, frame_start=10, frame_end=19)
        self.assertIsNot(first, second)
        self.assertIsNone(first._memmap)
        np.testing.assert_array_equal(second.get_patch(0, 0, 2, 0, 2), 10)

    def test_load_legacy_dis_flow_infers_scale_from_height_not_frames(self):
        flow_file = self.output / "legacy.npz"
        np.savez(flow_file, flows=np.zeros((3, 16, 16, 2), np.float32),
                 resized_shape=(4, 32, 32))
        result = self.server._load_flow(self.request(flow_path=str(flow_file), method="dis"))
        self.assertEqual("ok", result["status"])
        self.assertEqual(2, result["flow_to_input_scale"])

    def test_dis_lookup_ignores_dis_ultrafast_files(self):
        (self.output / "neurons_dis_fast_32x32_optical_flow.npz").touch()
        base = str(self.output / "neurons_dis_optical_flow.npz")
        self.assertIsNone(self.server._find_existing_flow_file(base, "dis", downsample_factor=2))
        (self.output / "neurons_dis_32x32_ds2_optical_flow.npz").touch()
        found = self.server._find_existing_flow_file(base, "dis", downsample_factor=2)
        self.assertEqual("neurons_dis_32x32_ds2_optical_flow.npz", os.path.basename(found))

    def test_cached_dis_clip_does_not_recompute_or_lose_frame_range(self):
        flow_file = self.output / "neurons_dis_32x32_ds2_f10-13_optical_flow.npz"
        flows = np.random.default_rng(0).normal(size=(3, 16, 16, 2)).astype(np.float32)
        np.savez(flow_file, flows=flows, original_shape=(20, 32, 32), resized_shape=(4, 32, 32),
                 is_avi=False, method="dis", downsample_factor=2, flow_to_input_scale=2.0)
        # A long video's flow (over FLOAT16_THRESHOLD_MB) and a computer with little
        # free RAM both load the file as float16; neither may force a recompute.
        plenty = lambda: 64_000  # noqa: E731 - MB free, whatever this machine has
        conditions = {"small flow, plenty of RAM": {"get_available_memory_mb": plenty},
                      "large flow": {"FLOAT16_THRESHOLD_MB": 0, "get_available_memory_mb": plenty},
                      "little free RAM": {"get_available_memory_mb": lambda: 1000}}
        for name, patches in conditions.items():
            with self.subTest(name), patch.multiple(backend, **patches), \
                    patch.object(self.server, "_open_dis_frames",
                                 side_effect=AssertionError("Unneeded recompute")):
                self.server.flow_cache.clear()
                result = self.server._compute_dis_flow(
                    self.request(output_path=str(self.output), downsample_factor=2))
                self.assertEqual("ok", result["status"])
                entry = self.server._get_cached_flow(self.video, self.request())
                self.assertEqual((10, 13), (entry["metadata"]["frame_start"], entry["metadata"]["frame_end"]))
                self.assertEqual(2.0, entry["metadata"]["flow_to_input_scale"])
                self.assertEqual((3, 16, 16, 2), entry["flows_np"].shape)
                np.testing.assert_allclose(np.asarray(entry["flows_np"]), flows, atol=1e-2)

    def test_same_filename_in_other_directory_clears_previous_video(self):
        self.cache_flow()
        self.server._current_video_path = self.video
        self.server._clear_flow_cache_for_new_video(str(self.output / "other" / "neurons.tif"))
        self.assertEqual({}, self.server.flow_cache)
        self.assertEqual({}, self.server.video_metadata)

    def test_batch_cli_transport_handles_unicode_and_explicit_temporary_output(self):
        self.cache_flow()
        bundle = self.output / "anchors α.json"
        bundle.write_text(json.dumps({"tracks": [{"track_id": "neuron α", "anchors": [
            {"frame": 10, "x": 8, "y": 8}, {"frame": 13, "x": 11, "y": 8}]}]}, ensure_ascii=False),
            encoding="utf-8")
        output = self.output / "temporary batch result.json"
        saved = self.output / "neurons_annotations.json"
        saved.write_text("saved annotations", encoding="utf-8")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(5)
            thread = threading.Thread(target=lambda: self.server._handle_client(listener.accept()[0]), daemon=True)
            thread.start()
            command = [sys.executable, str(Path(backend.__file__).with_name("send_command.py")),
                "optimize_tracks", "--tcp", "--tcp-host", "127.0.0.1", "--tcp-port", str(listener.getsockname()[1]),
                "--tiff", self.video, "--video-name", "neurons", "--anchors-bundle", str(bundle),
                "--output-dir", str(output), "--frame-start", "10", "--frame-end", "13",
                "--correction-method", "full_blend"]
            proc = subprocess.run(command, capture_output=True, text=True, timeout=10)
            thread.join(timeout=5)
        self.assertEqual(0, proc.returncode, proc.stderr + proc.stdout)
        self.assertEqual("ok", json.loads(proc.stdout)["status"])
        payload = json.loads(output.read_text())
        self.assertEqual("neuron α", payload["tracks"][0]["track_id"])
        self.assertEqual(10, payload["tracks"][0]["frames"][0]["frame"])
        self.assertEqual("saved annotations", saved.read_text())

    def test_blob_accessors_closed_on_failed_single_track_operations(self):
        self.cache_flow()
        for operation in ("propagate", "optimize"):
            with self.subTest(operation=operation):
                accessor = Mock(ndim=3)
                with patch.object(self.server, "_get_or_create_video_accessor", return_value=accessor) as factory:
                    if operation == "propagate":
                        with patch.object(self.server, "_propagate_with_flows_blob_memmap", side_effect=RuntimeError("failed")):
                            with self.assertRaisesRegex(RuntimeError, "failed"):
                                self.server._propagate_track(self.request(
                                    seed_x=8, seed_y=8, seed_frame=11, use_blob_detection=True,
                                    correction_method="blob_assisted"))
                    else:
                        with patch.object(backend.FlowBlendBlobTrackBuilder, "build_track", side_effect=RuntimeError("failed")):
                            with self.assertRaisesRegex(RuntimeError, "failed"):
                                self.server._optimize_track(self.request(correction_method="blob_assisted",
                                    anchors=[{"frame": 10, "x": 8, "y": 8}]))
                self.assertEqual(10, factory.call_args.kwargs["frame_start"])
                self.assertEqual(13, factory.call_args.kwargs["frame_end"])
                accessor.close.assert_called_once()

    def test_cache_mutations_cannot_run_during_tracking(self):
        entry = self.cache_flow()
        self.server._operation_lock.acquire()
        self.addCleanup(self.server._operation_lock.release)
        self.server._operation_in_progress.set()
        for command in ("clear_cache", "clear_memory", "load_flow", "compress_video"):
            with self.subTest(command=command):
                result = self.exchange({"command": command})
                self.assertTrue(result.get("busy"), result)
                self.assertIs(entry, self.server.flow_cache[self.video])

    def test_invalid_batch_returns_useful_error_and_releases_busy_flag(self):
        self.cache_flow()
        result = self.exchange(self.flow_only_request(command="optimize_tracks", tracks=[{
            "track_id": "neuron", "anchors": [{"frame": 50, "x": 8, "y": 8}],
        }]))
        self.assertEqual("error", result["status"])
        self.assertIn("neuron", result["message"])
        self.assertIn("[10, 13]", result["message"])
        self.assertFalse(self.server._operation_in_progress.is_set())
        self.assertFalse(self.server._operation_lock.locked())

    def test_cpu_split_video_flow_and_batch_tracking_over_socket(self):
        yy, xx = np.mgrid[:64, :64]
        volume = np.stack([255 * np.exp(-((xx - 20 - t) ** 2 + (yy - 30) ** 2) / 18)
                           for t in range(9)]).astype(np.uint8)
        tifffile.imwrite(self.video, volume, photometric="minisblack")
        # A saved user export must survive intermediate tracking operations.
        saved = self.output / "neurons_annotations.json"
        saved.write_text("saved user annotations", encoding="utf-8")
        for flow_method in ("compute_dis_flow", "compute_dis_fast_flow"):
            for start, end in ((0, 4), (4, 8)):
                with self.subTest(method=flow_method, start=start):
                    flow = self.exchange({"command": flow_method, "video_path": self.video,
                        "frame_start": start, "frame_end": end, "save_to_disk": False,
                        "downsample_factor": 1})
                    self.assertEqual("ok", flow["status"], flow)
                    self.assertEqual([4, 64, 64, 2], flow["shape"])
                    # None: no style named (RIPTIDE); corridor_dp: a removed style (runs as RIPTIDE).
                    for correction in ("riptide", "full_blend", "blob_assisted", None, "corridor_dp"):
                        request = {"command": "optimize_tracks", "video_path": self.video,
                            "frame_start": start, "frame_end": end,
                            # settings of a removed style that older clients still send
                            "object_radius": 3.0, "crop_detection": True,
                            "tracks": [{"track_id": "neuron α", "anchors": [
                                {"frame": start, "x": 20 + start, "y": 30},
                                {"frame": end, "x": 20 + end, "y": 30}]}]}
                        if correction is not None:
                            request["correction_method"] = correction
                        result = self.exchange(request)
                        self.assertEqual("ok", result["status"], result)
                        expected = correction if correction in ("full_blend", "blob_assisted") else "riptide"
                        self.assertEqual(expected, result["correction_method"])
                        frames = result["tracks"][0]["frames"]
                        self.assertEqual(list(range(start, end + 1)), [p["frame"] for p in frames])
                        self.assertEqual((20 + start, 30), (frames[0]["x"], frames[0]["y"]))
                        self.assertEqual((20 + end, 30), (frames[-1]["x"], frames[-1]["y"]))
        self.assertEqual("saved user annotations", saved.read_text(encoding="utf-8"))

    @staticmethod
    def moving_blob(frames=12, height=48, width=64):
        yy, xx = np.mgrid[:height, :width]
        return np.stack([255 * np.exp(-((xx - 20 - t) ** 2 + (yy - 24) ** 2) / 18)
                         for t in range(frames)]).astype(np.uint8)

    def test_dis_clip_of_large_imagej_stack_streams_frames_into_float16(self):
        import cv2

        volume = self.moving_blob()
        # ImageJ saves stacks over 4 GB with one IFD; truncate=True writes the same layout.
        tifffile.imwrite(self.video, volume, imagej=True, truncate=True)
        start, end = 3, 9
        cases = (("compute_dis_flow", "dis_ds2", cv2.DISOPTICAL_FLOW_PRESET_MEDIUM, 2),
                 ("compute_dis_fast_flow", "dis_fast", cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, 1))
        for command, extra, preset, ds in cases:
            with self.subTest(command=command), \
                    patch.object(backend, "FLOAT16_THRESHOLD_MB", 0), \
                    patch.object(backend.tifffile, "imread",
                                 side_effect=AssertionError("read the whole stack")):
                result = self.exchange({"command": command, "video_path": self.video,
                    "frame_start": start, "frame_end": end, "save_to_disk": False,
                    "downsample_factor": ds})
                self.assertEqual("ok", result["status"], result)
                key = self.server._flow_key(self.video, extra=extra, frame_start=start, frame_end=end)
                flows = self.server.flow_cache[key]["flows_np"]
                self.assertIsInstance(flows, backend.MemoryEfficientFlowArray)
                self.assertEqual(np.float16, flows.get_raw().dtype)

                dis = cv2.DISOpticalFlow_create(preset)
                gray = [cv2.normalize(f.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                        for f in volume[start:end + 1]]
                if ds > 1:
                    gray = [cv2.resize(g, (64 // ds, 48 // ds)) for g in gray]
                expected = np.stack([dis.calc(a, b, None) * ds for a, b in zip(gray, gray[1:])])
                np.testing.assert_array_equal(expected.astype(np.float16), flows.get_raw())

    def test_dis_reports_ram_shortage_instead_of_crashing(self):
        tifffile.imwrite(self.video, self.moving_blob())
        for command in ("compute_dis_flow", "compute_dis_fast_flow"):
            with self.subTest(command=command), \
                    patch.object(backend, "_free_memory_bytes", return_value=1024):
                result = self.exchange({"command": command, "video_path": self.video,
                    "frame_start": 2, "frame_end": 9, "save_to_disk": False,
                    "downsample_factor": 1})
                self.assertEqual("error", result["status"])
                self.assertIn("frames 3-10", result["message"])
                self.assertIn("Split video into clips", result["message"])
                self.assertFalse(self.server._operation_in_progress.is_set())

    def test_tracking_before_any_flow_computes_dis_without_saving_it(self):
        tifffile.imwrite(self.video, self.moving_blob())
        result = self.exchange({"command": "optimize_tracks", "video_path": self.video,
            "frame_start": 2, "frame_end": 9, "output_path": str(self.output),
            "tracks": [{"track_id": "blob", "anchors": [{"frame": 2, "x": 22, "y": 24}]}]})
        self.assertEqual("ok", result["status"], result)
        frames = result["tracks"][0]["frames"]
        self.assertEqual(list(range(2, 10)), [p["frame"] for p in frames])
        self.assertLessEqual(abs(frames[-1]["x"] - 29), 1)  # the blob moves 1 px per frame
        self.assertEqual([], list(self.output.glob("*optical_flow*")))

    def test_riptide_runs_when_no_style_or_a_removed_style_is_named(self):
        tifffile.imwrite(self.video, self.moving_blob())
        flow = self.exchange({"command": "compute_dis_flow", "video_path": self.video,
            "frame_start": 2, "frame_end": 9, "save_to_disk": False, "downsample_factor": 1})
        self.assertEqual("ok", flow["status"], flow)
        # Older clients also send object_radius and crop_detection (a removed style's settings).
        old_client = {"video_path": self.video, "frame_start": 2, "frame_end": 9,
                      "output_path": str(self.output / "track.json"),
                      "object_radius": 3.0, "crop_detection": True}
        for style in (None, "", " riptide ", "corridor_dp", "no_such_style"):
            with self.subTest(style=style):
                request = dict(old_client) if style is None else dict(old_client, correction_method=style)
                log = io.StringIO()
                with contextlib.redirect_stderr(log), contextlib.redirect_stdout(io.StringIO()):
                    single = self.server._optimize_track(dict(request, anchors=[
                        {"frame": 2, "x": 22, "y": 24}, {"frame": 9, "x": 29, "y": 24}]))
                    batch = self.server._optimize_tracks(dict(request, tracks=[
                        {"track_id": "blob", "anchors": [{"frame": 2, "x": 22, "y": 24}]}]))
                    seed = self.server._propagate_track(dict(request, seed_x=22, seed_y=24, seed_frame=2))
                self.assertEqual("riptide", single["correction_method"])
                self.assertEqual("riptide", batch["correction_method"])
                self.assertIn("suggested_frame", seed)  # only RIPTIDE suggests a frame after a first click
                notes = [line for line in log.getvalue().splitlines() if "no longer available" in line]
                if style in ("corridor_dp", "no_such_style"):
                    self.assertEqual(3, len(notes), log.getvalue())  # one line per request
                    self.assertIn(f"'{style}'", notes[0])
                else:
                    self.assertEqual([], notes)

    def test_removed_commands_fail_cleanly(self):
        for command in ("compute_flow", "compute_locotrack_flow", "compute_trackpy_flow",
                        "physics_optimize_global", "finetune_locotrack", "preview_dog_detection",
                        "get_gpu_info"):
            with self.subTest(command=command):
                result = self.exchange({"command": command, "video_path": self.video})
                self.assertEqual("error", result["status"])
                self.assertEqual(f"Unknown command: {command}", result["message"])
                self.assertFalse(self.server._operation_lock.locked())

    def test_status_reports_python_and_pid(self):
        result = self.exchange({"command": "status"})
        self.assertEqual("ok", result["status"])
        self.assertFalse(result["busy"])
        self.assertEqual(sys.executable, result["python"])
        self.assertEqual(os.getpid(), result["pid"])

    def test_loading_float16_flow_does_not_copy_it(self):
        flows = np.zeros((3, 8, 8, 2), dtype=np.float16)
        with patch.object(backend, "FLOAT16_THRESHOLD_MB", 0):
            loaded = backend.load_flows_memory_efficient(flows)
        self.assertIs(flows, loaded.get_raw())


@unittest.skipIf(sys.platform == "win32", "Unix-socket server lifecycle")
class ServerProcessTest(unittest.TestCase):
    """Run the real server as a process: start, refuse to share a socket, stop."""

    SERVER = Path(__file__).resolve().parents[2] / "main" / "python" / "tracking_server.py"

    def setUp(self):
        # Short directory name: Unix socket paths are limited to about 100 bytes.
        self.temp = tempfile.mkdtemp(prefix="rs")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.temp, ignore_errors=True))
        self.sock = os.path.join(self.temp, "s.sock")
        self.procs = []
        self.addCleanup(self.kill_all)

    def kill_all(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)

    def start_server(self, *extra_args):
        proc = subprocess.Popen(
            [sys.executable, str(self.SERVER), "--socket", self.sock, *extra_args],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        self.procs.append(proc)
        return proc

    def wait_until_listening(self, proc, timeout=90):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                self.fail("server exited during startup:\n" + proc.stdout.read())
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.connect(self.sock)
                    return
            except OSError:
                time.sleep(0.2)
        self.fail("server did not start listening")

    def send(self, request):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(30)
            client.connect(self.sock)
            client.sendall(json.dumps(request).encode("utf-8") + b"\n")
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                pass  # the engine already answered and closed; the reply is buffered
            with client.makefile("r", encoding="utf-8") as reply:
                return json.load(reply)

    def test_stop_ends_the_process_and_removes_the_socket(self):
        proc = self.start_server()
        self.wait_until_listening(proc)
        self.assertEqual("ok", self.send({"command": "stop"})["status"])
        self.assertEqual(0, proc.wait(timeout=10))
        self.assertFalse(os.path.exists(self.sock))

    def test_second_server_does_not_take_over_a_live_socket(self):
        first = self.start_server()
        self.wait_until_listening(first)
        second = self.start_server()
        output, _ = second.communicate(timeout=90)
        self.assertNotEqual(0, second.returncode)
        self.assertIn("already listening", output)
        self.assertEqual("pong", self.send({"command": "ping"})["message"])

    def test_options_of_the_removed_gpu_engine_are_ignored(self):
        # An older launcher still passes these; the engine must start anyway.
        proc = self.start_server("--mode", "gpu", "--device", "cuda", "--gpu", "0", "--model", "large")
        self.wait_until_listening(proc)
        self.assertEqual("pong", self.send({"command": "ping"})["message"])

    def test_socket_left_by_a_dead_server_is_replaced(self):
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(self.sock)
        stale.close()  # the file stays, nobody listens
        proc = self.start_server()
        self.wait_until_listening(proc)
        self.assertEqual("pong", self.send({"command": "ping"})["message"])


if __name__ == "__main__":
    unittest.main()
