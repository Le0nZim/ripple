"""A drive that fails while RIPPLE reads a video or stores optical flow.

An external or network drive that disconnects, or a failing disk, makes reads and
writes fail with "[Errno 5] Input/output error". A user saw a clip switch fail with
only that message, after which every save next to the video failed the same way.
"""

import contextlib
import errno
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "main" / "python"))
import tracking_server as backend  # noqa: E402
import video_batch  # noqa: E402


def drive_error(path=None):
    return OSError(errno.EIO, os.strerror(errno.EIO), path) if path else OSError(errno.EIO, os.strerror(errno.EIO))


class FailingFile:
    """A file whose reads fail with an input/output error while ``failures[0]`` > 0."""

    def __init__(self, real, failures):
        self.real = real
        self.failures = failures

    def readinto(self, buffer):
        if self.failures[0] > 0:
            self.failures[0] -= 1
            raise drive_error()
        return self.real.readinto(buffer)

    def __getattr__(self, name):
        return getattr(self.real, name)


@contextlib.contextmanager
def failing_reads(failures):
    """Video files opened by video_batch fail ``failures`` reads in all; counts the opens."""
    opened = []
    left = [failures]

    def fake_open(path, mode="r", *args, **kwargs):
        real = open(path, mode, *args, **kwargs)
        opened.append(path)
        return FailingFile(real, left) if "b" in mode else real

    with patch.object(video_batch, "open", fake_open, create=True), \
            patch.object(video_batch, "READ_RETRY_DELAY", 0):
        yield opened


def moving_blob(frames=12, height=48, width=64):
    yy, xx = np.mgrid[:height, :width]
    return np.stack([255 * np.exp(-((xx - 20 - t) ** 2 + (yy - 24) ** 2) / 18)
                     for t in range(frames)]).astype(np.uint8)


class ReadRetryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = os.path.join(self.temp.name, "neurons.tif")
        self.stack = moving_blob()
        tifffile.imwrite(self.path, self.stack, imagej=True)

    def test_a_read_the_drive_fails_once_is_read_again_from_a_reopened_file(self):
        with failing_reads(1) as opened, contextlib.redirect_stderr(io.StringIO()) as log:
            with video_batch.TiffFrameReader(self.path) as reader:
                self.assertEqual("contiguous", reader.mode)
                np.testing.assert_array_equal(self.stack[5], reader.read(5))
                reader._map_state = False  # windows read with seek/read, as on network drives
                np.testing.assert_array_equal(self.stack[6, 3:9, 2:7], reader.read_window(6, 3, 9, 2, 7))
        self.assertEqual(2, len(opened))  # opened, then opened again after the failure
        self.assertIn("frame 6", log.getvalue())
        self.assertIn("trying again", log.getvalue())

    def test_a_drive_that_stays_unreadable_names_the_file(self):
        with failing_reads(100), contextlib.redirect_stderr(io.StringIO()):
            with video_batch.TiffFrameReader(self.path) as reader:
                with self.assertRaises(OSError) as caught:
                    reader.read(5)
        self.assertEqual(errno.EIO, caught.exception.errno)
        self.assertEqual(self.path, caught.exception.filename)
        message = video_batch.explain_os_error(caught.exception)
        self.assertIn("neurons.tif", message)
        self.assertIn("disconnected", message)
        self.assertIn("Input/output error", message)

    def test_errors_that_are_not_the_drives_are_not_tried_again(self):
        class EndsEarly:
            calls = 0

            def seek(self, offset):
                pass

            def readinto(self, buffer):
                self.calls += 1
                return 0

            def close(self):
                pass

        with video_batch.TiffFrameReader(self.path) as reader:
            reader._fh.close()
            reader._fh = ends = EndsEarly()
            with self.assertRaises(OSError) as caught:
                reader.read(5)
        self.assertIn("file ends", str(caught.exception))
        self.assertEqual(1, ends.calls)

    def test_page_by_page_stacks_reopen_the_file_too(self):
        path = os.path.join(self.temp.name, "pages.tif")
        with tifffile.TiffWriter(path) as writer:
            for frame in self.stack:
                writer.write(frame, compression="zlib")
        real = tifffile.TiffPage.asarray
        failures = [1]

        def flaky(page, *args, **kwargs):
            if failures[0]:
                failures[0] -= 1
                raise drive_error()
            return real(page, *args, **kwargs)

        with patch.object(tifffile.TiffPage, "asarray", flaky), \
                patch.object(video_batch, "READ_RETRY_DELAY", 0), \
                contextlib.redirect_stderr(io.StringIO()):
            with video_batch.TiffFrameReader(path) as reader:
                self.assertEqual("pages", reader.mode)
                np.testing.assert_array_equal(self.stack[4], reader.read(4))
        self.assertEqual(0, failures[0])


class ExplainTest(unittest.TestCase):
    def test_messages_say_what_happened_and_what_to_do(self):
        path = os.path.join("/media/lab/drive", "cells.tif")
        full = video_batch.explain_os_error(OSError(errno.ENOSPC, "No space left on device", path))
        self.assertIn("full", full)
        self.assertIn("_optical_flow.npz", full)
        read_only = video_batch.explain_os_error(OSError(errno.EROFS, "Read-only file system", path))
        self.assertIn("can only be read", read_only)
        denied = video_batch.explain_os_error(PermissionError(errno.EACCES, "Permission denied", path))
        self.assertIn("not allowed", denied)
        # The path can come separately, for a read of a file that is open already.
        self.assertIn("cells.tif", video_batch.explain_os_error(drive_error(), path))

    def test_errors_without_a_file_or_of_other_kinds_are_left_alone(self):
        self.assertIsNone(video_batch.explain_os_error(drive_error()))
        self.assertIsNone(video_batch.explain_os_error(ConnectionResetError(errno.ECONNRESET, "reset")))
        self.assertIsNone(video_batch.explain_os_error(ValueError("not an OSError"), "/x.tif"))
        self.assertIsNone(video_batch.explain_os_error(FileNotFoundError(errno.ENOENT, "No such file", "/x.tif")))


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.video = str(self.output / "neurons.tif")
        tifffile.imwrite(self.video, moving_blob(), imagej=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.server = backend.TrackingServer(None)
        self.addCleanup(self.server._clear_video_accessor_cache)

    def exchange(self, request):
        client, server = socket.socketpair()
        handler = threading.Thread(target=self.server._handle_client, args=(server,), daemon=True)
        with client, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as log:
            handler.start()
            client.settimeout(120)
            client.sendall(json.dumps(request).encode("utf-8") + b"\n")
            try:
                client.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            with client.makefile("r", encoding="utf-8") as response:
                reply = json.load(response)
            handler.join(timeout=60)
        self.log = log.getvalue()
        return reply

    def flow_request(self, command):
        return {"command": command, "video_path": self.video, "frame_start": 2, "frame_end": 9,
                "output_path": str(self.output), "save_to_disk": True, "downsample_factor": 2}

    def stored(self):
        return sorted(p.name for p in self.output.glob("*.npz"))

    def test_a_flow_that_cannot_be_stored_is_still_used(self):
        real_savez = np.savez

        def savez_fails_midway(path, **arrays):
            real_savez(path, **arrays)  # a partial file is on the drive when the drive fails
            raise drive_error()

        for command in ("compute_dis_flow", "compute_dis_fast_flow"):
            with self.subTest(command=command), patch.object(backend.np, "savez", savez_fails_midway):
                self.server.flow_cache.clear()
                result = self.exchange(self.flow_request(command))
                self.assertEqual("ok", result["status"], result)
                self.assertIn("not stored", result["warning"])
                self.assertIn("disconnected", result["warning"])
                self.assertEqual([], self.stored())  # neither the flow nor its partial file
                self.assertTrue(self.server.flow_cache)
                self.assertFalse(self.server._operation_in_progress.is_set())

    def test_a_flow_that_would_fill_the_drive_is_not_stored(self):
        usage = type("Usage", (), {"total": 10 << 30, "used": 10 << 30, "free": 512 << 20})()
        with patch.object(backend.shutil, "disk_usage", return_value=usage):
            result = self.exchange(self.flow_request("compute_dis_flow"))
        self.assertEqual("ok", result["status"], result)
        self.assertIn("0.5 GB free", result["warning"])
        self.assertEqual([], self.stored())

    def test_a_flow_is_stored_when_the_drive_works(self):
        result = self.exchange(self.flow_request("compute_dis_flow"))
        self.assertEqual("ok", result["status"], result)
        self.assertNotIn("warning", result)
        self.assertEqual(["neurons_dis_64x48_ds2_f2-9_optical_flow.npz"], self.stored())

    def test_a_video_the_drive_cannot_read_fails_with_an_explanation(self):
        with failing_reads(1000):
            result = self.exchange(self.flow_request("compute_dis_flow"))
        self.assertEqual("error", result["status"])
        self.assertIn("neurons.tif", result["message"])
        self.assertIn("disconnected", result["message"])
        self.assertNotIn("[Errno", result["message"])
        # The log says where it failed; RIPPLE prints the traceback it gets.
        self.assertIn("Traceback", self.log)
        self.assertIn("Traceback", result["traceback"])
        self.assertFalse(self.server._operation_in_progress.is_set())


if __name__ == "__main__":
    unittest.main()
