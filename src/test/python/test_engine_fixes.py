"""Checks for defects found in the review of December 2026."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "main", "python"))

import tracking_server  # noqa: E402
import video_export  # noqa: E402


class DisFlowTest(unittest.TestCase):
    def test_short_wide_frames_are_padded_instead_of_crashing_opencv(self):
        import cv2

        rng = np.random.default_rng(0)
        for preset in (cv2.DISOPTICAL_FLOW_PRESET_MEDIUM, cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST):
            dis = cv2.DISOpticalFlow_create(preset)
            for height, width in ((10, 100), (20, 256), (100, 12)):
                prev = (rng.random((height, width)) * 255).astype(np.uint8)
                curr = np.roll(prev, 1, axis=1)
                flow = tracking_server._dis_flow(dis, prev, curr)
                self.assertEqual((height, width, 2), flow.shape)
                self.assertTrue(np.isfinite(flow).all())

    def test_frames_of_ordinary_size_are_not_changed(self):
        import cv2

        rng = np.random.default_rng(1)
        prev = (rng.random((64, 80)) * 255).astype(np.uint8)
        curr = np.roll(prev, 2, axis=1)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        np.testing.assert_array_equal(dis.calc(prev, curr, None), tracking_server._dis_flow(dis, prev, curr))


class ExportColourTest(unittest.TestCase):
    def test_a_red_track_is_drawn_red_on_the_rgb_frame(self):
        frame = np.zeros((40, 40, 3), np.uint8)
        out = video_export.draw_tracks_on_frame(
            frame, {"Track1": {0: (20, 20)}}, {"Track1": (255, 0, 0)}, 0, show_trails=False, point_size=4)
        red, green, blue = (int(v) for v in out[20, 20])
        self.assertGreater(red, 200)
        self.assertLess(blue, 50)
        self.assertLess(green, 50)


class ExportReadsFrameByFrameTest(unittest.TestCase):
    def test_a_tiff_is_opened_without_loading_it(self):
        import tifffile

        stack = (np.arange(7 * 20 * 30) % 4000).astype(np.uint16).reshape(7, 20, 30)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "v.tif")
            tifffile.imwrite(path, stack, imagej=True)
            frames, metadata = video_export.load_video_frames(path)
            try:
                self.assertNotIsInstance(frames, np.ndarray)
                self.assertEqual((7, 20, 30, 1), (metadata["total_frames"], metadata["height"],
                                                 metadata["width"], metadata["channels"]))
                np.testing.assert_array_equal(stack[5], np.asarray(frames[5]))
                with self.assertRaises(IndexError):
                    frames[7]
            finally:
                frames.close()

    def test_an_avi_is_read_in_order(self):
        import cv2

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "v.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (48, 32))
            if not writer.isOpened():
                self.skipTest("this OpenCV build cannot write MJPG AVI files")
            for value in (20, 120, 220):
                writer.write(np.full((32, 48, 3), value, np.uint8))
            writer.release()
            frames, metadata = video_export.load_video_frames(path)
            try:
                self.assertEqual(3, metadata["total_frames"])
                means = [float(np.asarray(frames[i]).mean()) for i in range(3)]
                self.assertLess(means[0], means[1])
                self.assertLess(means[1], means[2])
            finally:
                if hasattr(frames, "close"):
                    frames.close()


class CompressVideoTest(unittest.TestCase):
    def test_the_arguments_the_gui_sends_are_accepted(self):
        import tifffile

        server = tracking_server.TrackingServer.__new__(tracking_server.TrackingServer)
        server._check_cancelled = lambda *a, **k: None
        stack = (np.arange(6 * 40 * 60) % 255).astype(np.uint8).reshape(6, 40, 60)
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "in.tif")
            target = os.path.join(directory, "out.tif")
            tifffile.imwrite(source, stack, imagej=True)
            reply = server._compress_video({"input": source, "output": target, "width": 30, "height": 20})
            self.assertEqual("ok", reply["status"], reply)
            self.assertEqual(6, reply["num_frames"])
            self.assertEqual((6, 20, 30), tifffile.imread(target).shape)


class EngineOwnerTest(unittest.TestCase):
    def test_the_account_is_asked_from_the_system_not_read_from_the_environment(self):
        # A process started by another account's program can inherit that account's
        # USERNAME; the engine must still say whose it is.
        names = ("USERNAME", "LOGNAME", "USER", "LNAME")
        before = {n: os.environ.get(n) for n in names}
        try:
            for n in names:
                os.environ.pop(n, None)
            real = tracking_server._current_user()
            for n in names:
                os.environ[n] = "someone-else"
            self.assertEqual(real, tracking_server._current_user())
            self.assertNotEqual("someone-else", real)
            self.assertTrue(real)
        finally:
            for n, value in before.items():
                if value is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = value


if __name__ == "__main__":
    unittest.main()
