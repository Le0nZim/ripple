import contextlib
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "main", "python"))
sys.path.insert(0, ROOT)

import video_batch


class VideoBatchHelpersTest(unittest.TestCase):
    def test_resolve_and_key(self):
        self.assertEqual(video_batch.resolve_frame_range({}), (None, None))
        self.assertEqual(video_batch.resolve_frame_range({"frame_start": 10, "frame_end": 20}), (10, 20))
        self.assertEqual(
            video_batch.flow_cache_key("/tmp/v.tif", 10, 20, "dis_ds2"),
            "/tmp/v.tif_dis_ds2#f10-20",
        )

    def test_filename_range_filter(self):
        self.assertTrue(video_batch.filename_matches_range("vid_dis_512x384_f0-839_optical_flow.npz", 0, 839))
        self.assertFalse(video_batch.filename_matches_range("vid_dis_512x384_optical_flow.npz", 0, 839))
        self.assertTrue(video_batch.filename_matches_range("vid_dis_512x384_optical_flow.npz", None, None))
        self.assertFalse(video_batch.filename_matches_range("vid_dis_512x384_f0-839_optical_flow.npz", None, None))

    def test_slice_and_remap(self):
        import numpy as np
        flows = np.arange(20).reshape(10, 1, 1, 2).astype(np.float32)
        sliced = video_batch.slice_flow_to_range(flows, 2, 5)
        self.assertEqual(sliced.shape[0], 3)
        self.assertEqual(video_batch.to_local_frame(12, 10), 2)
        self.assertEqual(video_batch.to_global_frame(2, 10), 12)
        track = {"frames": [{"frame": 0, "x": 1, "y": 2}]}
        video_batch.shift_track_frames(track, 10)
        self.assertEqual(track["frames"][0]["frame"], 10)

    def test_large_imagej_stack_reads_only_requested_frames(self):
        import tempfile
        from unittest.mock import patch

        import numpy as np
        import tifffile

        rng = np.random.default_rng(1)
        stack = rng.integers(0, 65535, (30, 7, 11), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stack_IJ.tif")
            # One IFD for all frames, as ImageJ writes stacks over 4 GB; big-endian like ImageJ.
            tifffile.imwrite(path, stack, imagej=True, truncate=True, byteorder=">")
            with patch.object(tifffile, "imread", side_effect=AssertionError("read the whole stack")):
                with video_batch.TiffFrameReader(path) as reader:
                    self.assertEqual("contiguous", reader.mode)
                    self.assertEqual((30, 7, 11), (reader.num_frames, reader.height, reader.width))
                    np.testing.assert_array_equal(stack[17], reader.read(17))
                    self.assertTrue(reader.read(17).dtype.isnative)
                vol, full_t, full_h, full_w = video_batch.load_tiff_range(path, 20, 24)
            self.assertEqual((30, 7, 11), (full_t, full_h, full_w))
            np.testing.assert_array_equal(stack[20:25].astype(np.float32), vol)

    def test_compressed_stack_reads_pages_from_one_open_file(self):
        import tempfile

        import numpy as np
        import tifffile

        stack = np.arange(5 * 6 * 9, dtype=np.uint8).reshape(5, 6, 9)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "zlib.tif")
            tifffile.imwrite(path, stack, compression="zlib", photometric="minisblack")
            with video_batch.TiffFrameReader(path) as reader:
                self.assertEqual("pages", reader.mode)
                np.testing.assert_array_equal(stack[1:4], reader.read_range(1, 3))

    def test_lzw_stack_is_read_without_the_imagecodecs_package(self):
        import tempfile

        import cv2
        import numpy as np

        stack = (np.arange(4 * 12 * 16) % 251).astype(np.uint8).reshape(4, 12, 16)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lzw.tif")
            self.assertTrue(cv2.imwritemulti(path, list(stack)))  # OpenCV writes LZW
            with video_batch.TiffFrameReader(path) as reader:
                self.assertEqual((4, 12, 16), (reader.num_frames, reader.height, reader.width))
                np.testing.assert_array_equal(stack[2], reader.read(2))
                np.testing.assert_array_equal(stack[1:3], reader.read_range(1, 2))
                np.testing.assert_array_equal(stack[3, 2:5, 4:9], reader.read_window(3, 2, 5, 4, 9))
            np.testing.assert_array_equal(stack, video_batch.read_tiff_stack(path))

    def test_hyperstack_has_one_frame_per_plane_and_the_image_size_of_a_plane(self):
        import tempfile

        import numpy as np
        import tifffile

        stack = np.arange(6 * 2 * 10 * 14, dtype=np.uint8).reshape(6, 2, 10, 14)  # time, channel, y, x
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "hyper.tif")
            tifffile.imwrite(path, stack, imagej=True, metadata={"axes": "TCYX"})
            with video_batch.TiffFrameReader(path) as reader:
                self.assertEqual((12, 10, 14), (reader.num_frames, reader.height, reader.width))
                np.testing.assert_array_equal(stack[2, 1], reader.read(5))

    def test_read_window_reads_part_of_a_frame(self):
        import tempfile
        from unittest.mock import patch

        import numpy as np
        import tifffile

        rng = np.random.default_rng(2)
        gray = rng.integers(0, 65535, (6, 20, 31), dtype=np.uint16)
        colour = rng.integers(0, 255, (4, 12, 15, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            big_endian = os.path.join(directory, "stack_IJ.tif")
            tifffile.imwrite(big_endian, gray, imagej=True, byteorder=">")
            rgb = os.path.join(directory, "rgb.tif")
            tifffile.imwrite(rgb, colour, photometric="rgb")
            packed = os.path.join(directory, "zlib.tif")
            tifffile.imwrite(packed, gray, compression="zlib", photometric="minisblack")

            for mapped in (True, False):       # memory map, then plain seek/read where mapping fails
                with contextlib.ExitStack() as stack:
                    if not mapped:
                        stack.enter_context(patch.object(np, "memmap", side_effect=OSError("no mmap here")))
                    reader = stack.enter_context(video_batch.TiffFrameReader(big_endian))
                    self.assertEqual("contiguous", reader.mode)
                    window = reader.read_window(4, 3, 9, 10, 17)
                    np.testing.assert_array_equal(gray[4, 3:9, 10:17], window)
                    self.assertTrue(window.dtype.isnative)
                    # a rectangle past the edge is cut to the frame
                    np.testing.assert_array_equal(gray[0, 15:20, 25:31], reader.read_window(0, 15, 40, 25, 99))
                    self.assertEqual((0, 0), reader.read_window(0, 5, 5, 3, 3).shape)
                    with self.assertRaises(IndexError):
                        reader.read_window(6, 0, 2, 0, 2)
            with video_batch.TiffFrameReader(rgb) as reader:
                np.testing.assert_array_equal(colour[2, 1:5, 4:9], reader.read_window(2, 1, 5, 4, 9))
            with video_batch.TiffFrameReader(packed) as reader:
                self.assertEqual("pages", reader.mode)
                np.testing.assert_array_equal(gray[5, 2:6, 7:12], reader.read_window(5, 2, 6, 7, 12))

    def test_avi_reads_with_opencv_when_there_is_no_ffmpeg(self):
        """The installers ship no ffmpeg program: read_avi must fall back to OpenCV."""
        import shutil
        import tempfile
        from unittest import mock

        import cv2
        import numpy as np

        frames = [np.full((24, 32, 3), 40 * i, dtype=np.uint8) for i in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "clip.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
            self.assertTrue(writer.isOpened())
            for frame in frames:
                writer.write(frame)
            writer.release()
            real_which = shutil.which
            with mock.patch("shutil.which", lambda name, *a, **k: None if name == "ffmpeg" else real_which(name, *a, **k)):
                video = video_batch.read_avi(path)
        self.assertEqual((5, 24, 32, 3), video.shape)
        self.assertEqual(np.uint8, video.dtype)
        self.assertLess(abs(float(video[4].mean()) - 160), 8, "frames come back in order, as RGB")


if __name__ == "__main__":
    unittest.main()
