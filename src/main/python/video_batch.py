"""Frame-range helpers for clip-batched optical flow.

Frame indices are 0-based and inclusive. A clip [start, end] has
(end - start + 1) frames and (end - start) flow pairs.
"""

from __future__ import annotations

import errno
import os
import math
import sys
import time


# A drive that stops answering (a USB drive that disconnects or resets, a network
# share that drops, a failing disk) fails reads and writes with one of these.
_DRIVE_ERRNOS = frozenset(
    code for code in (getattr(errno, name, None) for name in (
        "EIO", "ETIMEDOUT", "ESTALE", "ENOTCONN", "EHOSTDOWN", "ENXIO", "ENODEV"))
    if code is not None)
# Windows names the same failures with its own codes: the device is not ready, a
# data error (CRC), the network device or name is gone, an unexpected network
# error, a semaphore timeout, a device hardware error, an I/O device error and a
# device that is not connected.
_DRIVE_WINERRORS = frozenset({21, 23, 55, 59, 64, 121, 483, 1117, 1167})
_FULL_ERRNOS = frozenset(
    code for code in (getattr(errno, name, None) for name in ("ENOSPC", "EDQUOT"))
    if code is not None)
_FULL_WINERRORS = frozenset({39, 112})  # the disk is full

# A read that the drive fails is tried this many times in all, the file opened
# again before each new try, waiting READ_RETRY_DELAY seconds and then twice as
# long each time: a drive that resets or a share that reconnects is back by then.
READ_ATTEMPTS = 4
READ_RETRY_DELAY = 1.0


def is_drive_error(exc):
    """True when ``exc`` says that the drive itself failed, not the file or the program."""
    if not isinstance(exc, OSError):
        return False
    return exc.errno in _DRIVE_ERRNOS or getattr(exc, "winerror", None) in _DRIVE_WINERRORS


def is_full_error(exc):
    """True when ``exc`` says that the drive (or the user's quota on it) is full."""
    if not isinstance(exc, OSError):
        return False
    return exc.errno in _FULL_ERRNOS or getattr(exc, "winerror", None) in _FULL_WINERRORS


def explain_os_error(exc, path=None):
    """What to tell the person using RIPPLE when a file cannot be read or written, or None.

    ``path`` names the file when the error does not, as for a failed read of a
    file that is already open. Errors without a file (a closed socket) get None.
    """
    if not isinstance(exc, OSError):
        return None
    path = path or exc.filename
    if not path:
        return None
    path = os.fsdecode(path)
    name = os.path.basename(path) or path
    folder = os.path.dirname(os.path.abspath(path))
    reason = exc.strerror or str(exc)
    if is_drive_error(exc):
        return (f"The computer could not read or write {name} in {folder}: the drive reported "
                f"\"{reason}\". An external or network drive may have disconnected, or the disk "
                "may be failing. RIPPLE cannot repair the drive. Check that it is connected "
                "(unplug it and plug it in again, or restart the computer), then open the video "
                "again. If this happens again, copy the video to the computer's own disk and open "
                "that copy. Annotations that RIPPLE saved before the error are kept.")
    if is_full_error(exc):
        return (f"The drive that holds {folder} is full (\"{reason}\"). Free some space on it, for "
                "example by deleting the *_optical_flow.npz files that RIPPLE stores next to the "
                "video (it computes them again when they are needed), then try again.")
    if exc.errno == errno.EROFS:
        return (f"{folder} is on a drive that can only be read (\"{reason}\"). Copy the video to "
                "a drive you can write to and open that copy.")
    if exc.errno in (errno.EACCES, errno.EPERM):
        return f"RIPPLE is not allowed to use {path} (\"{reason}\"). Check the permissions of {folder}."
    return None


def _with_path(exc, path):
    """``exc`` as an OSError that names ``path``, so that the message says which file failed."""
    if getattr(exc, "filename", None):
        return exc
    winerror = getattr(exc, "winerror", None)
    return OSError(exc.errno, exc.strerror or str(exc), path, winerror)


def retry_drive_errors(what, path, action, reopen=None):
    """Run ``action()``; when the drive fails it, call ``reopen()`` and run it again.

    Errors that do not come from the drive are raised at once. When every try
    fails, the first drive error is raised, naming ``path``.
    """
    first = None
    delay = READ_RETRY_DELAY
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            if first is not None and reopen is not None:
                reopen()
            return action()
        except OSError as exc:
            if first is None:
                if not is_drive_error(exc):
                    raise
                first = exc
            # After the first failure the file may be gone for a moment (a drive
            # being mounted again), so any error of a later try is tried again too.
            if attempt == READ_ATTEMPTS:
                break
            print(f"  Reading {what} of {path} failed ({exc}); trying again in {delay:g} s",
                  file=sys.stderr, flush=True)
            time.sleep(delay)
            delay *= 2
    print(f"  Reading {what} of {path} failed {READ_ATTEMPTS} times: {first}", file=sys.stderr, flush=True)
    named = _with_path(first, path)
    if named is first:
        raise first
    raise named from first


def resolve_frame_range(request, total_frames=None):
    """Return (start, end) inclusive, or (None, None) for the full video."""
    if not request:
        return None, None
    start = request.get("frame_start", request.get("start_frame"))
    end = request.get("frame_end", request.get("end_frame"))
    if start is None and end is None:
        return None, None
    try:
        start = 0 if start is None else int(start)
        end = None if end is None else int(end)
    except (TypeError, ValueError):
        return None, None
    start = max(0, start)
    if total_frames is not None:
        last = max(0, int(total_frames) - 1)
        if end is None:
            end = last
        end = min(end, last)
        start = min(start, last)
    if end is not None and end < start:
        end = start
    return start, end


def has_frame_range(frame_start, frame_end):
    return frame_start is not None and frame_end is not None


def clip_frame_count(frame_start, frame_end, fallback=None):
    if has_frame_range(frame_start, frame_end):
        return int(frame_end) - int(frame_start) + 1
    return fallback


def flow_cache_key(video_path, frame_start=None, frame_end=None, extra=""):
    key = str(video_path)
    if extra:
        key = f"{key}_{extra}"
    if has_frame_range(frame_start, frame_end):
        key = f"{key}#f{int(frame_start)}-{int(frame_end)}"
    return key


def flow_range_token(frame_start, frame_end):
    if not has_frame_range(frame_start, frame_end):
        return ""
    return f"f{int(frame_start)}-{int(frame_end)}"


def filename_matches_range(filename, frame_start, frame_end):
    """Clip NPZs must include _f{start}-{end}_; full-video files must not."""
    if filename is None:
        return False
    token = flow_range_token(frame_start, frame_end)
    if token:
        return f"_{token}_" in filename or filename.endswith(f"_{token}_optical_flow.npz")
    import re
    return re.search(r"_f\d+-\d+_", os.path.basename(filename)) is None


def slice_flow_to_range(flows, frame_start, frame_end):
    """Slice a full-video flow array down to a clip, or return clip-sized data as-is."""
    if flows is None or not has_frame_range(frame_start, frame_end):
        return flows
    expected_pairs = int(frame_end) - int(frame_start)
    n_pairs = int(flows.shape[0])
    if n_pairs == expected_pairs:
        return flows
    start = int(frame_start)
    end = int(frame_end)
    if start >= 0 and end <= n_pairs and end > start:
        return flows[start:end]
    raise ValueError(
        f"Flow has {n_pairs} pairs but clip [{start}, {end}] needs {expected_pairs}"
    )


def to_local_frame(global_frame, frame_start):
    if frame_start is None:
        return int(global_frame)
    return int(global_frame) - int(frame_start)


def to_global_frame(local_frame, frame_start):
    if frame_start is None:
        return int(local_frame)
    return int(local_frame) + int(frame_start)


def validated_local_frame(frame, frame_start, frame_count, label="Track"):
    """Validate a global frame before indexing a clip-sized array."""
    start = 0 if frame_start is None else int(frame_start)
    end = start + frame_count - 1
    try:
        value = int(frame)
        if isinstance(frame, bool) or float(frame) != value:
            raise ValueError()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}: invalid frame {frame!r}") from exc
    if not start <= value <= end:
        raise ValueError(f"{label}: frame {value} is outside the loaded frames [{start}, {end}]")
    return value - start


def validated_local_anchors(anchors, frame_start, frame_count, label="Track"):
    if not isinstance(anchors, list) or not anchors:
        raise ValueError(f"{label}: provide at least one anchor")
    result = {}
    for anchor in anchors:
        if not isinstance(anchor, dict) or not all(k in anchor for k in ("frame", "x", "y")):
            raise ValueError(f"{label}: each anchor needs frame, x and y")
        local = validated_local_frame(anchor["frame"], frame_start, frame_count, label)
        try:
            x, y = float(anchor["x"]), float(anchor["y"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label}: anchor coordinates must be finite numbers") from exc
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"{label}: anchor coordinates must be finite numbers")
        if local in result and result[local] != (local, x, y):
            raise ValueError(f"{label}: conflicting anchors at frame {anchor['frame']}")
        result[local] = (local, x, y)
    return sorted(result.values())


def remap_anchors(anchors, frame_start):
    """Convert global (frame, x, y) anchors to local frames for a clip-sized flow."""
    if not anchors or frame_start is None:
        return anchors
    remapped = []
    for item in anchors:
        if isinstance(item, dict):
            frame = to_local_frame(item["frame"], frame_start)
            remapped.append({**item, "frame": frame})
        else:
            frame, x, y = item[0], item[1], item[2]
            remapped.append((to_local_frame(frame, frame_start), x, y))
    return remapped


def shift_track_frames(track_obj, frame_start):
    """Rewrite exported track JSON frames from local to global indices."""
    if not track_obj or frame_start is None:
        return track_obj
    frames = track_obj.get("frames") or track_obj.get("annotations")
    if not frames:
        return track_obj
    for item in frames:
        item["frame"] = to_global_frame(item.get("frame", 0), frame_start)
    return track_obj


def memory_status_payload():
    available_bytes = None
    total_bytes = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        available_bytes = int(vm.available)
        total_bytes = int(vm.total)
    except Exception:
        try:
            with open("/proc/meminfo", "r") as handle:
                info = {}
                for line in handle:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
                available_bytes = info.get("MemAvailable")
                total_bytes = info.get("MemTotal")
        except Exception:
            pass
    return {
        "status": "ok",
        "available_bytes": available_bytes,
        "total_bytes": total_bytes,
        "available_mb": None if available_bytes is None else available_bytes / (1024 * 1024),
        "available_gb": None if available_bytes is None else available_bytes / (1024 ** 3),
        "total_gb": None if total_bytes is None else total_bytes / (1024 ** 3),
    }


def read_avi(video_path):
    """The whole AVI as (T, H, W, 3) uint8 RGB.

    Uses mediapy when an ffmpeg program is installed (conda installs include one);
    otherwise OpenCV, whose wheels carry their own FFmpeg. The RIPPLE installers
    ship no separate ffmpeg, so they read AVI files with OpenCV.
    """
    import shutil

    if shutil.which("ffmpeg"):
        try:
            import mediapy as media
        except ImportError:
            media = None  # the installers leave mediapy out; OpenCV reads the file
        if media is not None:
            return media.read_video(str(video_path))
    return load_avi_range(video_path)[0]


class _Frames:
    """An array of frames with a close() that does nothing (the array is all there is)."""

    def __init__(self, array):
        self.array = array

    def close(self):
        self.array = None


def load_avi_compact(video_path, frame_start=None, frame_end=None):
    """An AVI slice as uint8: (T,H,W) when every frame is grey (R = G = B), else (T,H,W,3) RGB.

    Microscopy AVIs are usually grey, so this takes a quarter of the memory of
    the same frames as float32, and nothing is rounded.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open AVI: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    start = 0 if frame_start is None else max(0, int(frame_start))
    end = (total - 1 if total > 0 else 0) if frame_end is None else int(frame_end)
    if total > 0:
        end = min(end, total - 1)
        start = min(start, end)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    grey = True
    for _ in range(end - start + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 2:
            frame = frame if grey else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            if grey and np.array_equal(frame[..., 0], frame[..., 1]) and np.array_equal(frame[..., 1], frame[..., 2]):
                frame = np.ascontiguousarray(frame[..., 0])
            else:
                if grey:
                    # The first frame in colour: the frames so far become RGB too.
                    frames = [cv2.cvtColor(f, cv2.COLOR_GRAY2RGB) for f in frames]
                    grey = False
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No AVI frames read from {video_path} [{start}, {end}]")
    return np.stack(frames, axis=0)


def load_avi_range(video_path, frame_start=None, frame_end=None):
    """Read an AVI slice with OpenCV. Returns (T,H,W,3) uint8 RGB and full T."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open AVI: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    start = 0 if frame_start is None else max(0, int(frame_start))
    end = (total - 1 if total > 0 else 0) if frame_end is None else int(frame_end)
    if total > 0:
        end = min(end, total - 1)
        start = min(start, end)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(end - start + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No AVI frames read from {video_path} [{start}, {end}]")
    return np.stack(frames, axis=0), total if total > 0 else len(frames)


def needs_missing_codec(exc):
    """True for tifffile's error on a compression it only reads with the imagecodecs package."""
    return "imagecodecs" in str(exc)


def read_tiff_with_opencv(path, start=0, count=None):
    """Frames of a TIFF whose compression tifffile cannot decode here (LZW, JPEG).

    Returns (N,H,W) or (N,H,W,3) with RGB order, like tifffile.
    """
    import cv2
    import numpy as np

    if count is None:
        ok, mats = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    else:
        ok, mats = cv2.imreadmulti(str(path), int(start), int(count), flags=cv2.IMREAD_UNCHANGED)
    if not ok or len(mats) == 0:
        raise ValueError(
            f"{os.path.basename(str(path))} uses a TIFF compression RIPPLE cannot read. "
            "Save it without compression (in Fiji: File > Save As > Tiff) and open that file.")
    frames = []
    for mat in mats:
        if mat.ndim == 3 and mat.shape[2] == 3:
            mat = cv2.cvtColor(mat, cv2.COLOR_BGR2RGB)
        elif mat.ndim == 3 and mat.shape[2] == 4:
            mat = cv2.cvtColor(mat, cv2.COLOR_BGRA2RGBA)
        frames.append(mat)
    return np.stack(frames, axis=0)


def read_tiff_stack(path):
    """The whole TIFF as an array, also for LZW- and JPEG-compressed files."""
    import tifffile

    try:
        return tifffile.imread(str(path))
    except ValueError as exc:
        if not needs_missing_codec(exc):
            raise
        return read_tiff_with_opencv(path)


def tiff_stack_geometry(tif):
    """Return (frames, height, width, imagej_stack) for an open TiffFile.

    ImageJ writes stacks over 4 GB with a single IFD, so the series can hold
    more frames than the file has pages.
    """
    num_pages = len(tif.pages)
    series_frames = num_pages
    height = width = None
    if tif.series:
        shape = tuple(int(n) for n in tif.series[0].shape)
        axes = getattr(tif.series[0], "axes", "") or ""
        if len(axes) == len(shape) and "Y" in axes and "X" in axes:
            # A hyperstack (time x channels, or time x slices) has one frame per
            # plane, as ImageJ shows it; samples (RGB) stay inside the frame.
            height, width = shape[axes.index("Y")], shape[axes.index("X")]
            series_frames = 1
            for axis, n in zip(axes, shape):
                if axis not in "YXS":
                    series_frames *= n
        elif len(shape) >= 3:
            series_frames = int(shape[0])
            height, width = int(shape[1]), int(shape[2])
        elif len(shape) >= 2:
            height, width = int(shape[0]), int(shape[1])
    if height is None:
        first = tif.pages[0].shape
        height, width = int(first[0]), int(first[1])
    imagej_stack = series_frames > num_pages
    frames = series_frames if imagej_stack else num_pages
    return int(frames), height, width, imagej_stack


def contiguous_tiff_layout(tif, frames, height, width):
    """Locate uncompressed, contiguous stack data in an open TiffFile.

    Returns (data_offset, file_dtype, frame_shape) when series 0 is stored as
    one contiguous block of (T,H,W) or (T,H,W,C) frames, else None. ImageJ
    writes stacks this way, including stacks over 4 GB that have one IFD.
    """
    import numpy as np

    try:
        series = tif.series[0]
        offset = series.dataoffset
        shape = tuple(int(n) for n in series.shape)
        dtype = np.dtype(series.dtype).newbyteorder(tif.byteorder)
    except Exception:
        return None
    if offset is None:
        return None
    if len(shape) == 2:
        shape = (1,) + shape
    if len(shape) == 4 and shape[-1] not in (3, 4):
        return None
    if len(shape) not in (3, 4) or shape[0] != frames or shape[1:3] != (height, width):
        return None
    return int(offset), dtype, shape[1:]


class TiffFrameReader:
    """Read one TIFF frame at a time without loading the whole stack.

    Tries, in order: direct reads from contiguous uncompressed data (ImageJ
    stacks, including those over 4 GB), one open file handle with per-page
    reads, and a full read as the last resort. Direct reads use plain
    seek/read, so they also work where memory mapping does not (network and
    WSL /mnt drives).

    A read that the drive fails (a USB drive that resets, a network share that
    drops) is tried again with the file opened anew (retry_drive_errors); an
    error that remains names the file.
    """

    def __init__(self, video_path):
        self.path = str(video_path)
        self.mode = None
        self._tif = None
        self._fh = None
        self._array = None
        self._map = None          # memory map for read_window (made on first use)
        self._map_state = None    # None: not tried; False: unavailable; else the array view

        tif, layout, imagej_stack = retry_drive_errors("the file's header", self.path, self._open_tiff)

        if layout is not None:
            tif.close()
            self._offset, self._file_dtype, self._frame_shape = layout
            self._frame_values = 1
            for n in self._frame_shape:
                self._frame_values *= n
            self._fh = retry_drive_errors("the file", self.path, lambda: open(self.path, "rb"))
            self.mode = "contiguous"
            return

        if not imagej_stack and len(tif.pages) >= self.num_frames:
            # Keep one handle open: reopening the file for every frame walks the
            # IFD chain from the start each time.
            self._tif = tif
            self.mode = "pages"
            return
        tif.close()

        array = retry_drive_errors("the whole stack", self.path, lambda: read_tiff_stack(self.path))
        self._array = array[None, ...] if array.ndim == 2 else array
        self.num_frames = int(self._array.shape[0])
        self.height, self.width = int(self._array.shape[1]), int(self._array.shape[2])
        self.mode = "memory"

    def _open_tiff(self):
        """Open the file with tifffile and read its layout: (TiffFile, layout or None, imagej_stack)."""
        import tifffile

        tif = tifffile.TiffFile(self.path)
        try:
            self.num_frames, self.height, self.width, imagej_stack = tiff_stack_geometry(tif)
            layout = contiguous_tiff_layout(tif, self.num_frames, self.height, self.width)
        except Exception:
            tif.close()
            raise
        return tif, layout, imagej_stack

    def _reopen(self):
        """Open the file again after the drive failed a read (the old handle may be dead)."""
        if self.mode == "contiguous":
            old, self._fh = self._fh, None
            if old is not None:
                try:
                    old.close()
                except OSError:
                    pass
            self._fh = open(self.path, "rb")
        elif self.mode == "pages":
            import tifffile

            old, self._tif = self._tif, None
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            self._tif = tifffile.TiffFile(self.path)

    def _read_bytes(self, offset, size, what):
        """``size`` bytes of the file from ``offset``, tried again when the drive fails."""
        import numpy as np

        def read():
            raw = np.empty(size, dtype=np.uint8)
            view = memoryview(raw)
            self._fh.seek(offset)
            pos, chunk = 0, 64 << 20
            while pos < size:
                got = self._fh.readinto(view[pos:pos + chunk])
                if not got:
                    raise IOError(f"{self.path}: file ends before the end of {what}")
                pos += got
            return raw

        return retry_drive_errors(what, self.path, read, self._reopen)

    def read(self, index):
        """Frame ``index`` as stored: (H,W) or (H,W,C)."""
        import numpy as np

        index = int(index)
        if self.mode == "contiguous":
            return self.read_range(index, index)[0]
        if self.mode == "pages":
            try:
                return retry_drive_errors(f"frame {index + 1}", self.path,
                                          lambda: self._tif.pages[index].asarray(), self._reopen)
            except ValueError as exc:
                if not needs_missing_codec(exc):
                    raise
                return read_tiff_with_opencv(self.path, index, 1)[0]
        return np.asarray(self._array[index])

    def read_range(self, start, end):
        """Frames ``start``..``end`` (inclusive) as one array."""
        import numpy as np

        start, end = int(start), int(end)
        if not 0 <= start <= end < self.num_frames:
            raise IndexError(f"frames {start}-{end} outside 0-{self.num_frames - 1}")
        if self.mode != "contiguous":
            return np.stack([self.read(i) for i in range(start, end + 1)], axis=0)
        count = end - start + 1
        itemsize = self._file_dtype.itemsize
        what = f"frame {start + 1}" if count == 1 else f"frames {start + 1}-{end + 1}"
        raw = self._read_bytes(self._offset + start * self._frame_values * itemsize,
                               count * self._frame_values * itemsize, what)
        out = raw.view(self._file_dtype).reshape((count,) + self._frame_shape)
        if not out.dtype.isnative:
            out = out.astype(out.dtype.newbyteorder("="))
        return out

    def read_window(self, index, y0, y1, x0, x1):
        """Rows y0..y1-1 and columns x0..x1-1 of frame ``index``: (h,w) or (h,w,C).

        On contiguous stacks only those rows are read from the file, so following
        a point through a clip costs a few kilobytes per frame instead of the
        whole video.
        """
        import numpy as np

        index = int(index)
        if self.mode != "contiguous":
            return np.asarray(self.read(index))[y0:y1, x0:x1]
        if not 0 <= index < self.num_frames:
            raise IndexError(f"frame {index} outside 0-{self.num_frames - 1}")
        y0, y1 = max(0, int(y0)), min(self.height, int(y1))
        x0, x1 = max(0, int(x0)), min(self.width, int(x1))
        view = self._mapped()
        if view is not None:
            out = view[index, y0:y1, x0:x1]
            return out if out.dtype.isnative else out.astype(out.dtype.newbyteorder("="))
        row_shape = self._frame_shape[1:]                       # (W,) or (W, C)
        row_values = 1
        for n in row_shape:
            row_values *= n
        itemsize = self._file_dtype.itemsize
        if y1 <= y0 or x1 <= x0:
            return np.empty((max(0, y1 - y0), max(0, x1 - x0)) + row_shape[1:], self._file_dtype.newbyteorder("="))
        raw = self._read_bytes(self._offset + (index * self._frame_values + y0 * row_values) * itemsize,
                               (y1 - y0) * row_values * itemsize, f"frame {index + 1}")
        out = raw.view(self._file_dtype).reshape((y1 - y0,) + row_shape)[:, x0:x1]
        if not out.dtype.isnative:
            out = out.astype(out.dtype.newbyteorder("="))
        return out

    def _mapped(self):
        """The contiguous stack as a memory-mapped array view, or None where mapping
        is not possible (then windows are read with seek/read)."""
        import numpy as np

        if self._map_state is None:
            try:
                self._map = np.memmap(self.path, dtype=self._file_dtype, mode="r", offset=self._offset,
                                      shape=(self.num_frames,) + tuple(self._frame_shape))
                self._map_state = np.asarray(self._map)
            except (OSError, ValueError):
                self._map, self._map_state = None, False
        return None if self._map_state is False else self._map_state

    def close(self):
        if self._tif is not None:
            self._tif.close()
            self._tif = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._array = None
        self._map_state = None
        self._map = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def load_tiff_range(video_path, frame_start=None, frame_end=None):
    """Load frames frame_start..frame_end (inclusive) of a TIFF, reading only
    those frames when the file layout allows it.

    Returns (volume T,H,W float32, full_T, full_H, full_W).
    """
    import numpy as np

    with TiffFrameReader(video_path) as reader:
        full_t = reader.num_frames
        end = (full_t - 1) if frame_end is None else min(int(frame_end), full_t - 1)
        start = 0 if frame_start is None else min(max(0, int(frame_start)), end)
        vol = _ensure_thw(reader.read_range(start, end))
        return vol.astype(np.float32, copy=False), int(full_t), reader.height, reader.width


def _ensure_thw(vol):
    import numpy as np

    if vol.ndim == 2:
        return vol[None, ...]
    if vol.ndim == 4:
        if vol.shape[-1] in (3, 4):
            vol = np.mean(vol[..., :3], axis=-1)
        elif vol.shape[1] in (3, 4):
            vol = np.mean(vol[:, :3, :, :], axis=1)
        else:
            raise ValueError(f"Unexpected 4D TIFF shape: {vol.shape}")
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume (T,H,W), got {vol.shape}")
    if vol.shape[-1] <= 10 and vol.shape[-1] < vol.shape[0] and vol.shape[-1] < vol.shape[1]:
        vol = np.moveaxis(vol, -1, 0)
    return vol
