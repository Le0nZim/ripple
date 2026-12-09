#!/usr/bin/env python3
"""RIPPLE tracking engine: a long-running process that keeps optical flow in memory.

The app sends one JSON request per connection (TCP on Windows, a Unix socket on
macOS and Linux) and gets one JSON reply.

- Optical flow: DIS (OpenCV) on the CPU, computed once per video or clip and
  kept in memory (float16 for large clips), optionally cached to .npz files.
- Tracks: RIPTIDE (the default: flow chains locked onto the clicked pattern,
  spliced where they agree), Full-Blend (legacy: flow from each anchor,
  blended) and Blob-Assisted (Full-Blend that also snaps to bright spots).
- Formats: TIFF stacks and AVI videos.
"""

import argparse
import json
import sys
import socket
import os
import shutil
import signal
import time
import gc
from time import perf_counter as _pc

import video_batch

# Write output as UTF-8 (Windows defaults to cp1252, which cannot print the
# symbols used in these messages) and line by line, so the log keeps the last
# messages even when the operating system kills the server (out of memory).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass

import numpy as np
import tifffile

try:
    import psutil  # For memory checking (optional)
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
import cv2  # For DIS optical flow


# AVI files are read by video_batch.read_avi, which imports mediapy (IPython and
# matplotlib: about half a second) only when it is used.

# For blob detection in auto-track propagation (similar to jellyfish_tracker)
try:
    from skimage.feature import blob_log
    from skimage import measure
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("WARNING: skimage not available, blob detection will be disabled")

# Memory optimization constants
# If available RAM drops below this, use memory-efficient mode
LOW_MEMORY_THRESHOLD_MB = 4000  # 4 GB
# If flow array exceeds this size, store as float16
FLOAT16_THRESHOLD_MB = 500  # 500 MB

def get_available_memory_mb():
    """Get available system memory in MB."""
    if HAS_PSUTIL:
        return psutil.virtual_memory().available / (1024 * 1024)
    # Fallback: read from /proc/meminfo on Linux
    try:
        with open('/proc/meminfo', 'r') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / 1024  # KB to MB
    except:
        pass
    return 8000  # Assume 8GB available if we can't check


class MemoryEfficientFlowArray:
    """Wrapper for optical flow arrays that uses float16 storage with float32 access.
    
    This class provides 50% memory reduction by storing flows as float16
    while providing transparent float32 access for computations.
    
    The precision loss is negligible for optical flow (typically < 0.001 pixels).
    """
    
    def __init__(self, flows, use_float16=True, copy=True):
        """
        Args:
            flows: numpy array of optical flow (T, H, W, 2)
            use_float16: Whether to convert to float16 for storage
            copy: If False, adopt ``flows`` when it already has the storage dtype.
                  Large flows must not be copied: a 12,000-frame clip is tens of GB.
        """
        dtype = np.float16 if use_float16 else np.float32
        if isinstance(flows, MemoryEfficientFlowArray):
            # Re-wrap the stored data directly; numpy cannot read this class
            # through the float32 view without doubling the memory.
            flows = flows.get_raw()
        if copy:
            self._data = np.array(flows, dtype=dtype, copy=True)
        else:
            self._data = np.ascontiguousarray(flows, dtype=dtype)
        self._is_float16 = bool(use_float16)
        
        self._shape = self._data.shape
        self._dtype = np.float32  # Report as float32 for compatibility
    
    @property
    def shape(self):
        return self._shape
    
    @property
    def dtype(self):
        return self._dtype
    
    @property
    def nbytes(self):
        return self._data.nbytes
    
    @property
    def ndim(self):
        return self._data.ndim
    
    def __getitem__(self, key):
        """Access flow data, converting to float32 if stored as float16."""
        result = self._data[key]
        if self._is_float16:
            # Convert to float32 for computation
            if isinstance(result, np.ndarray):
                return result.astype(np.float32)
            else:
                # Single value - numpy will handle conversion
                return float(result)
        return result
    
    def get_raw(self):
        """Get the raw underlying array (float16 or float32)."""
        return self._data

    def __len__(self):
        return self._shape[0]

    def __array__(self, dtype=None, copy=None):
        """Let numpy functions read the flow as float32, as indexing does."""
        data = self.as_float32()
        if dtype is not None and np.dtype(dtype) != data.dtype:
            return data.astype(dtype)
        return data.copy() if copy else data
    
    def as_float32(self):
        """Get a full float32 copy (for operations that require it)."""
        if self._is_float16:
            return self._data.astype(np.float32)
        return self._data
    
    def memory_savings_mb(self):
        """Return memory saved compared to float32 storage."""
        if self._is_float16:
            return self._data.nbytes / (1024 * 1024)  # Saved = same as current (50%)
        return 0


def load_flows_memory_efficient(flows_array):
    """Load flow array with automatic float16 compression if needed.
    
    This should be called when loading flows from disk (.npz files) to ensure
    memory-efficient storage when RAM is limited or array is large.
    
    Args:
        flows_array: numpy array from np.load (may be float32 or float16)
    
    Returns:
        MemoryEfficientFlowArray or np.ndarray depending on memory conditions
    """
    import gc
    
    # Calculate memory that float32 would need
    flow_size_mb = np.prod(flows_array.shape) * 4 / (1024 * 1024)
    available_mb = get_available_memory_mb()
    
    # Use float16 wrapper if array is large or RAM is low
    use_float16 = (flow_size_mb > FLOAT16_THRESHOLD_MB or 
                   available_mb < LOW_MEMORY_THRESHOLD_MB)
    
    if use_float16:
        # Wrap in memory-efficient container (converts to float16 if not already).
        # Arrays read from .npz files are private copies, so adopt them as-is.
        wrapper = MemoryEfficientFlowArray(flows_array, use_float16=True, copy=False)
        saved_mb = flow_size_mb - (wrapper.nbytes / (1024 * 1024))
        print(f"  💾 Memory-efficient loading: {wrapper.nbytes/(1024*1024):.0f} MB "
              f"(saved {saved_mb:.0f} MB, avail RAM: {available_mb:.0f} MB)")
        # Force garbage collection to free the memory-mapped array
        gc.collect()
        return wrapper
    else:
        # Standard float32 storage - copy to avoid memory-mapped access issues
        result = np.array(flows_array, dtype=np.float32, copy=True)
        gc.collect()
        return result



# Share of free RAM (plus free swap) a single flow array may take. The rest
# covers frame buffers, the tracking models and the operating system.
FLOW_RAM_HEADROOM = 0.85


def _current_user():
    """Name of the account the engine runs as, or "" when the system does not say.

    The system is asked. USERNAME and LOGNAME are not trusted: a process started
    by a program of another account can inherit that account's environment, and
    RIPPLE would then take this engine for its own.
    """
    try:
        if os.name == "nt":
            import ctypes
            size = ctypes.c_ulong(257)
            name = ctypes.create_unicode_buffer(size.value)
            if ctypes.windll.advapi32.GetUserNameW(name, ctypes.byref(size)) and name.value:
                return name.value
        else:
            import pwd
            return pwd.getpwuid(os.getuid()).pw_name
    except Exception:
        pass
    try:
        import getpass
        return getpass.getuser()
    except Exception:
        return ""


def _part_path(path):
    """Name under which a flow file is written before it takes its real name.

    It ends in .npz (np.savez would add that otherwise) and does not match the
    pattern stored flows are found by, so a half-written file is never loaded.
    """
    return path[:-4] + ".part.npz" if path.endswith(".npz") else path + ".part.npz"


# Free space that storing a flow must leave on its drive. The annotations are saved
# on the same drive (next to the video), and a full system drive stops the desktop.
FLOW_STORE_RESERVE_BYTES = 1 << 30


def store_flow(path, flows, **fields):
    """Write optical flow to ``path`` (.npz); None when stored, else why it was not.

    A stored flow only saves computing it again, so storing it never fails the
    computation: a flow that would leave its drive almost full is not written,
    and a write that fails (a full drive, an input/output error, a drive that is
    read-only) removes its partial file and returns the reason.
    """
    needed = int(getattr(flows, "nbytes", 0)) + (1 << 20)
    try:
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    except OSError:
        free = None
    if free is not None and free - needed < FLOW_STORE_RESERVE_BYTES:
        return (f"the drive has {free / 1024 ** 3:.1f} GB free, and the flow needs "
                f"{needed / 1024 ** 3:.1f} GB plus {FLOW_STORE_RESERVE_BYTES / 1024 ** 3:.0f} GB "
                "that RIPPLE keeps free for the annotations")
    part = _part_path(path)
    try:
        np.savez(part, flows=flows, **fields)
        os.replace(part, path)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        try:
            os.remove(part)
        except OSError:
            pass
        return video_batch.explain_os_error(exc, path) or f"{type(exc).__name__}: {exc}"
    return None


def _flow_not_stored_warning(reason):
    reason = reason.rstrip()
    return (f"The optical flow was computed but not stored next to the video: {reason}"
            f"{'' if reason.endswith('.') else '.'} RIPPLE computes the flow again the next time it is needed.")


_DIS_MIN_SIDE = 32


def _dis_flow(dis, prev, curr):
    """DIS optical flow from ``prev`` to ``curr``.

    OpenCV's DIS ends the process (a segmentation fault) on short, wide frames:
    one side under about 25 px with the other 64 px or more. Such frames are
    padded to 32 px by repeating their edge, and the flow is cut back to the
    frame. Other frames are computed as they are.
    """
    h, w = prev.shape[:2]
    pad_h = max(0, _DIS_MIN_SIDE - h)
    pad_w = max(0, _DIS_MIN_SIDE - w)
    if not (pad_h or pad_w) or max(h, w) < 64:
        return dis.calc(prev, curr, None)
    import cv2
    a = cv2.copyMakeBorder(prev, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    b = cv2.copyMakeBorder(curr, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    return dis.calc(a, b, None)[:h, :w]


class UserFacingError(Exception):
    """An error whose message is written for the person using RIPPLE."""


class FlowMemoryError(UserFacingError):
    """A clip's optical flow does not fit in the RAM this computer has free."""



def _free_memory_bytes():
    """Free RAM plus free swap in bytes, or None if unknown."""
    if not HAS_PSUTIL:
        return None
    try:
        return int(psutil.virtual_memory().available + psutil.swap_memory().free)
    except Exception:
        return None


def allocate_flow_array(num_pairs, flow_h, flow_w, frame_start=None, frame_end=None):
    """Allocate a (pairs, H, W, 2) flow array in its final storage dtype.

    Writing each pair straight into the final float16 array keeps peak RAM at
    the stored size. The old path kept a float32 copy (2x) and stacked a list of
    float32 frames (another 2x), so the server needed about 4x the memory the
    clip planner budgets and the OS killed it on long clips.

    Raises FlowMemoryError with a message for the user when the array cannot fit.
    """
    num_pairs = max(0, int(num_pairs))
    values = num_pairs * int(flow_h) * int(flow_w) * 2
    float32_mb = values * 4 / (1024 * 1024)
    use_float16 = (float32_mb > FLOAT16_THRESHOLD_MB or
                   get_available_memory_mb() < LOW_MEMORY_THRESHOLD_MB)
    dtype = np.float16 if use_float16 else np.float32
    needed = values * np.dtype(dtype).itemsize
    free = _free_memory_bytes()

    def _too_big_message():
        if video_batch.has_frame_range(frame_start, frame_end):
            what = f"Optical flow for frames {int(frame_start) + 1}-{int(frame_end) + 1}"
        else:
            what = f"Optical flow for {num_pairs + 1} frames"
        free_text = "" if free is None else f", but only about {free / 1024 ** 3:.1f} GB is free"
        return (
            f"{what} needs about {needed / 1024 ** 3:.1f} GB of RAM{free_text}. "
            "Use Tools > Split video into clips to make more, shorter clips, "
            "or raise Downsample in Advanced Settings, then try again."
        )

    if free is not None and needed > free * FLOW_RAM_HEADROOM:
        raise FlowMemoryError(_too_big_message())
    try:
        # np.empty commits pages only as they are written, so RAM grows with progress.
        flows = np.empty((num_pairs, int(flow_h), int(flow_w), 2), dtype=dtype)
    except MemoryError:
        raise FlowMemoryError(_too_big_message()) from None
    free_text = "unknown" if free is None else f"{free / 1024 ** 3:.1f} GB"
    print(f"  Flow storage: {num_pairs} x {flow_h} x {flow_w} x 2 {np.dtype(dtype).name} "
          f"({needed / 1024 ** 3:.2f} GB; free RAM + swap: {free_text})")
    return flows


def finish_flow_array(flows, label="computed"):
    """Wrap a filled flow array for the cache without copying it."""
    if flows.dtype == np.float16:
        wrapper = MemoryEfficientFlowArray(flows, use_float16=True, copy=False)
        print(f"  💾 {label} flow stored as float16: {wrapper.nbytes / (1024 * 1024):.0f} MB")
        return wrapper
    return flows


def _gray_frame_getter(read_frame, src_h, src_w, dst_h, dst_w):
    """Return get(t): frame t as min-max normalized grayscale uint8 at dst size."""
    resize = (src_h, src_w) != (dst_h, dst_w)

    def get_frame_gray(t):
        frame = np.asarray(read_frame(t)).astype(np.float32)
        if frame.ndim == 3:
            frame = np.mean(frame, axis=-1).astype(np.float32)
        if resize:
            frame = cv2.resize(frame, (dst_w, dst_h))
        return cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return get_frame_gray


# =============================================================================
# MEMORY
# =============================================================================


def release_memory():
    """Return freed arrays to the operating system (after an error or a reset)."""
    gc.collect()


class MemoryMappedVideoAccessor:
    """Memory-efficient video accessor that reads patches on demand from TIFF files.
    
    Instead of loading the entire video into RAM (which can be 10-20 GB for large TIFFs),
    this class uses tifffile's memory-mapped access to read only the small patches needed
    for blob detection. This reduces RAM usage from ~20GB to a few MB.
    
    For AVI files, falls back to loading the video into memory (usually smaller).
    """
    
    def __init__(self, video_path, target_width=None, target_height=None,
                 frame_start=None, frame_end=None):
        """
        Args:
            video_path: Path to video file (TIFF or AVI)
            target_width: Target width (if resizing needed)
            target_height: Target height (if resizing needed)
        """
        self.video_path = str(video_path)
        self.target_width = target_width
        self.target_height = target_height
        self.frame_start = frame_start
        self.frame_end = frame_end
        self._tiff = None
        self._memmap = None
        self._video_array = None  # Only used for AVI or when memmap fails
        self.is_avi = self.video_path.lower().endswith('.avi')
        self.shape = None
        self.ndim = 3
        self._needs_resize = False
        self._orig_shape = None
        
        # Cache for resized frames (avoids reloading + resizing for each patch)
        # Only used when _needs_resize is True
        self._frame_cache = {}  # {frame_idx: resized_frame}
        self._cache_max_size = 4  # Keep last 4 frames in cache
        self._cache_order = []  # LRU order
        
        self._initialize()
        # Apply resizing consistently, including AVI and TIFF fallback loaders.
        if self.target_width and self.target_height:
            self._needs_resize = self._orig_shape[1:3] != (self.target_height, self.target_width)
            self.shape = (self.shape[0], self.target_height, self.target_width)

    def _initialize_clip(self):
        """Expose local frame indices while loading only the requested clip."""
        start, end = int(self.frame_start), int(self.frame_end)
        if self.is_avi:
            frames, _ = video_batch.load_avi_range(self.video_path, start, end)
            self._video_array = np.mean(frames[..., :3], axis=-1).astype(np.float32)
        else:
            try:
                mapped = tifffile.memmap(self.video_path)
                if mapped.ndim == 2:
                    mapped = mapped[None, ...]
                self._memmap = mapped[start:end + 1]
                self.ndim = self._memmap.ndim
            except (ValueError, OSError):
                self._video_array, _, _, _ = video_batch.load_tiff_range(
                    self.video_path, start, end)
        data = self._video_array if self._video_array is not None else self._memmap
        self.shape = self._orig_shape = data.shape[:3]
        if len(self.shape) != 3 or self.shape[0] != end - start + 1:
            self.close()
            raise ValueError(f"Video does not contain the requested frames [{start}, {end}]")
    
    def _initialize(self):
        """Initialize video access.
        
        For TIFFs, we first check if all pages are memmappable. If not all pages
        can be memory-mapped (common with ImageJ TIFFs having mixed page layouts),
        we load the entire video into memory once. This avoids the very slow
        tifffile.asarray(out='memmap') call that happens for such TIFFs.
        """
        import time
        t_start = time.time()

        if video_batch.has_frame_range(self.frame_start, self.frame_end):
            self._initialize_clip()
            return
        
        if self.is_avi:
            # AVI: Load into memory (usually smaller than TIFFs)
            video = video_batch.read_avi(self.video_path)
            if video.ndim == 4 and video.shape[-1] == 3:
                # Convert to grayscale
                self._video_array = np.mean(video[..., :3], axis=-1).astype(np.float32)
            else:
                self._video_array = video.astype(np.float32)
            self.shape = self._video_array.shape
            self._orig_shape = self.shape
            print(f"  Loaded AVI for blob detection: {self.shape} ({time.time()-t_start:.2f}s)")
        else:
            # TIFF: Check if fully memmappable before attempting memmap
            try:
                self._tiff = tifffile.TiffFile(self.video_path)
                
                # Check if ALL pages are memmappable
                # Mixed memmappability causes very slow asarray(out='memmap') calls
                all_memmappable = all(page.is_memmappable for page in self._tiff.pages)
                
                if all_memmappable:
                    # Fast path: true memory-mapped access
                    self._memmap = self._tiff.asarray(out='memmap')
                    
                    # Handle different TIFF layouts
                    if self._memmap.ndim == 4:
                        # RGB TIFF - we'll convert per-patch
                        self._orig_shape = self._memmap.shape[:3]
                        self.ndim = 4
                    else:
                        self._orig_shape = self._memmap.shape
                        self.ndim = 3
                    
                    self.shape = self._orig_shape
                    
                    # Check if resize is needed
                    if self.target_width and self.target_height:
                        if self.shape[2] != self.target_width or self.shape[1] != self.target_height:
                            self._needs_resize = True
                            self.shape = (self.shape[0], self.target_height, self.target_width)
                    
                    print(f"  Memory-mapped TIFF for blob detection: {self._orig_shape} -> {self.shape} ({time.time()-t_start:.3f}s)")
                else:
                    # Slow path: load into memory (but only do this once!)
                    # This is still faster than repeated slow memmap creation
                    print(f"  TIFF has mixed memmappable pages, loading into memory...")
                    self._tiff.close()
                    self._tiff = None
                    
                    vol = video_batch.read_tiff_stack(self.video_path)
                    if vol.ndim == 4:
                        vol = np.mean(vol[..., :3], axis=-1)
                    self._video_array = vol.astype(np.float32)
                    self.shape = self._video_array.shape
                    self._orig_shape = self.shape
                    
                    # Check if resize is needed
                    if self.target_width and self.target_height:
                        if self.shape[2] != self.target_width or self.shape[1] != self.target_height:
                            self._needs_resize = True
                            self.shape = (self.shape[0], self.target_height, self.target_width)
                    
                    print(f"  Loaded TIFF into memory for blob detection: {self._orig_shape} -> {self.shape} ({time.time()-t_start:.2f}s)")
                    
            except Exception as e:
                print(f"  Warning: Memory-mapped access failed ({e}), loading into memory")
                if self._tiff:
                    self._tiff.close()
                    self._tiff = None
                vol = video_batch.read_tiff_stack(self.video_path)
                if vol.ndim == 4:
                    vol = np.mean(vol[..., :3], axis=-1)
                self._video_array = vol.astype(np.float32)
                self.shape = self._video_array.shape
                self._orig_shape = self.shape
    
    def get_patch(self, t, y_min, y_max, x_min, x_max):
        """Get a patch from the video, converting to float32.
        
        Args:
            t: Frame index (0-indexed)
            y_min, y_max: Y range (exclusive end)
            x_min, x_max: X range (exclusive end)
            
        Returns:
            float32 patch of shape (y_max-y_min, x_max-x_min)
        """
        if self._video_array is not None:
            # In-memory array (AVI, mixed-memmappable TIFF, or fallback)
            if self._needs_resize:
                # Need to resize in-memory frame on demand
                import cv2
                if t in self._frame_cache:
                    # Use cached resized frame
                    if t in self._cache_order:
                        self._cache_order.remove(t)
                    self._cache_order.append(t)
                    return self._frame_cache[t][y_min:y_max, x_min:x_max]
                
                # Load and resize frame
                frame = self._video_array[t]
                frame = cv2.resize(frame.astype(np.float32), 
                                  (self.target_width, self.target_height),
                                  interpolation=cv2.INTER_LINEAR)
                
                # Cache the resized frame
                self._frame_cache[t] = frame
                self._cache_order.append(t)
                
                # Evict oldest frames if cache is full
                while len(self._cache_order) > self._cache_max_size:
                    oldest = self._cache_order.pop(0)
                    if oldest in self._frame_cache:
                        del self._frame_cache[oldest]
                
                return frame[y_min:y_max, x_min:x_max]
            else:
                # Direct access to in-memory array (no resize needed)
                patch = self._video_array[t, y_min:y_max, x_min:x_max]
                return patch.astype(np.float32) if patch.dtype != np.float32 else patch
        
        # Memory-mapped TIFF access
        if self._needs_resize:
            # Use cached resized frame if available (avoids expensive reload + resize)
            if t in self._frame_cache:
                # Move to end of LRU order
                if t in self._cache_order:
                    self._cache_order.remove(t)
                self._cache_order.append(t)
                return self._frame_cache[t][y_min:y_max, x_min:x_max]
            
            # Need to load full frame and resize
            import cv2
            if self.ndim == 4:
                frame = np.mean(self._memmap[t, :, :, :3], axis=-1)
            else:
                frame = self._memmap[t]
            
            frame = cv2.resize(frame.astype(np.float32), 
                              (self.target_width, self.target_height),
                              interpolation=cv2.INTER_LINEAR)
            
            # Cache the resized frame
            self._frame_cache[t] = frame
            self._cache_order.append(t)
            
            # Evict oldest frames if cache is full
            while len(self._cache_order) > self._cache_max_size:
                oldest = self._cache_order.pop(0)
                if oldest in self._frame_cache:
                    del self._frame_cache[oldest]
            
            return frame[y_min:y_max, x_min:x_max]
        
        # Direct memory-mapped access (most efficient)
        if self.ndim == 4:
            # RGB TIFF - convert patch to grayscale
            patch_rgb = self._memmap[t, y_min:y_max, x_min:x_max, :3]
            patch = np.mean(patch_rgb, axis=-1).astype(np.float32)
        else:
            patch = self._memmap[t, y_min:y_max, x_min:x_max].astype(np.float32)
        
        return patch
    
    def as_array(self):
        """The clip as a plain (T, H, W) or (T, H, W, C) array view, or None.

        Available when frames need no resizing (a memory-mapped TIFF or a video
        already held in memory). Indexing the view reads only the pixels asked
        for, without the per-call cost of get_patch.
        """
        if self._needs_resize:
            return None
        data = self._video_array if self._video_array is not None else self._memmap
        return None if data is None else np.asarray(data)

    def close(self):
        """Close the TIFF file handle."""
        if self._tiff is not None:
            self._tiff.close()
            self._tiff = None
        self._memmap = None
        self._video_array = None
        self._frame_cache.clear()
        self._cache_order.clear()
    
    def __del__(self):
        self.close()




# =============================================================================
# FLOW VISUALIZATION
# =============================================================================

def flow_to_color(flow, max_flow=None):
    """
    Convert optical flow to color visualization using HSV color space.
    Optimized with vectorized operations and cv2 fallback.
    
    Args:
        flow: (H, W, 2) array with (dx, dy) flow vectors
        max_flow: Maximum flow magnitude for normalization. If None, auto-scale.
    
    Returns:
        (H, W, 3) uint8 RGB image
    """
    H, W = flow.shape[:2]
    fx, fy = flow[:, :, 0], flow[:, :, 1]
    
    # OPTIMIZATION: Use hypot for faster magnitude calculation
    mag = np.hypot(fx, fy)
    ang = np.arctan2(fy, fx)
    
    # Create HSV image
    hsv = np.zeros((H, W, 3), dtype=np.uint8)
    
    # Hue encodes direction (0-360 degrees -> 0-180 in OpenCV)
    hsv[:, :, 0] = ((ang + np.pi) * (180.0 / (2 * np.pi))).astype(np.uint8)
    
    # Saturation is always maximum
    hsv[:, :, 1] = 255
    
    # Value encodes magnitude
    if max_flow is None:
        max_flow = mag.max()
    if max_flow > 0:
        # OPTIMIZATION: Use multiply instead of divide where possible
        hsv[:, :, 2] = np.clip(mag * (255.0 / max_flow), 0, 255).astype(np.uint8)
    else:
        hsv[:, :, 2] = 0
    
    # Convert HSV to RGB - prefer cv2 for speed
    try:
        import cv2
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    except ImportError:
        # Fallback: vectorized HSV to RGB conversion without cv2
        # This is a proper vectorized implementation
        h = hsv[:, :, 0].astype(np.float32) / 180.0  # 0-1 range
        s = hsv[:, :, 1].astype(np.float32) / 255.0
        v = hsv[:, :, 2].astype(np.float32) / 255.0
        
        c = v * s
        x = c * (1 - np.abs((h * 6) % 2 - 1))
        m = v - c
        
        hi = (h * 6).astype(np.int32) % 6
        
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        
        mask0 = (hi == 0)
        mask1 = (hi == 1)
        mask2 = (hi == 2)
        mask3 = (hi == 3)
        mask4 = (hi == 4)
        mask5 = (hi == 5)
        
        rgb[mask0] = np.stack([c[mask0], x[mask0], np.zeros_like(c[mask0])], axis=-1)
        rgb[mask1] = np.stack([x[mask1], c[mask1], np.zeros_like(c[mask1])], axis=-1)
        rgb[mask2] = np.stack([np.zeros_like(c[mask2]), c[mask2], x[mask2]], axis=-1)
        rgb[mask3] = np.stack([np.zeros_like(c[mask3]), x[mask3], c[mask3]], axis=-1)
        rgb[mask4] = np.stack([x[mask4], np.zeros_like(c[mask4]), c[mask4]], axis=-1)
        rgb[mask5] = np.stack([c[mask5], np.zeros_like(c[mask5]), x[mask5]], axis=-1)
        
        rgb = ((rgb + m[:, :, np.newaxis]) * 255).astype(np.uint8)
    
    return rgb


def _clamp_xy(x, y, W, H):
    """Clamp coordinates to valid range."""
    return int(np.clip(round(x), 0, W-1)), int(np.clip(round(y), 0, H-1))


# Correction styles (request field "correction_method"). RIPTIDE is the default;
# Full-Blend is the legacy style and Blob-Assisted adds blob snapping to it.
CORRECTION_STYLES = ("riptide", "full_blend", "blob_assisted")
DEFAULT_CORRECTION_STYLE = "riptide"


def _correction_style(request):
    """The correction style a tracking request runs with.

    A missing style runs as RIPTIDE. A style this engine no longer has (removed
    ones such as "corridor_dp", or an unknown name) also runs as RIPTIDE, with
    one line in the log. Requests from older clients, and batch requests they
    saved, may also carry object_radius and crop_detection, settings of a
    removed style; nothing reads them, so such requests run as usual.
    """
    value = request.get("correction_method")
    style = "" if value is None else str(value).strip()
    if not style:
        return DEFAULT_CORRECTION_STYLE
    if style in CORRECTION_STYLES:
        return style
    print(f"Correction style '{style}' is no longer available; using RIPTIDE.", file=sys.stderr)
    return DEFAULT_CORRECTION_STYLE


def _suggest_range(spec, frame_start):
    """Clip-local (first, last) frames a track keeps, from a request or a batch track spec.

    RIPPLE sends suggest_first and suggest_last (global, 0-indexed, inclusive) for a
    trimmed track and for the mother or a daughter of a cell division, so that RIPTIDE's
    "check this frame next" falls on a frame the track has. None when not given.
    """
    first = spec.get("suggest_first")
    last = spec.get("suggest_last")
    if first is None and last is None:
        return None
    try:
        offset = int(frame_start or 0)
        lo = None if first is None else int(first) - offset
        hi = None if last is None else int(last) - offset
    except (TypeError, ValueError):
        return None
    return lo, hi


def _normalize_blob_search_radius(value, default=15):
    """Validate blob search radius in pixels (minimum 1, no hidden 5px floor)."""
    try:
        radius = float(value)
    except (TypeError, ValueError):
        radius = float(default)
    if not np.isfinite(radius) or radius <= 0:
        radius = float(default)
    return max(1, int(round(radius)))


def _normalize_local_window(value, total_frames=0, default=11):
    """Normalize local correction window to an odd frame count within safe bounds."""
    try:
        window = int(value)
    except (TypeError, ValueError):
        window = int(default)
    max_window = 10001 if total_frames <= 0 else min(10001, total_frames)
    if max_window % 2 == 0:
        max_window = max(3, max_window - 1)
    window = max(3, min(max_window, window))
    if window % 2 == 0:
        window = min(max_window, window + 1)
    return window


# =============================================================================
# FLOW-BASED TRACK CORRECTION (SEGMENT BLENDING)
# =============================================================================

def segment_flow_blend(flows, anchors, flow_scale=1, input_dims=None, cancel_check=None):
    """
    Build track by blending forward and backward flow-based propagation.
    
    This approach blends the entire segment between anchors, which improves
    accuracy when the trajectory between anchors has drifted significantly.
    
    Performance comparison (tested on real trajectory):
    - Flow-only baseline: 65.9% accuracy
    - Original DP interpolation with anchor: 41.5% (WORSE than baseline!)
    - This method (full blend): 77.2% (corrects entire segment)
    
    Args:
        flows: (T-1, flow_H, flow_W, 2) optical flow array, flow[t] is t -> t+1
               For DIS with downsample, these are the reduced dimensions.
        anchors: list of (frame, x, y) anchor points in INPUT coordinates
        flow_scale: Scale factor for converting input coords to flow coords.
                    Input coords / flow_scale = flow coords for lookup.
        input_dims: (H, W) of the input coordinate space. If None, uses flow * scale.
        
    Returns:
        track: (T, 2) float32 array of (x, y) positions in INPUT coordinates
    """
    Tm1, flow_H, flow_W, _ = flows.shape
    T = Tm1 + 1
    
    # Determine input dimensions
    if input_dims is not None:
        input_H, input_W = input_dims
    else:
        input_H = flow_H * flow_scale
        input_W = flow_W * flow_scale
    
    if not anchors:
        return np.zeros((T, 2), dtype=np.float32)
    
    anchors = sorted(set((int(t), float(x), float(y)) for (t, x, y) in anchors), key=lambda a: a[0])
    all_pos = np.zeros((T, 2), dtype=np.float32)
    
    def get_flow(t, x, y):
        """Get flow at position (x, y) in input coords, handling scaling."""
        flow_x = int(np.clip(round(x / flow_scale), 0, flow_W - 1))
        flow_y = int(np.clip(round(y / flow_scale), 0, flow_H - 1))
        return flows[t, flow_y, flow_x]
    
    # Process segments between consecutive anchors
    for (t0, x0, y0), (t1, x1, y1) in zip(anchors[:-1], anchors[1:]):
        if cancel_check is not None:
            cancel_check()
        if t1 <= t0:
            continue
        
        segment_len = t1 - t0 + 1
        
        # Forward propagation from start anchor
        forward = np.zeros((segment_len, 2), dtype=np.float32)
        pos = np.array([x0, y0], dtype=np.float32)
        for i, t in enumerate(range(t0, t1 + 1)):
            if cancel_check is not None and (i % 10 == 0):
                cancel_check()
            forward[i] = pos.copy()
            if t < t1:
                dx, dy = get_flow(t, pos[0], pos[1])
                pos[0] += float(dx)
                pos[1] += float(dy)
        
        # Backward propagation from end anchor
        backward = np.zeros((segment_len, 2), dtype=np.float32)
        pos = np.array([x1, y1], dtype=np.float32)
        for i, t in enumerate(range(t1, t0 - 1, -1)):
            if cancel_check is not None and (i % 10 == 0):
                cancel_check()
            backward[segment_len - 1 - (t1 - t)] = pos.copy()
            if t > t0:
                dx, dy = get_flow(t - 1, pos[0], pos[1])
                pos[0] -= float(dx)
                pos[1] -= float(dy)
        
        # Linear blend: 100% forward at start, 100% backward at end
        alpha = np.linspace(0, 1, segment_len)
        blended = (1 - alpha[:, None]) * forward + alpha[:, None] * backward
        all_pos[t0:t1+1] = blended
    
    # Backward propagation: frames before first anchor
    t_first, x_first, y_first = anchors[0]
    if t_first > 0:
        pos = np.array([x_first, y_first], dtype=np.float32)
        for t in range(t_first - 1, -1, -1):
            if cancel_check is not None and (t % 10 == 0):
                cancel_check()
            dx, dy = get_flow(t, pos[0], pos[1])
            pos[0] -= float(dx)
            pos[1] -= float(dy)
            all_pos[t] = pos.copy()
    
    # Forward propagation: frames after last anchor
    t_last, x_last, y_last = anchors[-1]
    pos = np.array([x_last, y_last], dtype=np.float32)
    for t in range(t_last, T):
        if cancel_check is not None and (t % 10 == 0):
            cancel_check()
        all_pos[t] = pos.copy()
        if t < T - 1:
            dx, dy = get_flow(t, pos[0], pos[1])
            pos[0] += float(dx)
            pos[1] += float(dy)
    
    return all_pos


class FlowBlendTrackBuilder:
    """
    Track builder using flow-based segment blending.
    
    Blends forward and backward flow-based propagation between anchors
    for accurate trajectory reconstruction.
    
    Supports flow stored at reduced resolution (e.g., DIS with downsample).
    """
    
    def __init__(self, T, H, W, optical_flows_np, mode=None, correction_radius=None,
                 flow_scale=1, input_dims=None, cancel_check=None):
        """
        Args:
            T: Number of frames
            H, W: Input (display) dimensions
            optical_flows_np: Flow array (may be at reduced resolution for DIS)
            mode: Kept for API compatibility
            correction_radius: Kept for API compatibility
            flow_scale: Scale factor for DIS flow (input_coords / flow_scale = flow_coords)
            input_dims: (H, W) of input coordinates, if different from H, W
        """
        self.T = T
        self.H = H
        self.W = W
        self.optical_flows_np = optical_flows_np
        self.flow_scale = flow_scale
        self.input_dims = input_dims if input_dims else (H, W)
        self.cancel_check = cancel_check
        # mode and correction_radius kept for API compatibility but not used
    
    def build_track(self, anchors):
        """Build track from anchors using flow-based segment blending."""
        if not anchors:
            raise ValueError("Provide at least one anchor, e.g. (t, x, y).")
        
        track_float = segment_flow_blend(
            self.optical_flows_np, anchors,
            flow_scale=self.flow_scale,
            input_dims=self.input_dims,
            cancel_check=self.cancel_check,
        )
        
        # Convert to int32 with clamping
        input_H, input_W = self.input_dims
        track_int = np.zeros((self.T, 2), dtype=np.int32)
        track_int[:, 0] = np.clip(np.round(track_float[:, 0]), 0, input_W - 1).astype(np.int32)
        track_int[:, 1] = np.clip(np.round(track_float[:, 1]), 0, input_H - 1).astype(np.int32)
        
        return track_int
    
    def get_cache_stats(self):
        """Return placeholder stats for compatibility."""
        return {
            "segments_cached": 0,
            "cache_hit_rate": 0.0,
            "method": "flow_blend"
        }


def segment_flow_blend_blob(flows, anchors, video_frames_or_accessor, flow_scale=1, input_dims=None,
                             search_radius=15, blob_radius=5.0, is_rgb=False, frame_shape=None, cancel_check=None):
    """
    Build track using flow+blob propagation between anchors.
    
    This method uses exactly the same propagation logic as rough track creation
    with blob detection (_propagate_with_flows_blob), but applies it between anchors:
    
    1. For each segment between consecutive anchors:
       - Forward propagation with blob detection from start anchor to mid-point
       - Backward propagation with blob detection from end anchor to mid-point
       - No blending - each half uses the propagated positions directly
    2. Before first anchor: backward propagation with blob detection
    3. After last anchor: forward propagation with blob detection
    
    Args:
        flows: (T-1, flow_H, flow_W, 2) optical flow array, flow[t] is t -> t+1
        anchors: list of (frame, x, y) anchor points in INPUT coordinates
        video_frames_or_accessor: Either numpy array (T, H, W) or (T, H, W, 3), 
                                   or a MemoryMappedVideoAccessor for efficient access
        flow_scale: Scale factor for converting input coords to flow coords
        input_dims: (H, W) of the input coordinate space
        search_radius: Radius around flow-predicted position to search for blobs
        blob_radius: Expected radius of blob for detection (in pixels)
        is_rgb: Whether video frames are RGB (only used for numpy arrays)
        frame_shape: (H, W) of frames (required if using accessor)
        
    Returns:
        track: (T, 2) float32 array of (x, y) positions in INPUT coordinates
    """
    if not HAS_SKIMAGE:
        print("WARNING: skimage not available, falling back to pure flow blend")
        return segment_flow_blend(flows, anchors, flow_scale, input_dims, cancel_check=cancel_check)
    
    Tm1, flow_H, flow_W, _ = flows.shape
    T = Tm1 + 1
    
    # Determine input dimensions
    if input_dims is not None:
        input_H, input_W = input_dims
    else:
        input_H = flow_H * flow_scale
        input_W = flow_W * flow_scale
    
    # Determine frame dimensions for blob detection
    if frame_shape is not None:
        frame_H, frame_W = frame_shape
    elif hasattr(video_frames_or_accessor, 'shape'):
        if video_frames_or_accessor.ndim == 4:
            _, frame_H, frame_W, _ = video_frames_or_accessor.shape
        else:
            _, frame_H, frame_W = video_frames_or_accessor.shape
    else:
        # Accessor with shape attribute
        frame_H, frame_W = video_frames_or_accessor.shape[1], video_frames_or_accessor.shape[2]
    
    # Check if using memory-mapped accessor or numpy array
    use_accessor = hasattr(video_frames_or_accessor, 'get_patch')
    frames = None if use_accessor else video_frames_or_accessor
    accessor = video_frames_or_accessor if use_accessor else None
    
    if not anchors:
        return np.zeros((T, 2), dtype=np.float32)
    
    anchors = sorted(set((int(t), float(x), float(y)) for (t, x, y) in anchors), key=lambda a: a[0])
    all_pos = np.zeros((T, 2), dtype=np.float32)
    
    # Blob detection parameters (same as _propagate_with_flows_blob)
    sigma_center = blob_radius / np.sqrt(2.0)
    min_sigma = max(0.5, sigma_center * 0.7)
    max_sigma = sigma_center * 1.3
    
    def get_flow(t, x, y):
        """Get flow at position (x, y) in input coords, handling scaling."""
        flow_x = int(np.clip(round(x / flow_scale), 0, flow_W - 1))
        flow_y = int(np.clip(round(y / flow_scale), 0, flow_H - 1))
        return flows[t, flow_y, flow_x]
    
    def find_blob_position(t_frame, x_pred, y_pred):
        """Search for blob near predicted position (same logic as _propagate_with_flows_blob)."""
        r = int(search_radius)
        y_min = max(0, int(y_pred) - r)
        y_max = min(frame_H, int(y_pred) + r + 1)
        x_min = max(0, int(x_pred) - r)
        x_max = min(frame_W, int(x_pred) + r + 1)
        
        # Get patch (from accessor or numpy array)
        if use_accessor:
            patch = accessor.get_patch(t_frame, y_min, y_max, x_min, x_max)
        else:
            if is_rgb:
                patch_raw = frames[t_frame, y_min:y_max, x_min:x_max, :3]
                patch = np.mean(patch_raw, axis=-1).astype(np.float32)
            else:
                patch = frames[t_frame, y_min:y_max, x_min:x_max].astype(np.float32)
        
        if patch.size == 0:
            return x_pred, y_pred
        
        # Normalize patch for blob detection
        pmin, pmax = float(patch.min()), float(patch.max())
        patch_norm = (patch - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(patch)
        
        chosen = None
        y_local = y_pred - y_min
        x_local = x_pred - x_min
        
        # Try blob_log detection first
        try:
            blobs = blob_log(
                patch_norm,
                min_sigma=min_sigma,
                max_sigma=max_sigma,
                num_sigma=5,
                threshold=0.02,
            )
            
            if len(blobs) > 0:
                # Find closest blob to predicted position
                dists = [np.hypot(by - y_local, bx - x_local) for (by, bx, _) in blobs]
                by, bx, _ = blobs[int(np.argmin(dists))]
                chosen = (y_min + by, x_min + bx)
        except Exception:
            pass
        
        # Fallback to region-based detection if no blob found
        if chosen is None:
            try:
                thresh = np.percentile(patch_norm, 70)
                mask = patch_norm > thresh
                if mask.any():
                    labels = measure.label(mask)
                    regions = measure.regionprops(labels)
                    candidates = []
                    for reg in regions:
                        eqr = reg.equivalent_diameter / 2
                        if abs(eqr - blob_radius) <= blob_radius * 0.5:
                            cy, cx = reg.centroid
                            candidates.append((np.hypot(cy - y_local, cx - x_local), cy, cx))
                    if candidates:
                        _, cy, cx = min(candidates)
                        chosen = (y_min + cy, x_min + cx)
            except Exception:
                pass
        
        if chosen is not None:
            return chosen[1], chosen[0]  # Return (x, y)
        else:
            return x_pred, y_pred
    
    # Process segments between consecutive anchors
    # Use the SAME propagation logic as _propagate_with_flows_blob:
    # - Forward propagation fills from start anchor to mid-point
    # - Backward propagation fills from end anchor to mid-point
    for (t0, x0, y0), (t1, x1, y1) in zip(anchors[:-1], anchors[1:]):
        if cancel_check is not None:
            cancel_check()
        if t1 <= t0:
            continue
        
        # Calculate mid-point frame (forward fills up to mid, backward fills from mid+1)
        mid_t = (t0 + t1) // 2
        
        # Forward propagation from start anchor (t0) to mid_t
        # Same logic as forward loop in _propagate_with_flows_blob
        pos = np.array([x0, y0], dtype=np.float32)
        for t in range(t0, mid_t + 1):
            if cancel_check is not None and (t % 10 == 0):
                cancel_check()
            # Record position
            all_pos[t] = pos.copy()
            
            if t < mid_t:
                # Get flow prediction
                dx, dy = get_flow(t, pos[0], pos[1])
                
                # Flow-predicted position
                x_pred = np.clip(pos[0] + float(dx), 0, input_W - 1)
                y_pred = np.clip(pos[1] + float(dy), 0, input_H - 1)
                
                # Refine with blob detection
                x_refined, y_refined = find_blob_position(t + 1, x_pred, y_pred)
                pos[0] = float(x_refined)
                pos[1] = float(y_refined)
        
        # Backward propagation from end anchor (t1) to mid_t+1
        # Same logic as backward loop in _propagate_with_flows_blob
        pos = np.array([x1, y1], dtype=np.float32)
        for t in range(t1, mid_t, -1):
            if cancel_check is not None and (t % 10 == 0):
                cancel_check()
            # Record position
            all_pos[t] = pos.copy()
            
            if t > mid_t + 1:
                # Iterative backward flow estimation (3 iterations as in original)
                x_est = pos[0]
                y_est = pos[1]
                
                for _ in range(3):
                    dx, dy = get_flow(t - 1, x_est, y_est)
                    x_est = np.clip(pos[0] - float(dx), 0, input_W - 1)
                    y_est = np.clip(pos[1] - float(dy), 0, input_H - 1)
                
                # Refine with blob detection
                x_refined, y_refined = find_blob_position(t - 1, x_est, y_est)
                pos[0] = float(x_refined)
                pos[1] = float(y_refined)
    
    # Backward propagation: frames before first anchor
    # Same logic as backward propagation in _propagate_with_flows_blob
    t_first, x_first, y_first = anchors[0]
    if t_first > 0:
        pos = np.array([x_first, y_first], dtype=np.float32)
        for t in range(t_first - 1, -1, -1):
            if cancel_check is not None and (t % 10 == 0):
                cancel_check()
            # Iterative backward flow estimation
            x_est = pos[0]
            y_est = pos[1]
            
            for _ in range(3):
                dx, dy = get_flow(t, x_est, y_est)
                x_est = np.clip(pos[0] - float(dx), 0, input_W - 1)
                y_est = np.clip(pos[1] - float(dy), 0, input_H - 1)
            
            # Refine with blob detection
            x_refined, y_refined = find_blob_position(t, x_est, y_est)
            pos[0] = float(x_refined)
            pos[1] = float(y_refined)
            
            # Record position
            all_pos[t] = pos.copy()
    
    # Forward propagation: frames after last anchor
    # Same logic as forward propagation in _propagate_with_flows_blob
    t_last, x_last, y_last = anchors[-1]
    pos = np.array([x_last, y_last], dtype=np.float32)
    for t in range(t_last, T):
        if cancel_check is not None and (t % 10 == 0):
            cancel_check()
        # Record position
        all_pos[t] = pos.copy()
        
        if t < T - 1:
            # Get flow prediction
            dx, dy = get_flow(t, pos[0], pos[1])
            
            # Flow-predicted position
            x_pred = np.clip(pos[0] + float(dx), 0, input_W - 1)
            y_pred = np.clip(pos[1] + float(dy), 0, input_H - 1)
            
            # Refine with blob detection
            x_refined, y_refined = find_blob_position(t + 1, x_pred, y_pred)
            pos[0] = float(x_refined)
            pos[1] = float(y_refined)
    
    return all_pos


class FlowBlendBlobTrackBuilder:
    """
    Track builder using flow-based segment blending with blob detection refinement.
    
    Combines forward and backward flow+blob propagation between anchors
    for more accurate trajectory reconstruction when tracking particle-like objects.
    
    Supports flow stored at reduced resolution (e.g., DIS with downsample).
    """
    
    def __init__(self, T, H, W, optical_flows_np, video_frames_or_accessor,
                 flow_scale=1, input_dims=None, search_radius=15, blob_radius=5.0,
                 is_rgb=False, frame_shape=None, cancel_check=None):
        """
        Args:
            T: Number of frames
            H, W: Input (display) dimensions
            optical_flows_np: Flow array (may be at reduced resolution for DIS)
            video_frames_or_accessor: Video frames or accessor for blob detection
            flow_scale: Scale factor for DIS flow
            input_dims: (H, W) of input coordinates
            search_radius: Radius around flow-predicted position to search for blobs
            blob_radius: Expected radius of blob for detection
            is_rgb: Whether video frames are RGB
            frame_shape: (H, W) of frames (required if using accessor)
        """
        self.T = T
        self.H = H
        self.W = W
        self.optical_flows_np = optical_flows_np
        self.video_frames_or_accessor = video_frames_or_accessor
        self.flow_scale = flow_scale
        self.input_dims = input_dims if input_dims else (H, W)
        self.search_radius = search_radius
        self.blob_radius = blob_radius
        self.is_rgb = is_rgb
        self.frame_shape = frame_shape
        self.cancel_check = cancel_check
    
    def build_track(self, anchors):
        """Build track from anchors using flow+blob segment blending."""
        if not anchors:
            raise ValueError("Provide at least one anchor, e.g. (t, x, y).")
        
        track_float = segment_flow_blend_blob(
            self.optical_flows_np, anchors, self.video_frames_or_accessor,
            flow_scale=self.flow_scale,
            input_dims=self.input_dims,
            search_radius=self.search_radius,
            blob_radius=self.blob_radius,
            is_rgb=self.is_rgb,
            frame_shape=self.frame_shape,
            cancel_check=self.cancel_check,
        )
        
        # Convert to int32 with clamping
        input_H, input_W = self.input_dims
        track_int = np.zeros((self.T, 2), dtype=np.int32)
        track_int[:, 0] = np.clip(np.round(track_float[:, 0]), 0, input_W - 1).astype(np.int32)
        track_int[:, 1] = np.clip(np.round(track_float[:, 1]), 0, input_H - 1).astype(np.int32)
        
        return track_int
    
    def get_cache_stats(self):
        """Return placeholder stats for compatibility."""
        return {
            "segments_cached": 0,
            "cache_hit_rate": 0.0,
            "method": "flow_blend_blob"
        }



# =============================================================================
# PERSISTENT TRACKING SERVER
# =============================================================================


class OperationCancelledError(Exception):
    """Raised when a long-running operation is cancelled by the user."""
    pass


class TrackingServer:
    """Socket server for handling tracking requests (Unix socket or TCP)."""
    
    def __init__(self, socket_path, tcp_host=None, tcp_port=9876):
        self.socket_path = socket_path
        self.tcp_host = tcp_host
        self.tcp_port = tcp_port
        self.use_tcp = tcp_host is not None
        self.running = False
        self.server_socket = None
        
        # Cancellation support for long-running operations
        import threading
        self._cancelled = threading.Event()  # Thread-safe cancellation flag
        self._operation_in_progress = threading.Event()  # Track if an operation is running
        self._operation_lock = threading.Lock()  # Prevent concurrent operations
        
        # Flow cache: {video_path: {flows_np, timestamp, metadata}}
        self.flow_cache = {}
        self._current_video_path = None  # Track which video is currently loaded

        # Video metadata: {video_path: {'original_shape': (T,H,W), 'resized_shape': (T,H,W), 'is_avi': bool}}
        self.video_metadata = {}

        # Video accessor cache for blob detection (avoids slow re-initialization)
        # Key: (video_path, target_width, target_height) -> MemoryMappedVideoAccessor
        self._video_accessor_cache = {}
        self._video_accessor_cache_path = None  # Track which video is cached
        # RIPTIDE keeps one clip's solver caches (and its frame reader) between requests
        self._riptide_context = None
        self._riptide_context_key = None
    
    def is_cancelled(self):
        """Check if the current operation has been cancelled."""
        return self._cancelled.is_set()
    
    def _check_cancelled(self, operation_name="operation"):
        """Check cancellation flag and raise exception if cancelled.
        
        Call this periodically in long-running operations to allow cancellation.
        """
        if self._cancelled.is_set():
            print(f"⚠️ {operation_name} cancelled by user")
            raise OperationCancelledError(f"{operation_name} cancelled")
    
    def _clear_flow_cache_for_new_video(self, new_video_path):
        """Clear flow cache when switching to a different video to free memory.
        
        This is critical for memory management - large flow arrays (4-9 GB) 
        should not persist when the user switches to a different video.
        """
        import gc
        
        new_base = os.path.normcase(os.path.realpath(new_video_path))
        current_base = (os.path.normcase(os.path.realpath(self._current_video_path))
                        if self._current_video_path else None)
        
        # If switching to a different video, clear the cache
        if current_base and new_base != current_base:
            old_cache_size = sum(
                entry.get('flows_np').nbytes if hasattr(entry.get('flows_np'), 'nbytes') else 0
                for entry in self.flow_cache.values()
            ) / (1024 * 1024)
            
            print(f"🧹 Switching video: {current_base} → {new_base}")
            if old_cache_size > 10:
                print(f"   Clearing {old_cache_size:.0f} MB flow cache")
            
            # Clear all server caches
            self.flow_cache.clear()
            self.video_metadata.clear()
            self._clear_video_accessor_cache()
            self._release_riptide_context()
            gc.collect()
        
        self._current_video_path = new_video_path

    def _request_frame_range(self, request, total_frames=None):
        return video_batch.resolve_frame_range(request, total_frames)

    def _flow_key(self, video_path, request=None, extra="", frame_start=None, frame_end=None):
        if request is not None and frame_start is None and frame_end is None:
            frame_start, frame_end = video_batch.resolve_frame_range(request)
        return video_batch.flow_cache_key(video_path, frame_start, frame_end, extra)

    def _get_cached_flow(self, video_path, request=None, extra=""):
        key = self._flow_key(video_path, request=request, extra=extra)
        requested_range = self._request_frame_range(request)
        for entry in (self.flow_cache.get(key), self.flow_cache.get(video_path)):
            if entry is None:
                continue
            metadata = entry.get("metadata", {})
            cached_range = self._request_frame_range(metadata)
            if cached_range != requested_range:
                continue
            self.video_metadata[video_path] = metadata
            return entry
        return None

    def _flow_entry_for(self, request):
        """The cached flow for this request, computing DIS flow (in memory) if none is cached.

        The app computes or loads flow before it tracks; this covers clients that
        send a tracking request first, or a request after the engine restarted.
        """
        video_path = request["video_path"]
        entry = self._get_cached_flow(video_path, request)
        if not entry:
            keys = ("video_path", "video_name", "frame_start", "frame_end", "start_frame",
                    "end_frame", "downsample_factor", "target_width", "target_height")
            flow_request = {k: request[k] for k in keys if k in request}
            flow_request["save_to_disk"] = False
            print("No optical flow cached for this video: computing DIS flow first.", file=sys.stderr)
            self._compute_dis_flow(flow_request)
            entry = self._get_cached_flow(video_path, request)
        if not entry:
            raise RuntimeError("Optical flow unavailable after recompute")
        return entry

    def _remember_flow(self, video_path, entry, request=None, extra="", frame_start=None, frame_end=None):
        if request is not None and frame_start is None and frame_end is None:
            frame_start, frame_end = self._request_frame_range(request)
        metadata = entry.setdefault("metadata", {})
        if video_batch.has_frame_range(frame_start, frame_end):
            metadata.update(frame_start=int(frame_start), frame_end=int(frame_end))
        key = self._flow_key(
            video_path, request=request, extra=extra,
            frame_start=frame_start, frame_end=frame_end,
        )
        self.flow_cache[key] = entry
        self.flow_cache[video_path] = entry
        metadata = entry.get("metadata")
        if metadata is not None:
            self.video_metadata[key] = metadata
            self.video_metadata[video_path] = metadata
        return entry

    def _memory_status(self, request):
        payload = video_batch.memory_status_payload()
        flow_bytes = 0
        seen = set()
        for entry in self.flow_cache.values():
            flows = entry.get("flows_np") if isinstance(entry, dict) else None
            if flows is None or id(flows) in seen:
                continue
            seen.add(id(flows))
            if hasattr(flows, "nbytes"):
                flow_bytes += int(flows.nbytes)
            elif hasattr(flows, "_data") and hasattr(flows._data, "nbytes"):
                flow_bytes += int(flows._data.nbytes)
        payload["flow_cache_entries"] = len(self.flow_cache)
        payload["flow_cache_bytes"] = flow_bytes
        payload["flow_cache_keys"] = [str(k) for k in self.flow_cache.keys()]
        return payload
    
    def _clear_video_accessor_cache(self):
        """Clear the video accessor cache and close any open file handles."""
        for cache_key, accessor in self._video_accessor_cache.items():
            try:
                accessor.close()
            except Exception as e:
                print(f"  Warning: Failed to close accessor for {cache_key}: {e}")
        self._video_accessor_cache.clear()
        self._video_accessor_cache_path = None
        # Same policy as the accessors: only one clip's frames stay in memory.
        self._release_riptide_context()

    def _release_riptide_context(self):
        """Drop RIPTIDE's cached chains and close its frame reader (clip/video switch, memory clears)."""
        context = getattr(self, "_riptide_context", None)
        if context is not None:
            print("  Releasing RIPTIDE cache", file=sys.stderr)
            try:
                context["reader"].close()
            except Exception as e:
                print(f"  Warning: failed to close RIPTIDE frame reader: {e}", file=sys.stderr)
        self._riptide_context = None
        self._riptide_context_key = None

    def _riptide_clip(self, video_path, flows, flow_scale, input_H, input_W, frame_start, frame_end):
        """Frames and flow of the clip for RIPTIDE, plus the object to close when done.

        RIPTIDE reads a small window per frame. Uncompressed TIFF stacks are read
        straight from the file, a few rows at a time, so nothing is loaded up front.
        Compressed and page-by-page TIFFs are decoded one frame at a time, with the
        last frames kept. Other videos (AVI, or a size other than the flow's) go
        through the video accessor, which memory-maps the file or holds it in memory.
        """
        import riptide

        T = int(flows.shape[0]) + 1
        first = 0 if frame_start is None else max(0, int(frame_start))
        if not str(video_path).lower().endswith('.avi'):
            reader = None
            try:
                reader = video_batch.TiffFrameReader(video_path)
                if (reader.height, reader.width) == (input_H, input_W) and first + T <= reader.num_frames:
                    if reader.mode == "contiguous":
                        def read(t, y0, y1, x0, x1):
                            return reader.read_window(first + t, y0, y1, x0, x1)
                    else:
                        # A chain visits the frames in order, so a frame is decoded once and
                        # the last few are kept; the whole video is never copied or loaded.
                        import collections
                        recent = collections.OrderedDict()

                        def read(t, y0, y1, x0, x1):
                            frame = recent.get(t)
                            if frame is None:
                                frame = np.asarray(reader.read(first + t))
                                recent[t] = frame
                                while len(recent) > 32:
                                    recent.popitem(last=False)
                            else:
                                recent.move_to_end(t)
                            return frame[y0:y1, x0:x1]
                    clip = riptide.Clip(T, input_H, input_W, read, flows, flow_scale)
                    return clip, reader
                reader.close()
            except Exception:
                if reader is not None:
                    reader.close()
        else:
            # An AVI has no frame that can be read on its own without decoding the ones
            # before it, so it is decoded once and kept as it is stored (uint8, one
            # channel when it is grey) instead of as float32.
            try:
                frames = video_batch.load_avi_compact(video_path, frame_start, frame_end)
                if frames.shape[0] == T and frames.shape[1:3] == (input_H, input_W):
                    return riptide.Clip.from_array(frames, flows, flow_scale), video_batch._Frames(frames)
                del frames
            except Exception:
                pass
        accessor = MemoryMappedVideoAccessor(video_path, input_W, input_H, frame_start, frame_end)
        try:
            frames = accessor.as_array()
            if frames is not None and frames.shape[1:3] == (input_H, input_W):
                clip = riptide.Clip.from_array(frames, flows, flow_scale)
            else:
                clip = riptide.Clip.from_accessor(accessor, input_H, input_W, flows, flow_scale)
        except Exception:
            accessor.close()
            raise
        return clip, accessor

    def _riptide_builder(self, video_path, flows, flow_scale, input_H, input_W,
                         frame_start, frame_end, cancel_check):
        """RIPTIDE builder for this clip, reusing the cached solver when possible.

        The solver caches every chain under the click it starts from, so a new click
        only computes the two chains that leave it. The cache is rebuilt when the clip
        or the flow changes.
        """
        import riptide

        input_H, input_W = int(input_H), int(input_W)
        key = (os.path.abspath(video_path), frame_start, frame_end, input_H, input_W,
               tuple(flows.shape), float(flow_scale))
        context = self._riptide_context
        # The flow is matched by identity, and the context keeps the object it was built
        # on: an id() in the key could match a new flow allocated where a freed one was
        # (the float16 wrapper is not referenced by the solver, which reads its raw array).
        if context is None or self._riptide_context_key != key or context["flows"] is not flows:
            self._release_riptide_context()
            clip, reader = self._riptide_clip(video_path, flows, flow_scale, input_H, input_W,
                                              frame_start, frame_end)
            context = {"solver": riptide.Riptide(clip), "reader": reader, "flows": flows}
            self._riptide_context = context
            self._riptide_context_key = key
        context["solver"].cancel_check = cancel_check
        return riptide.RiptideBuilder(context["solver"], input_dims=(input_H, input_W))

    def _get_or_create_video_accessor(self, video_path, target_width, target_height, use_cache=True,
                                      frame_start=None, frame_end=None):
        """Get a cached video accessor or create a new one.
        
        This avoids the expensive re-initialization of video accessors, especially for:
        - AVI files (full load into memory each time)
        - TIFFs with mixed memmappable pages (slow memmap creation)
        
        Args:
            video_path: Path to video file
            target_width: Target width for resizing (or None)
            target_height: Target height for resizing (or None)
            use_cache: If True, cache the accessor for reuse (default True).
                       If False, create a new accessor each time (caller must close it).
            
        Returns:
            MemoryMappedVideoAccessor instance (cached or new)
        """
        # Normalize path for cache key
        video_path = os.path.abspath(video_path)
        
        # If caching is disabled, create a new accessor without caching
        if not use_cache:
            print(f"  Creating new video accessor (caching disabled)")
            return MemoryMappedVideoAccessor(video_path, target_width, target_height, frame_start, frame_end)
        
        cache_key = (video_path, target_width, target_height, frame_start, frame_end)
        
        # Clear cache if switching to a different video
        if self._video_accessor_cache_path and self._video_accessor_cache_path != video_path:
            print(f"  Clearing video accessor cache for new video")
            self._clear_video_accessor_cache()
        
        # Return cached accessor if available
        if cache_key in self._video_accessor_cache:
            print(f"  Using cached video accessor")
            return self._video_accessor_cache[cache_key]
        
        # Create new accessor and cache it
        print(f"  Creating new video accessor (will be cached)")
        # Keep only one clip's video frames resident at a time.
        self._clear_video_accessor_cache()
        accessor = MemoryMappedVideoAccessor(video_path, target_width, target_height, frame_start, frame_end)
        self._video_accessor_cache[cache_key] = accessor
        self._video_accessor_cache_path = video_path
        
        return accessor

    def _build_flow_filename(self, base_output_path, method, resized_shape=None, original_shape=None, **params):
        """Build a descriptive filename for optical flow based on method and parameters.
        
        Args:
            base_output_path: Original output path (used to extract directory and base name)
            method: Flow method ('dis' or 'dis_fast')
            resized_shape: (T, H, W) tuple of the processed video shape
            original_shape: (T, H, W) tuple of the original video shape (before compression)
            **params: Method-specific parameters
            
        Returns:
            Full path with descriptive filename
        """
        if base_output_path is None:
            return None
            
        directory = os.path.dirname(base_output_path)
        basename = os.path.basename(base_output_path)
        
        # Extract video name from basename (remove method suffix and extension)
        # Expected format: videoname_method_optical_flow.npz
        video_name = basename
        for suffix in ['_dis_fast_optical_flow.npz', '_dis_optical_flow.npz',
                       '_optical_flow.npz', '.npz']:
            if video_name.endswith(suffix):
                video_name = video_name[:-len(suffix)]
                break
        
        # ALWAYS include working resolution in filename for reliable matching
        # This ensures Java can filter flow files by resolution from filename alone
        size_suffix = ""
        if resized_shape is not None and len(resized_shape) >= 3:
            T, H, W = resized_shape[0], resized_shape[1], resized_shape[2]
            # Always include resolution for unambiguous file matching
            size_suffix = f"_{W}x{H}"
        
        # DIS records its downsample factor; DIS Ultrafast always runs at full resolution.
        if method == 'dis':
            param_suffix = f"_ds{params.get('downsample_factor', 2)}"
        else:
            param_suffix = ""

        range_token = video_batch.flow_range_token(
            params.get("frame_start"), params.get("frame_end")
        )
        range_suffix = f"_{range_token}" if range_token else ""
        
        # Construct final filename
        filename = f"{video_name}_{method}{size_suffix}{param_suffix}{range_suffix}_optical_flow.npz"
        return os.path.join(directory, filename)
    
    def _find_existing_flow_file(self, base_output_path, method, target_width=None, target_height=None, **params):
        """Find an existing flow file matching the video, method, resolution, AND parameters.
        
        CRITICAL: This function must validate that cached files match not just resolution,
        but also the specific parameters used to compute the flow. Different parameters
        produce different flow fields!
        
        Args:
            base_output_path: Expected output path (used to extract directory and base name)
            method: Flow method ('dis' or 'dis_fast')
            target_width: Expected width (None = uncompressed/original resolution)
            target_height: Expected height (None = uncompressed/original resolution)
            **params: Parameters that must match the cached file
                (DIS: downsample_factor; both: frame_start, frame_end).
            
        Returns:
            Path to existing file if found with matching resolution AND parameters, None otherwise
        """
        if base_output_path is None:
            return None
            
        import glob
        import re
        
        directory = os.path.dirname(base_output_path)
        basename = os.path.basename(base_output_path)
        
        # Extract video name from basename
        video_name = basename
        for suffix in ['_dis_fast_optical_flow.npz', '_dis_optical_flow.npz',
                       '_optical_flow.npz', '.npz']:
            if video_name.endswith(suffix):
                video_name = video_name[:-len(suffix)]
                break
        
        # Search for files matching pattern: videoname_method[_params]_optical_flow.npz
        pattern = os.path.join(glob.escape(directory), f"{glob.escape(video_name)}_{method}*_optical_flow.npz")
        matching_files = glob.glob(pattern)
        
        if not matching_files:
            return None
        
        # Filter by resolution: files have resolution suffix like _WxH_ or no resolution suffix.
        # Resolution pattern: _(\d+)x(\d+) followed by more suffix or _optical_flow.npz.
        # After the method: a video may carry a size in its own name.
        resolution_pattern = re.compile(r'_dis(?:_fast)?_(\d+)x(\d+)(?:_|_optical_flow\.npz)')
        
        filtered_files = []
        for f in matching_files:
            fname = os.path.basename(f)
            match = resolution_pattern.search(fname)
            
            if target_width and target_height:
                # Looking for a specific compressed resolution
                if match:
                    file_w, file_h = int(match.group(1)), int(match.group(2))
                    if file_w == target_width and file_h == target_height:
                        filtered_files.append(f)
                # Skip files without resolution suffix - they're uncompressed
            else:
                # Backward compatibility:
                # Historically, some caches had no resolution suffix. New caches ALWAYS include it.
                # If no target resolution is provided, accept BOTH tagged and untagged files.
                filtered_files.append(f)

        if not (target_width and target_height):
            # Prefer legacy no-resolution-tag files when caller didn't specify resolution.
            no_tag = []
            tagged = []
            for f in filtered_files:
                fname = os.path.basename(f)
                if resolution_pattern.search(fname):
                    tagged.append(f)
                else:
                    no_tag.append(f)
            filtered_files = no_tag if no_tag else tagged
        
        if not filtered_files:
            print(f"  No {method} flow file found matching resolution "
                  f"{'%dx%d' % (target_width, target_height) if target_width else 'original'}")
            return None

        frame_start = params.get("frame_start") if params else None
        frame_end = params.get("frame_end") if params else None
        range_filtered = [
            f for f in filtered_files
            if video_batch.filename_matches_range(os.path.basename(f), frame_start, frame_end)
        ]
        if not range_filtered:
            print(f"  No {method} flow file found matching frames {frame_start}-{frame_end}")
            return None
        filtered_files = range_filtered
        
        # CRITICAL: Filter by parameters if provided
        # Build expected parameter pattern based on method and params
        if params:
            param_filtered = self._filter_files_by_params(filtered_files, method, params)
            if param_filtered:
                filtered_files = param_filtered
            else:
                # No exact match found - log and return None to trigger recomputation
                print(f"  ⚠ Found {len(filtered_files)} {method} file(s) but none match current parameters")
                if params:
                    print(f"    Requested params: {params}")
                return None
        
        # Return the most recently modified file
        filtered_files.sort(key=lambda f: os.path.getmtime(f), reverse=True)
        return filtered_files[0]
    
    def _filter_files_by_params(self, files, method, params):
        """Keep the flow files whose names match the given parameters.

        DIS names record the downsample factor (_ds{N}); a name without it comes
        from before the tag existed and used the old default, 2. DIS Ultrafast
        has no parameters beyond resolution. Other methods match nothing.
        """
        import re

        if not params:
            return files
        if method == 'dis_fast':
            return list(files)
        if method != 'dis':
            return []
        ds = params.get('downsample_factor', 2)
        matched = []
        for f in files:
            if '_dis_fast' in os.path.basename(f):
                continue  # "<video>_dis*" also matches DIS Ultrafast files
            ds_match = re.search(r'_ds(\d+)', os.path.basename(f))
            if (int(ds_match.group(1)) == ds) if ds_match else (ds == 2):
                matched.append(f)
        return matched

    def _normalize_flow_output_path(self, request, output_path):
        """Normalize flow output_path for compute_* handlers.

        Many clients pass an output directory ("--output-dir"). For flow
        compute/load, we need a *base flow path* (ending in "_optical_flow.npz")
        so we can derive a stable video prefix and build descriptive filenames.

        Accepts either:
          - directory path -> synthesize "<dir>/<video>_optical_flow.npz"
          - file path -> return unchanged
        """
        if not output_path:
            return output_path

        try:
            is_dir = os.path.isdir(output_path)
        except Exception:
            is_dir = False

        if not is_dir:
            return output_path

        video_path = request.get("video_path")
        video_name = request.get("video_name")
        if video_name:
            base_name = str(video_name)
        elif video_path:
            base_name = os.path.splitext(os.path.basename(str(video_path)))[0]
        else:
            base_name = "video"

        return os.path.join(output_path, f"{base_name}_optical_flow.npz")
    
        
    def start(self):
        """Start the server (Unix socket or TCP based on configuration)."""
        if self.use_tcp:
            self._start_tcp_server()
        else:
            self._start_unix_server()
    
    def _start_unix_server(self):
        """Start Unix socket server (Linux/Mac)."""
        # Remove a socket left behind by a server that exited, but never take over
        # the socket of one that is still running (a second RIPPLE window).
        if os.path.exists(self.socket_path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(1)
            try:
                probe.connect(self.socket_path)
            except OSError:
                os.unlink(self.socket_path)
            else:
                raise SystemExit(f"Another tracking server is already listening on {self.socket_path}")
            finally:
                probe.close()
        
        # Create Unix socket
        self.server_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.server_socket.bind(self.socket_path)
        except OSError as exc:
            raise SystemExit(
                f"Cannot create the engine's socket at {self.socket_path} ({exc}). Unix socket "
                "paths must stay under about 100 characters; choose a shorter Socket path in "
                "Settings (or SOCKET_PATH), such as /tmp/ripple-env.sock.")
        self.server_socket.listen(5)  # Allow multiple pending connections for cancel commands
        self.running = True
        
        print(f"✓ Tracking server listening on: {self.socket_path}")
        print("Ready to accept tracking requests...")
        
        import threading
        
        # Handle connections - use threading to allow cancel commands during operations
        try:
            while self.running:
                try:
                    conn, _ = self.server_socket.accept()
                    # Handle client in a thread so we can accept cancel commands
                    client_thread = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
                    client_thread.start()
                except Exception as e:
                    if self.running:
                        print(f"ERROR handling client: {e}", file=sys.stderr)
        finally:
            self.stop()  # never leave the socket file behind
    
    def _start_tcp_server(self):
        """Start TCP socket server (Windows)."""
        import threading
        
        # Create TCP socket
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            # On Windows SO_REUSEADDR lets a second server take a port that is
            # still listening; exclusive use makes the second bind fail instead.
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.server_socket.bind((self.tcp_host, self.tcp_port))
        except OSError as exc:
            raise SystemExit(
                f"Cannot listen on {self.tcp_host}:{self.tcp_port} ({exc}). Another tracking "
                "server, or another program, is already using this port.")
        self.server_socket.listen(5)  # Allow multiple pending connections for cancel commands
        self.running = True
        
        print(f"✓ Tracking server listening on: {self.tcp_host}:{self.tcp_port}")
        print("Ready to accept tracking requests...")
        
        # Handle connections - use threading to allow cancel commands during operations
        try:
            while self.running:
                try:
                    conn, addr = self.server_socket.accept()
                    print(f"  Connection from {addr}")
                    # Handle client in a thread so we can accept cancel commands
                    client_thread = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
                    client_thread.start()
                except Exception as e:
                    if self.running:
                        print(f"ERROR handling client: {e}", file=sys.stderr)
        finally:
            self.stop()
    
    def _handle_client(self, conn):
        """Handle a client connection."""
        command = None
        try:
            # Receive request (format: JSON with newline delimiter)
            chunks = []
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if b"\n" in chunk:
                    break
            data = b"".join(chunks)
            
            if not data:
                return
            
            # Parse request
            request = json.loads(data.decode('utf-8'))
            command = request.get("command")
            
            # Handle cancel command immediately without acquiring lock
            if command == "cancel":
                if self._operation_in_progress.is_set():
                    self._cancelled.set()
                    response = {"status": "ok", "message": "Cancellation requested"}
                    print("⚠️ Cancellation requested by client")
                else:
                    response = {"status": "ok", "message": "No operation in progress to cancel"}
                # Send response and return immediately
                response_data = json.dumps(response).encode('utf-8') + b"\n"
                conn.sendall(response_data)
                conn.close()
                return
            
            # Handle status command - check if operation is in progress
            if command == "status":
                busy = self._operation_in_progress.is_set()
                response = {
                    "status": "ok",
                    "busy": busy,
                    "message": "Operation in progress" if busy else "Server idle",
                    "python": sys.executable,
                    "pid": os.getpid(),
                }
                response_data = json.dumps(response).encode('utf-8') + b"\n"
                conn.sendall(response_data)
                conn.close()
                return
            
            # For long-running operations, check if server is busy
            long_running_commands = {
                "compute_dis_flow", "compute_dis_fast_flow", "propagate_track", "optimize_track",
                "optimize_tracks", "visualize_flow",
                # Slow (I/O heavy); supports Cancel
                "compress_video",
                # Cache mutations must not race a running tracking operation.
                "load_flow", "clear_cache", "clear_memory",
            }
            
            if command in long_running_commands:
                # Try to acquire lock to prevent concurrent operations
                if not self._operation_lock.acquire(blocking=False):
                    response = {
                        "status": "error", 
                        "message": "Server busy - another operation is in progress. Cancel it first or wait.",
                        "busy": True
                    }
                    response_data = json.dumps(response).encode('utf-8') + b"\n"
                    conn.sendall(response_data)
                    conn.close()
                    return
                
                # Mark operation as in progress and clear any previous cancellation
                self._cancelled.clear()
                self._operation_in_progress.set()
            
            try:
                if command == "ping":
                    # The user name lets a second person on the same computer see that
                    # this engine is not theirs (the TCP port is shared by the machine).
                    response = {"status": "ok", "message": "pong", "user": _current_user()}
                elif command == "memory_status":
                    response = self._memory_status(request)
                elif command == "clear_cache":
                    response = self._clear_cache(request)
                elif command == "clear_memory":
                    response = self._clear_memory(request)
                elif command == "compress_video":
                    response = self._compress_video(request)
                elif command == "compute_dis_flow":
                    response = self._compute_dis_flow(request)
                elif command == "compute_dis_fast_flow":
                    response = self._compute_dis_fast_flow(request)
                elif command == "load_flow":
                    response = self._load_flow(request)
                elif command == "propagate_track":
                    response = self._propagate_track(request)
                elif command == "optimize_track":
                    response = self._optimize_track(request)
                elif command == "optimize_tracks":
                    response = self._optimize_tracks(request)
                elif command == "visualize_flow":
                    response = self._visualize_flow(request)
                elif command == "stop":
                    response = {"status": "ok", "message": "stopping"}
                    # _exit_now() ends the process once the reply is sent. Clearing
                    # self.running here let the accept loop end first, and Python's
                    # exit then killed this thread before it replied or removed the
                    # socket file.
                    self._exit_after_reply = True
                else:
                    response = {"status": "error", "message": f"Unknown command: {command}"}
            except OperationCancelledError as e:
                response = {"status": "cancelled", "message": str(e)}
            finally:
                # Release lock and clear in-progress flag for long-running operations
                if command in long_running_commands:
                    self._operation_in_progress.clear()
                    self._operation_lock.release()
            
            # Send response
            response_data = json.dumps(response).encode('utf-8') + b"\n"
            conn.sendall(response_data)
            
        except Exception as e:
            # Free whatever the failed request allocated.
            release_memory()

            # Some exceptions (e.g., AssertionError()) stringify to an empty message.
            # Always include the exception type so callers (Java UI) get actionable output.
            raw_msg = str(e).strip()
            if not raw_msg:
                raw_msg = repr(e)

            error_type = type(e).__name__
            error_msg = raw_msg
            if raw_msg and not raw_msg.startswith(error_type) and not isinstance(e, UserFacingError):
                error_msg = f"{error_type}: {raw_msg}"

            if isinstance(e, MemoryError):
                error_msg = (
                    "Not enough memory for this request. Use Tools > Split video into clips "
                    "to make more, shorter clips (or raise Downsample in Advanced Settings), "
                    "then try again.")

            # A file that could not be read or written (a drive that disconnected or
            # is full) is explained, with what to do, instead of "[Errno 5] ...".
            explained = video_batch.explain_os_error(e)
            if explained:
                error_msg = explained

            # Include a trimmed traceback for debugging. This is safe for local IPC
            # and dramatically reduces time-to-fix when Java surfaces only exit code 1.
            try:
                import traceback as _traceback

                tb = _traceback.format_exc()
                tb_trimmed = tb[-4000:] if tb and len(tb) > 4000 else tb
            except Exception:
                tb = tb_trimmed = None
            # The log keeps where the request failed (RIPPLE shows only the message).
            print(f"ERROR in request {command!r}: {error_type}: {raw_msg}", file=sys.stderr)
            if tb:
                print(tb.rstrip(), file=sys.stderr, flush=True)

            error_response = {
                "status": "error",
                "message": error_msg,
                "error_type": error_type,
            }
            if tb_trimmed:
                error_response["traceback"] = tb_trimmed
            try:
                conn.sendall(json.dumps(error_response).encode('utf-8') + b"\n")
            except:
                pass
        finally:
            conn.close()
        if getattr(self, "_exit_after_reply", False):
            self._exit_now()

    def _exit_now(self):
        """Release the socket and end the process (called after answering "stop")."""
        print("Stop requested: shutting down the tracking server.")
        try:
            self.stop()
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        # accept() in the main thread does not wake up when the socket closes on
        # every OS, so end the process here.
        os._exit(0)
    
    def start_socket_server(self):
        """Start the Unix socket server."""
        self.server_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server_socket.bind(self.socket_path)
        self.server_socket.listen(1)
        self.running = True
        
        print(f"✓ Tracking server listening on: {self.socket_path}")
        print("Ready to accept tracking requests...")
        
        # Handle connections
        while self.running:
            try:
                conn, _ = self.server_socket.accept()
                self._handle_client(conn)
            except Exception as e:
                if self.running:
                    print(f"ERROR handling client: {e}", file=sys.stderr)


    def _flow_cache_mb(self):
        return sum(getattr(e.get("flows_np"), "nbytes", 0) for e in self.flow_cache.values()) / (1024 * 1024)

    def _expected_flow_steps(self, video_path, frame_start, frame_end):
        """Flow steps this video (or clip) has: one fewer than its frames. None when unknown."""
        try:
            if video_batch.has_frame_range(frame_start, frame_end):
                return int(frame_end) - int(frame_start)
            if str(video_path).lower().endswith((".tif", ".tiff")):
                with video_batch.TiffFrameReader(video_path) as reader:
                    return max(0, int(reader.num_frames) - 1)
        except Exception:
            pass
        return None

    def _clear_cache(self, request):
        """Free all cached flow data (for example when another video is opened)."""
        freed = self._flow_cache_mb()
        print(f"🧹 Clearing cache: {freed:.0f} MB flow data")
        self.flow_cache.clear()
        self.video_metadata.clear()
        self._current_video_path = None
        # RIPTIDE's cache holds the old flow, and both it and the Blob-Assisted style
        # keep the old video file open (which also stops its deletion on Windows).
        self._clear_video_accessor_cache()
        self._release_riptide_context()
        gc.collect()
        if HAS_PSUTIL:
            print(f"   System memory: {psutil.virtual_memory().available / (1024**3):.1f} GB available")
        return {"status": "ok", "message": f"Cache cleared ({freed:.0f} MB freed)"}

    def _clear_memory(self, request):
        """Free the flow cache before another flow (or clip) is computed or loaded."""
        freed = self._flow_cache_mb()
        if freed > 0:
            print(f"🧹 Clearing {freed:.0f} MB flow cache (RAM)")
        self.flow_cache.clear()
        self.video_metadata.clear()
        # RIPTIDE's cache holds the flow too; the next flow would not be built on it anyway.
        self._clear_video_accessor_cache()
        self._release_riptide_context()
        gc.collect()
        return {"status": "ok", "message": f"Cleared {freed:.0f} MB flow cache", "flow_cache_freed_mb": freed}

    def _compress_video(self, request):
        """Memory-efficient video compression using OpenCV and tifffile.
        
        This is MUCH faster than ImageJ's frame-by-frame approach while still
        being memory-efficient (processes one frame at a time):
        - Uses tifffile.TiffFile for memory-mapped frame access
        - Uses OpenCV for fast CPU-based resizing (one frame at a time)
        - Preserves original dtype (uint8/uint16)
        - Peak memory: ~2 frames worth instead of entire video
        
        Request parameters:
            input_path: Path to input video (TIFF or AVI)
            output_path: Path to save compressed TIFF
            target_width: Target width in pixels
            target_height: Target height in pixels
            
        Returns:
            status, output_path, original_shape, compressed_shape, elapsed_time
        """
        # Check for cancellation before starting
        self._check_cancelled("Video compression")

        # The GUI's command line calls them --input, --output, --width and --height.
        input_path = request.get("input_path") or request.get("input")
        output_path = request.get("output_path") or request.get("output")
        target_width = request.get("target_width") or request.get("width")
        target_height = request.get("target_height") or request.get("height")
        
        if not input_path or not output_path:
            return {"status": "error", "message": "Missing input_path or output_path"}
        if not target_width or not target_height:
            return {"status": "error", "message": "Missing target_width or target_height"}
        
        print(f"=" * 60)
        print(f"Memory-Efficient Video Compression")
        print(f"=" * 60)
        print(f"Input:  {input_path}")
        print(f"Output: {output_path}")
        print(f"Target: {target_width}x{target_height}")
        
        import cv2
        start_time = _pc()
        
        try:
            video_path_str = str(input_path)
            
            if video_path_str.lower().endswith('.avi'):
                # AVI: Use OpenCV VideoCapture for frame-by-frame access
                return self._compress_avi_frame_by_frame(
                    video_path_str, output_path, target_width, target_height, start_time
                )
            else:
                # TIFF: Use tifffile for frame-by-frame access
                return self._compress_tiff_frame_by_frame(
                    video_path_str, output_path, target_width, target_height, start_time
                )
                
        except OperationCancelledError:
            raise
        except Exception as e:
            print(f"[ERROR] Compression failed: {e}")
            import traceback
            traceback.print_exc()
            return {"status": "error", "message": str(e)}
    
    def _compress_tiff_frame_by_frame(self, input_path, output_path, target_width, target_height, start_time):
        """Compress TIFF frame-by-frame to avoid loading entire video into memory."""
        import cv2
        
        # The frame reader counts frames as the GUI does (ImageJ stores stacks over
        # 4 GB in a single directory) and reads compressed pages.
        with video_batch.TiffFrameReader(input_path) as reader:
            n_frames = reader.num_frames
            if n_frames == 0:
                return {"status": "error", "message": "No frames found in TIFF"}
            
            first = reader.read(0)
            original_shape = first.shape
            original_dtype = first.dtype
            H, W = original_shape[:2]
            
            # Check if it's RGB
            is_rgb = len(original_shape) == 3 and original_shape[-1] in (3, 4)
            
            print(f"  TIFF: {W}x{H} x {n_frames} frames, dtype={original_dtype}, RGB={is_rgb}")
            print(f"  Processing frame-by-frame (memory-efficient mode)")
            
            # Collect all resized frames first (memory-efficient for reasonable sizes)
            # We need to do this because imagej=True requires knowing all frames upfront
            resized_frames = []
            for i in range(n_frames):
                if i % 10 == 0:
                    self._check_cancelled("Video compression")
                # Read single frame
                frame = first if i == 0 else reader.read(i)
                
                # Handle RGB -> grayscale if needed
                if is_rgb or (frame.ndim == 3 and frame.shape[-1] in (3, 4)):
                    frame = np.mean(frame[..., :3], axis=-1).astype(original_dtype)
                
                # Resize with OpenCV
                resized_frame = cv2.resize(frame, (target_width, target_height), 
                                           interpolation=cv2.INTER_LINEAR)
                resized_frames.append(resized_frame)
                
                # Progress update every 50 frames
                if (i + 1) % 50 == 0:
                    elapsed = _pc() - start_time
                    fps = (i + 1) / elapsed
                    print(f"  Resizing frame {i+1}/{n_frames} ({fps:.1f} fps)")
            
            # Stack and save as ImageJ-compatible TIFF
            print(f"  Writing ImageJ-compatible TIFF...")
            self._check_cancelled("Video compression")
            resized_stack = np.stack(resized_frames, axis=0)
            tifffile.imwrite(output_path, resized_stack, imagej=True)
        
        total_time = _pc() - start_time
        print(f"✓ Compression complete in {total_time:.2f}s ({n_frames/total_time:.1f} fps)")
        
        return {
            "status": "ok",
            "output_path": output_path,
            "original_width": W,
            "original_height": H,
            "compressed_width": target_width,
            "compressed_height": target_height,
            "num_frames": n_frames,
            "elapsed_time": total_time
        }
    
    def _compress_avi_frame_by_frame(self, input_path, output_path, target_width, target_height, start_time):
        """Compress AVI frame-by-frame to avoid loading entire video into memory."""
        import cv2
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return {"status": "error", "message": f"Could not open AVI: {input_path}"}
        
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"  AVI: {W}x{H} x {n_frames} frames")
        print(f"  Processing frame-by-frame (memory-efficient mode)")
        
        resized_frames = []
        frames_processed = 0
        
        while True:
            if frames_processed % 10 == 0:
                self._check_cancelled("Video compression")
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to grayscale if needed
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize
            resized_frame = cv2.resize(frame, (target_width, target_height),
                                       interpolation=cv2.INTER_LINEAR)
            resized_frames.append(resized_frame)
            frames_processed += 1
            
            # Progress update every 50 frames
            if frames_processed % 50 == 0:
                elapsed = _pc() - start_time
                fps = frames_processed / elapsed
                print(f"  Resizing frame {frames_processed}/{n_frames} ({fps:.1f} fps)")
        
        cap.release()
        
        # Stack and save as ImageJ-compatible TIFF
        print(f"  Writing ImageJ-compatible TIFF...")
        self._check_cancelled("Video compression")
        resized_stack = np.stack(resized_frames, axis=0)
        tifffile.imwrite(output_path, resized_stack, imagej=True)
        
        total_time = _pc() - start_time
        print(f"✓ Compression complete in {total_time:.2f}s ({frames_processed/total_time:.1f} fps)")
        
        return {
            "status": "ok",
            "output_path": output_path,
            "original_width": W,
            "original_height": H,
            "compressed_width": target_width,
            "compressed_height": target_height,
            "num_frames": frames_processed,
            "elapsed_time": total_time
        }

    
    

    
    
    
    def _open_dis_frames(self, video_path, frame_start, frame_end, target_width, target_height):
        """Open a TIFF or AVI for DIS flow without loading more than needed.

        Returns (get_frame_gray, close, orig_shape, resized_shape, clip_start).
        get_frame_gray(t) takes a video frame number and returns that frame as
        min-max normalized grayscale uint8 at the target size. resized_shape[0]
        is the number of frames in the requested clip.
        """
        path = str(video_path)
        is_avi = path.lower().endswith('.avi')
        avi_clip = is_avi and video_batch.has_frame_range(frame_start, frame_end)
        clip_start = 0 if frame_start is None else max(0, int(frame_start))
        close = lambda: None
        if is_avi:
            if avi_clip:
                print(f"Loading AVI slice {frame_start}-{frame_end} with OpenCV: {path}")
                video, full_t = video_batch.load_avi_range(path, frame_start, frame_end)
            else:
                print(f"Loading AVI: {path}")
                video = video_batch.read_avi(path)
                full_t = video.shape[0]
            H, W = video.shape[1], video.shape[2]
        else:
            # Frame-at-a-time reads, straight from the file for ImageJ stacks
            # (including >4 GB files with a single IFD).
            reader = video_batch.TiffFrameReader(path)
            full_t, H, W = reader.num_frames, reader.height, reader.width
            print(f"Loading TIFF: {full_t} frames, {H}x{W} (frame access: {reader.mode}): {path}")
            close = reader.close

        if avi_clip:
            frames = video.shape[0]  # the loaded array is the clip
        elif frame_end is not None:
            frames = max(2, min(int(frame_end), full_t - 1) - clip_start + 1)
        else:
            frames = full_t
        if target_width and target_height and target_width > 0 and target_height > 0:
            target_H, target_W = target_height, target_width
        else:
            target_H, target_W = H, W

        if is_avi:
            offset = clip_start if avi_clip else 0
            resize = (H, W) != (target_H, target_W)

            def get_frame_gray(t):
                # Same arithmetic as before (float64 channel mean) so AVI flows do not change.
                frame = video[t - offset]
                if frame.ndim == 3:
                    frame = np.mean(frame, axis=-1)
                if resize:
                    frame = cv2.resize(frame.astype(np.float32), (target_W, target_H))
                return cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            get_frame_gray = _gray_frame_getter(reader.read, H, W, target_H, target_W)
        return get_frame_gray, close, (full_t, H, W), (frames, target_H, target_W), clip_start

    def _compute_dis_flow(self, request):
        """Compute optical flow using OpenCV DISOpticalFlow.
        
        This is a fast, CPU-based optical flow method that works well for
        general motion tracking. It uses a coarse-to-fine approach with
        variational refinement.
        
        MEMORY OPTIMIZATION: Flow is computed and stored at (H/DS, W/DS) resolution,
        NOT upscaled to full resolution. This reduces memory by DS^2 factor.
        The flow values are scaled by DS so they represent displacement in original coords.
        
        Request parameters:
            video_path: Path to video file (TIFF or AVI)
            output_path: Optional path to save flow
            force_recompute: Force recomputation even if cached
            target_width: Target width for resizing (optional, from Java UI compression)
            target_height: Target height for resizing (optional, from Java UI compression)
            downsample_factor: Downsampling for DIS computation (default: 2)
                              Flow will be stored at this reduced resolution.
            save_to_disk: Whether to save computed flow to disk (default: True)
        """
        # Check for cancellation before starting
        self._check_cancelled("DIS flow computation")
        
        video_path = request["video_path"]
        force_recompute = request.get("force_recompute", False)
        output_path = request.get("output_path", None)
        target_width = request.get("target_width", None)
        target_height = request.get("target_height", None)
        downsample_factor = request.get("downsample_factor", 2)
        save_to_disk = request.get("save_to_disk", True)  # Default True for backward compatibility
        
        # DEBUG: Log all parameters received
        print(f"\n{'='*60}")
        print(f"[DIS FLOW] Request parameters:")
        print(f"  video_path: {video_path}")
        print(f"  force_recompute: {force_recompute} (type: {type(force_recompute).__name__})")
        print(f"  downsample_factor: {downsample_factor} (type: {type(downsample_factor).__name__})")
        print(f"  output_path: {output_path}")
        print(f"  target_width: {target_width}, target_height: {target_height}")
        print(f"{'='*60}\n")
        
        # Ensure force_recompute is a boolean (handle string values)
        if isinstance(force_recompute, str):
            force_recompute = force_recompute.lower() in ('true', '1', 'yes')
        else:
            force_recompute = bool(force_recompute)
        
        # Ensure downsample_factor is an integer
        if isinstance(downsample_factor, str):
            try:
                downsample_factor = int(downsample_factor)
            except ValueError:
                print(f"  WARNING: Invalid downsample_factor '{downsample_factor}', using 2")
                downsample_factor = 2

        # Allow caller to pass output_path as a directory ("--output-dir")
        output_path = self._normalize_flow_output_path(request, output_path)
        
        # Clear old flow cache if switching to a different video
        self._clear_flow_cache_for_new_video(video_path)
        
        # Validate downsample factor
        downsample_factor = max(1, int(downsample_factor))
        DS = downsample_factor
        
        # Cache key includes downsample factor
        frame_start, frame_end = self._request_frame_range(request)
        cache_key = self._flow_key(
            video_path, extra=f"dis_ds{downsample_factor}",
            frame_start=frame_start, frame_end=frame_end
        )
        print(f"[DIS FLOW] Cache key: {cache_key}")
        print(f"[DIS FLOW] force_recompute (after parsing): {force_recompute}")
        
        # Check in-memory cache first
        cache_entry = self.flow_cache.get(cache_key)
        print(f"[DIS FLOW] Memory cache entry exists: {cache_entry is not None}")
        
        if cache_entry and not force_recompute:
            cached_method = cache_entry.get("metadata", {}).get("method", None)
            print(f"[DIS FLOW] Using MEMORY CACHE (method={cached_method})")
            if cached_method == "dis":
                self._remember_flow(video_path, cache_entry, request=request)
                print(f"Using cached DIS flow from memory for {video_path}")
                flows = cache_entry["flows_np"]
                
                response = {
                    "status": "ok",
                    "message": "DIS optical flow loaded from cache",
                    "shape": list(flows.shape),
                    "method": "dis",
                    "downsample_factor": downsample_factor,
                }
                if video_path in self.video_metadata:
                    metadata = self.video_metadata[video_path]
                    response["metadata"] = {
                        "original_shape": list(metadata['original_shape']) if metadata.get('original_shape') else None,
                        "resized_shape": list(metadata['resized_shape']) if metadata.get('resized_shape') else None,
                        "is_avi": metadata.get('is_avi', False),
                        "method": "dis",
                        "downsample_factor": downsample_factor,
                    }
                return response
        else:
            if force_recompute:
                print(f"[DIS FLOW] Skipping memory cache (force_recompute=True)")
            else:
                print(f"[DIS FLOW] No memory cache entry found")
        
        # Check disk cache
        print(f"[DIS FLOW] Checking disk cache: output_path={output_path}, force_recompute={force_recompute}")
        if output_path and not force_recompute:
            disk_path = self._find_existing_flow_file(
                output_path, 'dis', target_width=target_width, target_height=target_height,
                downsample_factor=downsample_factor,
                frame_start=frame_start, frame_end=frame_end)
            if disk_path and os.path.exists(disk_path):
                print(f"Loading DIS flow from disk cache: {disk_path}")
                try:
                    data = np.load(disk_path, allow_pickle=False)
                    # Memory-efficient loading with automatic float16 compression
                    flows = load_flows_memory_efficient(data['flows'])
                    print(f"  Loaded flow array shape: {flows.shape}, ndim: {flows.ndim}")
                    
                    # Validate flow shape - must be 4D (T-1, H, W, 2)
                    if flows.ndim != 4 or flows.shape[-1] != 2:
                        print(f"  WARNING: Invalid DIS flow shape in {disk_path}, recomputing...")
                        # Don't use this file, proceed to computation
                    else:
                        disk_method = str(data.get('method', 'dis')) if 'method' in data.files else 'dis'
                        if disk_method == 'dis':
                            # CRITICAL: Verify downsample_factor matches before using cached file
                            cached_ds = int(data['downsample_factor']) if 'downsample_factor' in data.files else 2
                            if cached_ds != downsample_factor:
                                print(f"  ⚠ Downsample factor mismatch: cached={cached_ds}, requested={downsample_factor}")
                                print(f"  Recomputing DIS flow with correct downsample factor...")
                                # Don't use this file - fall through to computation
                            elif 'original_shape' in data:
                                metadata = {
                                    'original_shape': tuple(int(x) for x in data['original_shape']),
                                    'resized_shape': tuple(int(x) for x in data['resized_shape']),
                                    'is_avi': bool(data['is_avi']) if 'is_avi' in data.files else False,
                                    'method': 'dis',
                                    'downsample_factor': int(data['downsample_factor']) if 'downsample_factor' in data.files else downsample_factor,
                                }
                                # CRITICAL: Load flow scaling metadata for DIS
                                if 'flow_shape' in data.files:
                                    metadata['flow_shape'] = tuple(int(x) for x in data['flow_shape'])
                                if 'flow_to_input_scale' in data.files:
                                    metadata['flow_to_input_scale'] = float(data['flow_to_input_scale'])
                                    print(f"  Loaded flow_to_input_scale={metadata['flow_to_input_scale']}")
                                else:
                                    # Infer from downsample_factor if not saved explicitly
                                    ds = metadata.get('downsample_factor', 1)
                                    if ds > 1:
                                        metadata['flow_to_input_scale'] = float(ds)
                                        metadata['flow_shape'] = flows.shape[:-1]  # (T-1, H, W)
                                        print(f"  Inferred flow_to_input_scale={ds} from downsample_factor")
                            else:
                                metadata = {'method': 'dis', 'downsample_factor': downsample_factor}
                            
                            self.flow_cache[cache_key] = {
                                "flows_np": flows,
                                "timestamp": _pc(),
                                "metadata": metadata,
                            }
                            self._remember_flow(video_path, self.flow_cache[cache_key], request=request)
                            self.video_metadata[video_path] = metadata
                            print(f"✓ DIS flow loaded from disk ({flows.shape})")
                            
                            return {
                                "status": "ok",
                                "message": "DIS optical flow loaded from cache",
                                "shape": list(flows.shape),
                                "method": "dis",
                                "downsample_factor": metadata.get('downsample_factor', downsample_factor),
                        }
                except Exception as e:
                    print(f"Failed to load DIS flow from disk: {e}")
        
        # Compute DIS flow
        print(f"Computing DIS optical flow for {video_path}")
        print(f"Downsample factor: {downsample_factor}")
        if target_width and target_height:
            print(f"Using target resolution: {target_width}x{target_height}")
        start_time = _pc()
        
        is_avi = str(video_path).lower().endswith('.avi')
        get_frame_gray, close_frames, orig_shape, resized_shape, clip_start = self._open_dis_frames(
            video_path, frame_start, frame_end, target_width, target_height)
        T, H, W = resized_shape

        # Create DIS optical flow object with MEDIUM preset
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

        # Flow is stored at the DOWNSAMPLED resolution (H//DS, W//DS), not upscaled,
        # which needs DS^2 less memory. Values are scaled by DS so they are
        # displacements in input coordinates.
        flow_H = H // DS
        flow_W = W // DS
        num_flow_frames = T - 1

        print(f"DIS flow: {T} frames at {W}x{H}, downsample {DS}x, stored at {flow_W}x{flow_H}")

        # Each pair is written straight into the final (float16 for large clips)
        # array, so peak RAM is the stored size.
        try:
            flows_np = allocate_flow_array(num_flow_frames, flow_H, flow_W,
                                           frame_start=frame_start, frame_end=frame_end)
        except FlowMemoryError as exc:
            close_frames()
            print(f"  ✗ {exc}")
            return {"status": "error", "message": str(exc)}

        try:
            prev_frame = get_frame_gray(clip_start)
            for t in range(num_flow_frames):
                # Allow responsive cancellation during long per-frame loops
                self._check_cancelled("DIS flow computation")
                curr_frame = get_frame_gray(clip_start + t + 1)

                if DS > 1:
                    small1 = cv2.resize(prev_frame, (flow_W, flow_H))
                    small2 = cv2.resize(curr_frame, (flow_W, flow_H))
                else:
                    small1, small2 = prev_frame, curr_frame

                flow_small = _dis_flow(dis, small1, small2)
                if DS > 1:
                    flow_small *= DS
                flows_np[t] = flow_small

                prev_frame = curr_frame

                if (t + 1) % 50 == 0 or t == num_flow_frames - 1:
                    print(f"  DIS flow: {t + 1}/{num_flow_frames} frames processed")
        finally:
            close_frames()

        elapsed = _pc() - start_time
        print(f"✓ DIS flow computed in {elapsed:.2f}s ({flows_np.shape})")
        
        # Update metadata with actual flow resolution
        # This is CRITICAL for tracking to know how to scale coordinates
        metadata = {
            'original_shape': orig_shape,           # Original video dimensions (T, H, W)
            'resized_shape': resized_shape,         # After Java UI compression (T, target_H, target_W)
            'flow_shape': (num_flow_frames, flow_H, flow_W, 2),  # Actual flow array dimensions
            'is_avi': is_avi,
            'method': 'dis',
            'downsample_factor': DS,
            # Scale factor to convert flow coords to input coords: multiply flow coords by this
            'flow_to_input_scale': DS,
        }
        if video_batch.has_frame_range(frame_start, frame_end):
            metadata['frame_start'] = int(frame_start)
            metadata['frame_end'] = int(frame_end)
        self.video_metadata[video_path] = metadata
        
        # Already in its storage dtype (float16 for large flows); wrap without copying.
        flows_np = finish_flow_array(flows_np, "DIS")
        
        # Cache in memory
        self.flow_cache[cache_key] = {
            "flows_np": flows_np,
            "timestamp": _pc(),
            "metadata": metadata,
        }
        self._remember_flow(video_path, self.flow_cache[cache_key], request=request)
        
        response = {
            "status": "ok",
            "message": "DIS optical flow computed",
            "shape": list(flows_np.shape),
            "flow_resolution": f"{flow_W}x{flow_H}",
            "input_resolution": f"{W}x{H}",
            "method": "dis",
            "downsample_factor": DS,
            "memory_gb": f"{flows_np.nbytes / 1e9:.2f}",
            "elapsed_time": f"{elapsed:.2f}s",
        }

        # Store on disk if requested. The flow is in memory now, so a store that
        # fails (a full or failing drive) is reported but does not fail the request.
        if output_path and save_to_disk:
            actual_output_path = self._build_flow_filename(
                output_path, 'dis',
                resized_shape=resized_shape,
                original_shape=orig_shape,
                downsample_factor=DS,
                frame_start=frame_start,
                frame_end=frame_end,
            )
            # Get raw array for saving (handles MemoryEfficientFlowArray)
            flows_to_save = flows_np.get_raw() if hasattr(flows_np, 'get_raw') else flows_np
            not_stored = store_flow(
                actual_output_path,
                flows_to_save,
                original_shape=metadata['original_shape'],
                resized_shape=metadata['resized_shape'],
                flow_shape=metadata['flow_shape'],
                is_avi=is_avi,
                method='dis',
                downsample_factor=DS,
                flow_to_input_scale=DS,
            )
            if not_stored is None:
                print(f"✓ DIS flow saved to {actual_output_path}")
            else:
                response["warning"] = _flow_not_stored_warning(not_stored)
                print(f"⚠ {response['warning']}", file=sys.stderr)

        return response
    
    def _compute_dis_fast_flow(self, request):
        """Compute optical flow using OpenCV DIS with ULTRAFAST preset at full resolution.
        
        This method was selected via benchmarking as the best-performing CPU optical flow
        algorithm across diverse datasets (confined particles, deformable tissue, fast-moving
        sperm). It consistently outperforms the default DIS MEDIUM with DS=2 baseline.
        
        Key differences from standard DIS:
          - Uses PRESET_ULTRAFAST (fewer refinement iterations)
          - Always computes at full resolution (no downsampling)
          - Faster computation, better accuracy on fast-moving objects
        
        Request parameters:
            video_path: Path to video file (TIFF or AVI)
            output_path: Optional path to save flow
            force_recompute: Force recomputation even if cached
            target_width: Target width for resizing (optional, from Java UI compression)
            target_height: Target height for resizing (optional, from Java UI compression)
            save_to_disk: Whether to save computed flow to disk (default: True)
        """
        self._check_cancelled("DIS Ultrafast flow computation")
        
        video_path = request["video_path"]
        force_recompute = request.get("force_recompute", False)
        output_path = request.get("output_path", None)
        target_width = request.get("target_width", None)
        target_height = request.get("target_height", None)
        save_to_disk = request.get("save_to_disk", True)
        
        print(f"\n{'='*60}")
        print(f"[DIS ULTRAFAST] Request parameters:")
        print(f"  video_path: {video_path}")
        print(f"  force_recompute: {force_recompute} (type: {type(force_recompute).__name__})")
        print(f"  output_path: {output_path}")
        print(f"  target_width: {target_width}, target_height: {target_height}")
        print(f"{'='*60}\n")
        
        if isinstance(force_recompute, str):
            force_recompute = force_recompute.lower() in ('true', '1', 'yes')
        else:
            force_recompute = bool(force_recompute)

        output_path = self._normalize_flow_output_path(request, output_path)
        self._clear_flow_cache_for_new_video(video_path)
        
        frame_start, frame_end = self._request_frame_range(request)
        cache_key = self._flow_key(
            video_path, extra="dis_fast",
            frame_start=frame_start, frame_end=frame_end
        )
        print(f"[DIS ULTRAFAST] Cache key: {cache_key}")
        
        # Check in-memory cache
        cache_entry = self.flow_cache.get(cache_key)
        if cache_entry and not force_recompute:
            cached_method = cache_entry.get("metadata", {}).get("method", None)
            if cached_method == "dis_fast":
                self._remember_flow(video_path, cache_entry, request=request)
                print(f"Using cached DIS Ultrafast flow from memory for {video_path}")
                flows = cache_entry["flows_np"]
                response = {
                    "status": "ok",
                    "message": "DIS Ultrafast optical flow loaded from cache",
                    "shape": list(flows.shape),
                    "method": "dis_fast",
                }
                if video_path in self.video_metadata:
                    metadata = self.video_metadata[video_path]
                    response["metadata"] = {
                        "original_shape": list(metadata['original_shape']) if metadata.get('original_shape') else None,
                        "resized_shape": list(metadata['resized_shape']) if metadata.get('resized_shape') else None,
                        "is_avi": metadata.get('is_avi', False),
                        "method": "dis_fast",
                    }
                return response
        
        # Check disk cache
        if output_path and not force_recompute:
            disk_path = self._find_existing_flow_file(
                output_path, 'dis_fast', target_width=target_width, target_height=target_height,
                frame_start=frame_start, frame_end=frame_end)
            if disk_path and os.path.exists(disk_path):
                print(f"Loading DIS Ultrafast flow from disk cache: {disk_path}")
                try:
                    data = np.load(disk_path, allow_pickle=False)
                    flows = load_flows_memory_efficient(data['flows'])
                    if flows.ndim == 4 and flows.shape[-1] == 2:
                        disk_method = str(data.get('method', 'dis_fast')) if 'method' in data.files else 'dis_fast'
                        if disk_method == 'dis_fast' and 'original_shape' in data:
                            metadata = {
                                'original_shape': tuple(int(x) for x in data['original_shape']),
                                'resized_shape': tuple(int(x) for x in data['resized_shape']),
                                'is_avi': bool(data['is_avi']) if 'is_avi' in data.files else False,
                                'method': 'dis_fast',
                                'flow_to_input_scale': 1,
                            }
                            self.flow_cache[cache_key] = {
                                "flows_np": flows,
                                "timestamp": _pc(),
                                "metadata": metadata,
                            }
                            self._remember_flow(video_path, self.flow_cache[cache_key], request=request)
                            self.video_metadata[video_path] = metadata
                            print(f"✓ DIS Ultrafast flow loaded from disk ({flows.shape})")
                            return {
                                "status": "ok",
                                "message": "DIS Ultrafast optical flow loaded from cache",
                                "shape": list(flows.shape),
                                "method": "dis_fast",
                            }
                except Exception as e:
                    print(f"Failed to load DIS Ultrafast flow from disk: {e}")
        
        # Compute DIS Ultrafast flow
        print(f"Computing DIS Ultrafast optical flow for {video_path}")
        if target_width and target_height:
            print(f"Using target resolution: {target_width}x{target_height}")
        start_time = _pc()
        
        is_avi = str(video_path).lower().endswith('.avi')
        get_frame_gray, close_frames, orig_shape, resized_shape, clip_start = self._open_dis_frames(
            video_path, frame_start, frame_end, target_width, target_height)
        T, flow_H, flow_W = resized_shape  # full resolution, no downsampling
        num_flow_frames = T - 1

        # Create DIS Ultrafast optical flow object
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        print(f"DIS Ultrafast flow: {T} frames at {flow_W}x{flow_H} (full resolution)")

        # Write each pair straight into the final array (see allocate_flow_array).
        try:
            flows_np = allocate_flow_array(num_flow_frames, flow_H, flow_W,
                                           frame_start=frame_start, frame_end=frame_end)
        except FlowMemoryError as exc:
            close_frames()
            print(f"  ✗ {exc}")
            return {"status": "error", "message": str(exc)}

        try:
            prev_frame = get_frame_gray(clip_start)
            for t in range(num_flow_frames):
                self._check_cancelled("DIS Ultrafast flow computation")
                curr_frame = get_frame_gray(clip_start + t + 1)
                flows_np[t] = _dis_flow(dis, prev_frame, curr_frame)
                prev_frame = curr_frame
                if (t + 1) % 50 == 0 or t == num_flow_frames - 1:
                    print(f"  DIS Ultrafast: {t + 1}/{num_flow_frames} frames processed")
        finally:
            close_frames()

        elapsed = _pc() - start_time
        print(f"✓ DIS Ultrafast flow computed in {elapsed:.2f}s")
        
        metadata = {
            'original_shape': orig_shape,
            'resized_shape': resized_shape,
            'flow_shape': (num_flow_frames, flow_H, flow_W, 2),
            'is_avi': is_avi,
            'method': 'dis_fast',
            'flow_to_input_scale': 1,
        }
        self.video_metadata[video_path] = metadata
        
        flows_np = finish_flow_array(flows_np, "DIS Ultrafast")
        
        self.flow_cache[cache_key] = {
            "flows_np": flows_np,
            "timestamp": _pc(),
            "metadata": metadata,
        }
        self._remember_flow(video_path, self.flow_cache[cache_key], request=request)
        
        response = {
            "status": "ok",
            "message": "DIS Ultrafast optical flow computed",
            "shape": list(flows_np.shape),
            "flow_resolution": f"{flow_W}x{flow_H}",
            "input_resolution": f"{flow_W}x{flow_H}",
            "method": "dis_fast",
            "memory_gb": f"{flows_np.nbytes / 1e9:.2f}",
            "elapsed_time": f"{elapsed:.2f}s",
        }

        # As for DIS: a store that fails is reported, and the flow in memory is used.
        if output_path and save_to_disk:
            actual_output_path = self._build_flow_filename(
                output_path, 'dis_fast',
                resized_shape=resized_shape,
                original_shape=orig_shape,
                frame_start=frame_start,
                frame_end=frame_end,
            )
            flows_to_save = flows_np.get_raw() if hasattr(flows_np, 'get_raw') else flows_np
            not_stored = store_flow(
                actual_output_path,
                flows_to_save,
                original_shape=metadata['original_shape'],
                resized_shape=metadata['resized_shape'],
                flow_shape=metadata['flow_shape'],
                is_avi=is_avi,
                method='dis_fast',
                flow_to_input_scale=1,
            )
            if not_stored is None:
                print(f"✓ DIS Ultrafast flow saved to {actual_output_path}")
            else:
                response["warning"] = _flow_not_stored_warning(not_stored)
                print(f"⚠ {response['warning']}", file=sys.stderr)

        return response
    
    def _propagate_with_flows(self, flows, seed_x, seed_y, seed_frame=0, flow_scale=1, input_dims=None):
        """Propagate track bidirectionally from seed point at seed_frame.
        
        Args:
            flows: (T-1, H, W, 2) optical flow array, flow[t] is t -> t+1
                   For DIS with downsample, H and W are the reduced dimensions.
            seed_x: X coordinate of seed point (in input/display coordinates)
            seed_y: Y coordinate of seed point (in input/display coordinates)
            seed_frame: Frame index where seed is placed (0-indexed)
            flow_scale: Scale factor for converting input coords to flow coords.
                        For DIS with DS=2, flow_scale=2 means flow is at half resolution.
                        Input coords / flow_scale = flow coords for lookup.
            input_dims: (H, W) of the input/display coordinate space.
                        If None, uses flow dimensions * flow_scale.
            
        Returns:
            track: (T, 2) int32 array of (x, y) positions in INPUT coordinates
        """
        Tm1, flow_H, flow_W, _ = flows.shape
        T = Tm1 + 1  # flows is (T-1, H, W, 2)
        
        # Determine input dimensions (the coordinate space for output)
        if input_dims is not None:
            input_H, input_W = input_dims
        else:
            input_H = flow_H * flow_scale
            input_W = flow_W * flow_scale
        
        # Validate seed_frame
        seed_frame = int(np.clip(seed_frame, 0, T - 1))
        
        track = np.zeros((T, 2), dtype=np.int32)
        
        # Place seed point (in input coordinates)
        x_i = int(np.clip(round(seed_x), 0, input_W - 1))
        y_i = int(np.clip(round(seed_y), 0, input_H - 1))
        track[seed_frame] = (x_i, y_i)
        
        # Forward propagation: seed_frame -> T-1
        # Position is tracked in INPUT coordinates
        pos = np.array([seed_x, seed_y], dtype=np.float32)
        for t in range(seed_frame, T):
            self._check_cancelled("Track propagation")
            # Record position in input coordinates
            x_i = int(np.clip(round(pos[0]), 0, input_W - 1))
            y_i = int(np.clip(round(pos[1]), 0, input_H - 1))
            track[t] = (x_i, y_i)
            
            if t < T - 1:
                # Convert input coords to flow coords for lookup
                flow_x = int(np.clip(round(pos[0] / flow_scale), 0, flow_W - 1))
                flow_y = int(np.clip(round(pos[1] / flow_scale), 0, flow_H - 1))
                
                # Flow values are already scaled to input coordinates
                dx, dy = flows[t, flow_y, flow_x]
                pos[0] += float(dx)
                pos[1] += float(dy)
        
        # Backward propagation: seed_frame -> 0
        # Use iterative flow inversion: flows[t] maps FROM frame t TO frame t+1
        # To go backward, we need to find pos_t where pos_t + flow[t](pos_t) = pos_{t+1}
        if seed_frame > 0:
            pos = np.array([seed_x, seed_y], dtype=np.float32)
            for t in range(seed_frame - 1, -1, -1):
                self._check_cancelled("Track propagation")
                # Iterative refinement to invert the flow field
                x_est = pos[0]
                y_est = pos[1]
                
                for iteration in range(3):  # 3 iterations usually sufficient
                    # Keep cancellation responsive even in tight inner loops
                    if iteration == 0:
                        self._check_cancelled("Track propagation")
                    # Look up flow at estimated position in frame t
                    flow_x = int(np.clip(round(x_est / flow_scale), 0, flow_W - 1))
                    flow_y = int(np.clip(round(y_est / flow_scale), 0, flow_H - 1))
                    dx, dy = flows[t, flow_y, flow_x]
                    
                    # Update estimate: pos_t = pos_{t+1} - flow[t](pos_t_estimate)
                    x_est = pos[0] - float(dx)
                    y_est = pos[1] - float(dy)
                
                # Update position
                pos[0] = x_est
                pos[1] = y_est
                
                # Record position in input coordinates
                x_i = int(np.clip(round(pos[0]), 0, input_W - 1))
                y_i = int(np.clip(round(pos[1]), 0, input_H - 1))
                track[t] = (x_i, y_i)
        
        return track

    def _propagate_with_flows_blob(self, flows, video_frames, seed_x, seed_y, seed_frame=0, 
                                    flow_scale=1, input_dims=None, search_radius=15, blob_radius=5.0):
        """Propagate track bidirectionally using optical flow + blob detection refinement.
        
        This method combines optical flow prediction with blob detection for more accurate
        tracking, similar to the AutoTrack function in jellyfish_tracker7_1.py.
        
        Args:
            flows: (T-1, H, W, 2) optical flow array, flow[t] is t -> t+1
            video_frames: (T, H, W) or (T, H, W, 3) video frames for blob detection
            seed_x: X coordinate of seed point (in input/display coordinates)
            seed_y: Y coordinate of seed point (in input/display coordinates)
            seed_frame: Frame index where seed is placed (0-indexed)
            flow_scale: Scale factor for converting input coords to flow coords.
            input_dims: (H, W) of the input/display coordinate space.
            search_radius: Radius around flow-predicted position to search for blobs
            blob_radius: Expected radius of blob for detection (in pixels)
            
        Returns:
            track: (T, 2) int32 array of (x, y) positions in INPUT coordinates
        """
        if not HAS_SKIMAGE:
            print("WARNING: skimage not available, falling back to pure flow propagation")
            return self._propagate_with_flows(flows, seed_x, seed_y, seed_frame, flow_scale, input_dims)
        
        Tm1, flow_H, flow_W, _ = flows.shape
        T = Tm1 + 1
        
        # Determine input dimensions
        if input_dims is not None:
            input_H, input_W = input_dims
        else:
            input_H = flow_H * flow_scale
            input_W = flow_W * flow_scale
        
        # Validate seed_frame
        seed_frame = int(np.clip(seed_frame, 0, T - 1))
        
        # Use video frames directly - convert to grayscale/float32 per-patch for efficiency
        # (Avoids copying entire video array which can be 10+ GB)
        frames = video_frames
        is_rgb = (video_frames.ndim == 4)
        
        # Ensure frames match expected dimensions
        if is_rgb:
            _, frame_H, frame_W, _ = frames.shape
        else:
            _, frame_H, frame_W = frames.shape
        
        # Blob detection parameters (similar to jellyfish_tracker)
        sigma_center = blob_radius / np.sqrt(2.0)
        min_sigma = max(0.5, sigma_center * 0.7)
        max_sigma = sigma_center * 1.3
        
        track = np.zeros((T, 2), dtype=np.int32)
        
        # Place seed point
        x_i = int(np.clip(round(seed_x), 0, input_W - 1))
        y_i = int(np.clip(round(seed_y), 0, input_H - 1))
        track[seed_frame] = (x_i, y_i)
        
        def find_blob_position(t_next, x_pred, y_pred):
            """Search for blob near predicted position."""
            r = int(search_radius)
            y_min = max(0, int(y_pred) - r)
            y_max = min(frame_H, int(y_pred) + r + 1)
            x_min = max(0, int(x_pred) - r)
            x_max = min(frame_W, int(x_pred) + r + 1)
            
            # Extract patch and convert to grayscale float32 (efficient per-patch conversion)
            if is_rgb:
                patch_raw = frames[t_next, y_min:y_max, x_min:x_max, :3]
                patch = np.mean(patch_raw, axis=-1).astype(np.float32)
            else:
                patch = frames[t_next, y_min:y_max, x_min:x_max].astype(np.float32)
            
            if patch.size == 0:
                return x_pred, y_pred
            
            # Normalize patch for blob detection
            pmin, pmax = float(patch.min()), float(patch.max())
            patch_norm = (patch - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(patch)
            
            chosen = None
            y_local = y_pred - y_min
            x_local = x_pred - x_min
            
            # Try blob_log detection first
            try:
                blobs = blob_log(
                    patch_norm,
                    min_sigma=min_sigma,
                    max_sigma=max_sigma,
                    num_sigma=5,
                    threshold=0.02,
                )
                
                if len(blobs) > 0:
                    # Find closest blob to predicted position
                    dists = [np.hypot(by - y_local, bx - x_local) for (by, bx, _) in blobs]
                    by, bx, _ = blobs[int(np.argmin(dists))]
                    chosen = (y_min + by, x_min + bx)
            except Exception as e:
                print(f"  blob_log error: {e}")
            
            # Fallback to region-based detection if no blob found
            if chosen is None:
                try:
                    thresh = np.percentile(patch_norm, 70)
                    mask = patch_norm > thresh
                    if mask.any():
                        labels = measure.label(mask)
                        regions = measure.regionprops(labels)
                        candidates = []
                        for reg in regions:
                            eqr = reg.equivalent_diameter / 2
                            if abs(eqr - blob_radius) <= blob_radius * 0.5:
                                cy, cx = reg.centroid
                                candidates.append((np.hypot(cy - y_local, cx - x_local), cy, cx))
                        if candidates:
                            _, cy, cx = min(candidates)
                            chosen = (y_min + cy, x_min + cx)
                except Exception as e:
                    print(f"  region detection error: {e}")
            
            if chosen is not None:
                return chosen[1], chosen[0]  # Return (x, y)
            else:
                return x_pred, y_pred
        
        # Forward propagation: seed_frame -> T-1
        pos = np.array([seed_x, seed_y], dtype=np.float32)
        for t in range(seed_frame, T):
            # Record position
            x_i = int(np.clip(round(pos[0]), 0, input_W - 1))
            y_i = int(np.clip(round(pos[1]), 0, input_H - 1))
            track[t] = (x_i, y_i)
            
            if t < T - 1:
                # Get flow prediction
                flow_x = int(np.clip(round(pos[0] / flow_scale), 0, flow_W - 1))
                flow_y = int(np.clip(round(pos[1] / flow_scale), 0, flow_H - 1))
                dx, dy = flows[t, flow_y, flow_x]
                
                # Flow-predicted position
                x_pred = np.clip(pos[0] + float(dx), 0, input_W - 1)
                y_pred = np.clip(pos[1] + float(dy), 0, input_H - 1)
                
                # Refine with blob detection
                x_refined, y_refined = find_blob_position(t + 1, x_pred, y_pred)
                pos[0] = float(x_refined)
                pos[1] = float(y_refined)
        
        # Backward propagation: seed_frame -> 0
        # Note: flows[t] gives displacement from frame t to t+1
        # To go backward (from t+1 to t), we need to invert the flow field
        # This is an iterative process since flow[t] is defined on frame t's grid
        if seed_frame > 0:
            pos = np.array([seed_x, seed_y], dtype=np.float32)
            for t in range(seed_frame - 1, -1, -1):
                # We're at position pos in frame t+1, want to find position in frame t
                # flows[t] maps FROM frame t TO frame t+1: pos_t + flow[t] = pos_{t+1}
                # So: pos_t = pos_{t+1} - flow[t](pos_t)  <- this requires knowing pos_t!
                
                # Iterative refinement to solve for pos_t:
                # Start with initial guess: pos_t ≈ pos_{t+1}
                x_est = pos[0]
                y_est = pos[1]
                
                for iteration in range(3):  # 3 iterations usually sufficient
                    # Look up flow at estimated position in frame t
                    flow_x = int(np.clip(round(x_est / flow_scale), 0, flow_W - 1))
                    flow_y = int(np.clip(round(y_est / flow_scale), 0, flow_H - 1))
                    dx, dy = flows[t, flow_y, flow_x]
                    
                    # Update estimate: pos_t = pos_{t+1} - flow[t](pos_t_estimate)
                    x_est = np.clip(pos[0] - float(dx), 0, input_W - 1)
                    y_est = np.clip(pos[1] - float(dy), 0, input_H - 1)
                
                # Use the refined estimate as flow-predicted position
                x_pred = x_est
                y_pred = y_est
                
                # Refine with blob detection in frame t
                x_refined, y_refined = find_blob_position(t, x_pred, y_pred)
                pos[0] = float(x_refined)
                pos[1] = float(y_refined)
                
                # Record position
                x_i = int(np.clip(round(pos[0]), 0, input_W - 1))
                y_i = int(np.clip(round(pos[1]), 0, input_H - 1))
                track[t] = (x_i, y_i)
        
        return track

    def _propagate_with_flows_blob_memmap(self, flows, video_accessor, seed_x, seed_y, seed_frame=0, 
                                           flow_scale=1, input_dims=None, search_radius=15, blob_radius=5.0):
        """Propagate track using optical flow + blob detection with memory-mapped video access.
        
        This version uses MemoryMappedVideoAccessor to read only the small patches needed,
        avoiding loading the entire video into RAM. RAM usage is minimal (~few MB) regardless
        of video size.
        
        Args:
            flows: (T-1, H, W, 2) optical flow array
            video_accessor: MemoryMappedVideoAccessor instance
            seed_x, seed_y: Seed point coordinates
            seed_frame: Frame index where seed is placed (0-indexed)
            flow_scale: Scale factor for flow coordinates
            input_dims: (H, W) of input coordinate space
            search_radius: Search radius for blob detection
            blob_radius: Expected blob radius
            
        Returns:
            track: (T, 2) int32 array of (x, y) positions
        """
        if not HAS_SKIMAGE:
            print("WARNING: skimage not available, falling back to pure flow propagation")
            return self._propagate_with_flows(flows, seed_x, seed_y, seed_frame, flow_scale, input_dims)
        
        Tm1, flow_H, flow_W, _ = flows.shape
        T = Tm1 + 1
        
        # Determine input dimensions
        if input_dims is not None:
            input_H, input_W = input_dims
        else:
            input_H = flow_H * flow_scale
            input_W = flow_W * flow_scale
        
        # Get frame dimensions from video accessor
        frame_H, frame_W = video_accessor.shape[1], video_accessor.shape[2]
        
        # Validate seed_frame
        seed_frame = int(np.clip(seed_frame, 0, T - 1))
        
        # Blob detection parameters
        sigma_center = blob_radius / np.sqrt(2.0)
        min_sigma = max(0.5, sigma_center * 0.7)
        max_sigma = sigma_center * 1.3
        
        track = np.zeros((T, 2), dtype=np.int32)
        
        # Place seed point
        x_i = int(np.clip(round(seed_x), 0, input_W - 1))
        y_i = int(np.clip(round(seed_y), 0, input_H - 1))
        track[seed_frame] = (x_i, y_i)
        
        def find_blob_position(t_next, x_pred, y_pred):
            """Search for blob near predicted position using memory-mapped access."""
            self._check_cancelled("Track propagation")
            r = int(search_radius)
            y_min = max(0, int(y_pred) - r)
            y_max = min(frame_H, int(y_pred) + r + 1)
            x_min = max(0, int(x_pred) - r)
            x_max = min(frame_W, int(x_pred) + r + 1)
            
            # Get patch using memory-mapped accessor (reads from disk, not RAM)
            patch = video_accessor.get_patch(t_next, y_min, y_max, x_min, x_max)
            
            if patch.size == 0:
                return x_pred, y_pred
            
            # Normalize patch for blob detection
            pmin, pmax = float(patch.min()), float(patch.max())
            patch_norm = (patch - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(patch)
            
            chosen = None
            y_local = y_pred - y_min
            x_local = x_pred - x_min
            
            # Try blob_log detection first
            try:
                blobs = blob_log(
                    patch_norm,
                    min_sigma=min_sigma,
                    max_sigma=max_sigma,
                    num_sigma=5,
                    threshold=0.02,
                )
                
                if len(blobs) > 0:
                    dists = [np.hypot(by - y_local, bx - x_local) for (by, bx, _) in blobs]
                    by, bx, _ = blobs[int(np.argmin(dists))]
                    chosen = (y_min + by, x_min + bx)
            except Exception as e:
                print(f"  blob_log error: {e}")
            
            # Fallback to region-based detection if no blob found
            if chosen is None:
                try:
                    thresh = np.percentile(patch_norm, 70)
                    mask = patch_norm > thresh
                    if mask.any():
                        labels = measure.label(mask)
                        regions = measure.regionprops(labels)
                        candidates = []
                        for reg in regions:
                            eqr = reg.equivalent_diameter / 2
                            if abs(eqr - blob_radius) <= blob_radius * 0.5:
                                cy, cx = reg.centroid
                                candidates.append((np.hypot(cy - y_local, cx - x_local), cy, cx))
                        if candidates:
                            _, cy, cx = min(candidates)
                            chosen = (y_min + cy, x_min + cx)
                except Exception as e:
                    print(f"  region detection error: {e}")
            
            if chosen is not None:
                return chosen[1], chosen[0]  # Return (x, y)
            else:
                return x_pred, y_pred
        
        # Forward propagation: seed_frame -> T-1
        pos = np.array([seed_x, seed_y], dtype=np.float32)
        for t in range(seed_frame, T):
            x_i = int(np.clip(round(pos[0]), 0, input_W - 1))
            y_i = int(np.clip(round(pos[1]), 0, input_H - 1))
            track[t] = (x_i, y_i)
            
            if t < T - 1:
                flow_x = int(np.clip(round(pos[0] / flow_scale), 0, flow_W - 1))
                flow_y = int(np.clip(round(pos[1] / flow_scale), 0, flow_H - 1))
                dx, dy = flows[t, flow_y, flow_x]
                
                x_pred = np.clip(pos[0] + float(dx), 0, input_W - 1)
                y_pred = np.clip(pos[1] + float(dy), 0, input_H - 1)
                
                x_refined, y_refined = find_blob_position(t + 1, x_pred, y_pred)
                pos[0] = float(x_refined)
                pos[1] = float(y_refined)
        
        # Backward propagation: seed_frame -> 0
        if seed_frame > 0:
            pos = np.array([seed_x, seed_y], dtype=np.float32)
            for t in range(seed_frame - 1, -1, -1):
                # Iterative flow inversion
                x_est = pos[0]
                y_est = pos[1]
                
                for iteration in range(3):
                    flow_x = int(np.clip(round(x_est / flow_scale), 0, flow_W - 1))
                    flow_y = int(np.clip(round(y_est / flow_scale), 0, flow_H - 1))
                    dx, dy = flows[t, flow_y, flow_x]
                    
                    x_est = np.clip(pos[0] - float(dx), 0, input_W - 1)
                    y_est = np.clip(pos[1] - float(dy), 0, input_H - 1)
                
                x_pred = x_est
                y_pred = y_est
                
                x_refined, y_refined = find_blob_position(t, x_pred, y_pred)
                pos[0] = float(x_refined)
                pos[1] = float(y_refined)
                
                x_i = int(np.clip(round(pos[0]), 0, input_W - 1))
                y_i = int(np.clip(round(pos[1]), 0, input_H - 1))
                track[t] = (x_i, y_i)
        
        return track

    def _propagate_track(self, request):
        """Propagate track bidirectionally from seed point.
        
        The correction style decides how (see _correction_style):
        1. RIPTIDE (default): one pattern-locked chain in each direction from the seed
        2. Full-Blend or Blob-Assisted: pure optical flow, or, with use_blob_detection,
           flow combined with blob detection for refined tracking
        """
        # Check for cancellation before starting
        self._check_cancelled("Track propagation")
        correction_method = _correction_style(request)
        
        video_path = request["video_path"]
        seed_x = request["seed_x"]
        seed_y = request["seed_y"]
        seed_frame = request.get("seed_frame", 0)  # 0-indexed frame where seed is placed
        output_path = request.get("output_path")
        video_name = request.get("video_name")  # Optional video name override
        
        # If output_path is a directory, construct the full file path
        if output_path and os.path.isdir(output_path):
            if video_name:
                base_name = video_name
            else:
                base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(output_path, f"{base_name}_annotations.json")
        
        # Blob detection parameters (new feature)
        use_blob_detection = request.get("use_blob_detection", False)
        blob_search_radius = _normalize_blob_search_radius(request.get("blob_search_radius", 15))
        blob_radius = request.get("blob_radius", 5.0)
        cache_video = request.get("cache_video", False)  # Whether to cache video in memory
        
        # Get or compute flows
        frame_start, frame_end = self._request_frame_range(request)
        entry = self._flow_entry_for(request)

        flows = entry["flows_np"]
        metadata = entry.get("metadata", {})
        if frame_start is None:
            frame_start = metadata.get("frame_start")
            frame_end = metadata.get("frame_end")
        seed_frame = video_batch.validated_local_frame(
            seed_frame, frame_start, flows.shape[0] + 1, "Seed")
        
        # Get flow scale for DIS (flow stored at reduced resolution)
        flow_scale = metadata.get("flow_to_input_scale", 1)
        method = metadata.get("method", "dis")
        
        # Get input dimensions from metadata
        resized_shape = metadata.get("resized_shape")
        input_dims = None
        if resized_shape and len(resized_shape) >= 3:
            input_dims = (resized_shape[1], resized_shape[2])  # (H, W)
        
        print(f"Propagating track from ({seed_x}, {seed_y}) at frame {seed_frame}")
        print(f"  Method: {method}, flow_scale: {flow_scale}")
        print(f"  Blob detection: {use_blob_detection}")
        if use_blob_detection:
            print(f"  Blob params: search_radius={blob_search_radius}, blob_radius={blob_radius}")
        if input_dims:
            print(f"  Input dims: {input_dims[1]}x{input_dims[0]}")

        suggested_frame = None
        if correction_method == "riptide":
            # RIPTIDE from a single click: one pattern-locked chain in each direction.
            if input_dims:
                input_H, input_W = input_dims
            else:
                input_H, input_W = flows.shape[1] * flow_scale, flows.shape[2] * flow_scale
            print("  Propagation method: RIPTIDE", file=sys.stderr)
            t_start = time.time()
            builder = self._riptide_builder(
                video_path, flows, flow_scale, input_H, input_W,
                frame_start, frame_end, lambda: self._check_cancelled("Track propagation"))
            track = builder.build_track([(seed_frame, float(seed_x), float(seed_y))],
                                        suggest_range=_suggest_range(request, frame_start))
            if builder.last_suggestion is not None:
                suggested_frame = video_batch.to_global_frame(builder.last_suggestion, frame_start)
            print(f"  ✓ RIPTIDE propagation completed in {time.time() - t_start:.2f}s", file=sys.stderr)
        elif use_blob_detection or correction_method == "blob_assisted":
            # The Blob-Assisted style snaps from the first click on, also when the
            # separate "blob snapping for rough tracks" box is not ticked.
            # Use cached video accessor for blob detection (if caching enabled)
            # This avoids expensive re-initialization for AVI and mixed-memmappable TIFFs
            target_width = resized_shape[2] if resized_shape and len(resized_shape) >= 3 else None
            target_height = resized_shape[1] if resized_shape and len(resized_shape) >= 3 else None
            
            video_accessor = self._get_or_create_video_accessor(
                video_path, target_width, target_height, use_cache=cache_video,
                frame_start=frame_start, frame_end=frame_end)
            
            try:
                t_start = time.time()
                track = self._propagate_with_flows_blob_memmap(
                    flows, video_accessor, seed_x, seed_y,
                    seed_frame=seed_frame,
                    flow_scale=flow_scale,
                    input_dims=input_dims,
                    search_radius=blob_search_radius,
                    blob_radius=blob_radius
                )
                t_elapsed = time.time() - t_start
                print(f"  ✓ Blob propagation completed in {t_elapsed:.2f}s ({t_elapsed/len(track)*1000:.1f} ms/frame)")
            finally:
                if not cache_video:
                    video_accessor.close()
        else:
            track = self._propagate_with_flows(
                flows, seed_x, seed_y, 
                seed_frame=seed_frame,
                flow_scale=flow_scale,
                input_dims=input_dims
            )


        # Export to JSON with resolution metadata
        self._export_track_json(
            track, output_path, "Track1_Propagated", video_path, frame_start=frame_start
        )
        
        response = {
            "status": "ok",
            "message": "Track propagated",
            "output_path": output_path,
        }
        if suggested_frame is not None:
            response["suggested_frame"] = suggested_frame
        return response
    
    def _optimize_track(self, request):
        """Optimize track with anchors.
        
        Correction methods: "riptide" (default; pattern-locked chains from every
        anchor, spliced where they agree), "full_blend" (flow from each anchor,
        blended) and "blob_assisted" (also snaps to bright spots).
        """
        # Check for cancellation before starting
        self._check_cancelled("Track optimization")
        
        video_path = request["video_path"]
        anchors_json = request["anchors"]
        output_path = request.get("output_path")
        video_name = request.get("video_name")  # Optional video name override
        
        # If output_path is a directory, construct the full file path
        if output_path and os.path.isdir(output_path):
            if video_name:
                base_name = video_name
            else:
                base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(output_path, f"{base_name}_annotations.json")
        
        
        # Correction method: "riptide" (default), "full_blend" or "blob_assisted"
        correction_method = _correction_style(request)
        
        
        # Blob detection parameters (only used for blob_assisted mode)
        blob_search_radius = _normalize_blob_search_radius(request.get("blob_search_radius", 15))
        blob_radius = request.get("blob_radius", 5.0)
        cache_video = request.get("cache_video", False)  # Whether to cache video in memory
        
        
        # Get or compute flows
        frame_start, frame_end = self._request_frame_range(request)
        entry = self._flow_entry_for(request)

        flows = entry["flows_np"]
        metadata = entry.get("metadata", {})
        if frame_start is None:
            frame_start = metadata.get("frame_start")
            frame_end = metadata.get("frame_end")
        
        # Get flow dimensions
        Tm1, flow_H, flow_W, _ = flows.shape
        T = Tm1 + 1  # flows is (T-1, H, W, 2)
        
        # Get flow scaling for DIS
        flow_scale = metadata.get("flow_to_input_scale", 1)
        method = metadata.get("method", "dis")
        
        # Get input dimensions from metadata
        resized_shape = metadata.get("resized_shape")
        if resized_shape and len(resized_shape) >= 3:
            input_H, input_W = resized_shape[1], resized_shape[2]
        else:
            # Fallback: assume flow is at full resolution
            input_H, input_W = flow_H * flow_scale, flow_W * flow_scale
        
        print(f"Track optimization: method={method}, flow_scale={flow_scale}", file=sys.stderr)
        print(f"  Flow dims: {flow_W}x{flow_H}, Input dims: {input_W}x{input_H}", file=sys.stderr)
        print(f"  Correction method: {correction_method}", file=sys.stderr)
        
        # Parse anchors (expecting list of {"frame": int, "x": int, "y": int})
        anchors = video_batch.validated_local_anchors(anchors_json, frame_start, T)
        first_frame = anchors[0][0]
        last_frame = anchors[-1][0]
        
        # Build optimized track
        start_time = _pc()
        suggested_frame = None  # RIPTIDE: the frame worth checking next
        
        cancel_check = lambda: self._check_cancelled("Track optimization")

        if correction_method == "blob_assisted":
            # Blob-assisted correction: combines flow with blob detection
            print(f"Optimizing track with {len(anchors)} anchor points (blob-assisted)", file=sys.stderr)
            print(f"  Anchor range: frame {first_frame} to frame {last_frame}", file=sys.stderr)
            print(f"  Blob params: search_radius={blob_search_radius}, blob_radius={blob_radius}", file=sys.stderr)
            
            # Use cached video accessor for blob detection (if caching enabled)
            target_width = input_W
            target_height = input_H
            video_accessor = self._get_or_create_video_accessor(
                video_path, target_width, target_height, use_cache=cache_video,
                frame_start=frame_start, frame_end=frame_end)
            
            try:
                # Determine if RGB
                is_rgb = video_accessor.ndim == 4 if hasattr(video_accessor, 'ndim') else video_path.lower().endswith('.avi')

                builder = FlowBlendBlobTrackBuilder(
                    T, input_H, input_W, flows, video_accessor,
                    flow_scale=flow_scale,
                    input_dims=(input_H, input_W),
                    search_radius=blob_search_radius,
                    blob_radius=blob_radius,
                    is_rgb=is_rgb,
                    frame_shape=(input_H, input_W),
                    cancel_check=cancel_check,
                )
                track = builder.build_track(anchors)
                stats = builder.get_cache_stats()
            finally:
                if not cache_video:
                    video_accessor.close()
        elif correction_method == "riptide":
            # RIPTIDE: pattern-locked chains from every click, spliced where they agree
            print(f"Optimizing track with {len(anchors)} anchor points (RIPTIDE)", file=sys.stderr)
            print(f"  Anchor range: frame {first_frame} to frame {last_frame}", file=sys.stderr)
            builder = self._riptide_builder(
                video_path, flows, flow_scale, input_H, input_W, frame_start, frame_end, cancel_check)
            track = builder.build_track(anchors, suggest_range=_suggest_range(request, frame_start))
            stats = builder.get_cache_stats()
            if builder.last_suggestion is not None:
                suggested_frame = video_batch.to_global_frame(builder.last_suggestion, frame_start)
        else:
            # Flow-based segment blending (supports DIS flow scaling)
            print(f"Optimizing track with {len(anchors)} anchor points (flow blend)", file=sys.stderr)
            print(f"  Anchor range: frame {first_frame} to frame {last_frame}", file=sys.stderr)
            
            builder = FlowBlendTrackBuilder(
                T, input_H, input_W, flows,
                flow_scale=flow_scale,
                input_dims=(input_H, input_W),
                cancel_check=cancel_check,
            )
            track = builder.build_track(anchors)
            stats = builder.get_cache_stats()
        
        elapsed = _pc() - start_time
        
        print(f"✓ Track optimized in {elapsed:.3f}s", file=sys.stderr)
        if 'segments_cached' in stats:
            print(
                f"  Cache: {stats['segments_cached']} segments, {stats.get('cache_hit_rate', 0):.1%} hit rate",
                file=sys.stderr,
            )
        
        # Export to JSON with resolution metadata
        self._export_track_json(
            track, output_path, "Track1_Optimized", video_path, frame_start=frame_start
        )
        
        response = {
            "status": "ok",
            "message": "Track optimized with anchors",
            "output_path": output_path,
            "elapsed_time": f"{elapsed:.3f}s",
            "cache_stats": stats,
            "correction_method": correction_method,
        }
        if suggested_frame is not None:
            response["suggested_frame"] = suggested_frame
        return response

    def _optimize_tracks(self, request):
        """Optimize multiple tracks in a single pass, with one builder for the whole clip."""
        # Check for cancellation before starting
        self._check_cancelled("Track optimization")

        cancel_check = lambda: self._check_cancelled("Track optimization")
        
        video_path = request["video_path"]
        tracks_spec = request.get("tracks", [])
        output_path = request.get("output_path")
        video_name = request.get("video_name")  # Optional video name override
        
        # If output_path is a directory, construct the full file path
        if output_path and os.path.isdir(output_path):
            if video_name:
                base_name = video_name
            else:
                base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(output_path, f"{base_name}_annotations.json")
        
        # Correction method: "riptide" (default), "full_blend" or "blob_assisted"
        correction_method = _correction_style(request)
        blob_search_radius = _normalize_blob_search_radius(request.get("blob_search_radius", 15))
        blob_radius = request.get("blob_radius", 5.0)
        cache_video = request.get("cache_video", False)  # Whether to cache video in memory
        

        if not tracks_spec:
            raise ValueError("No tracks provided for batch optimization")

        frame_start, frame_end = self._request_frame_range(request)
        entry = self._flow_entry_for(request)

        flows = entry["flows_np"]
        metadata = entry.get("metadata", {})
        if frame_start is None:
            frame_start = metadata.get("frame_start")
            frame_end = metadata.get("frame_end")
        
        # Get flow dimensions
        Tm1, flow_H, flow_W, _ = flows.shape
        T = Tm1 + 1
        
        # Get flow scaling for DIS
        flow_scale = metadata.get("flow_to_input_scale", 1)
        method = metadata.get("method", "dis")
        
        # Get input dimensions from metadata
        resized_shape = metadata.get("resized_shape")
        if resized_shape and len(resized_shape) >= 3:
            input_H, input_W = resized_shape[1], resized_shape[2]
        else:
            input_H, input_W = flow_H * flow_scale, flow_W * flow_scale

        tracks_out = []
        per_track_info = []
        total_elapsed = 0.0
        
        # Create track builder based on correction method
        video_accessor = None
        flow_blend_builder = None
        flow_blob_builder = None
        solver_builder_ = None
        
        if correction_method == "riptide":
            print("Batch optimization using RIPTIDE", file=sys.stderr)
            solver_builder_ = self._riptide_builder(
                video_path, flows, flow_scale, input_H, input_W, frame_start, frame_end, cancel_check)
        elif correction_method == "blob_assisted":
            # Blob-assisted: use cached video accessor for blob detection (if caching enabled)
            print(f"Batch optimization using blob-assisted correction", file=sys.stderr)
            print(f"  Blob params: search_radius={blob_search_radius}, blob_radius={blob_radius}", file=sys.stderr)
            target_width = input_W
            target_height = input_H
            video_accessor = self._get_or_create_video_accessor(
                video_path, target_width, target_height, use_cache=cache_video,
                frame_start=frame_start, frame_end=frame_end)
            is_rgb = video_accessor.ndim == 4 if hasattr(video_accessor, 'ndim') else video_path.lower().endswith('.avi')
            flow_blob_builder = FlowBlendBlobTrackBuilder(
                T, input_H, input_W, flows, video_accessor,
                flow_scale=flow_scale,
                input_dims=(input_H, input_W),
                search_radius=blob_search_radius,
                blob_radius=blob_radius,
                is_rgb=is_rgb,
                frame_shape=(input_H, input_W),
                cancel_check=cancel_check,
            )
            # Will close accessor after batch if caching is disabled
        else:
            # Standard flow blend (no blob detection)
            flow_blend_builder = FlowBlendTrackBuilder(
                T, input_H, input_W, flows,
                flow_scale=flow_scale,
                input_dims=(input_H, input_W),
                cancel_check=cancel_check,
            )
        
        try:
            for idx, track_spec in enumerate(tracks_spec, 1):
                cancel_check()
                track_id = track_spec.get("track_id", f"Track{idx}")
                anchors_json = track_spec.get("anchors", [])
                seed = track_spec.get("seed")

                anchors = (video_batch.validated_local_anchors(
                    anchors_json, frame_start, T, f"Track '{track_id}'") if anchors_json else [])

                if solver_builder_ is not None:
                    method_name = "RIPTIDE"
                elif correction_method == "blob_assisted":
                    method_name = "blob-assisted"
                else:
                    method_name = "flow blend"
                print(f"Batch optimizing track '{track_id}' with {len(anchors)} anchors ({method_name})", file=sys.stderr)

                start_time = _pc()
                suggested_frame = None
                if anchors:
                    if solver_builder_ is not None:
                        track_np = solver_builder_.build_track(
                            anchors, suggest_range=_suggest_range(track_spec, frame_start))
                        stats = solver_builder_.get_cache_stats()
                        if solver_builder_.last_suggestion is not None:
                            suggested_frame = video_batch.to_global_frame(
                                solver_builder_.last_suggestion, frame_start)
                    elif flow_blob_builder is not None:
                        # Blob-assisted flow blend
                        track_np = flow_blob_builder.build_track(anchors)
                        stats = flow_blob_builder.get_cache_stats()
                    else:
                        # Standard flow-based segment blending
                        track_np = flow_blend_builder.build_track(anchors)
                        stats = flow_blend_builder.get_cache_stats()
                elif seed:
                    seed_x = float(seed.get("x"))
                    seed_y = float(seed.get("y"))
                    seed_frame = video_batch.validated_local_frame(
                        seed.get("frame", frame_start or 0), frame_start, T, f"Track '{track_id}' seed")
                    track_np = self._propagate_with_flows(
                        flows, seed_x, seed_y, seed_frame=seed_frame,
                        flow_scale=flow_scale,
                        input_dims=(input_H, input_W)
                    )
                    stats = {"mode": "propagate"}
                else:
                    raise ValueError(f"Track '{track_id}' missing anchors or seed")

                elapsed = _pc() - start_time
                total_elapsed += elapsed

                print(
                    f"  ✓ Track '{track_id}' completed in {elapsed:.2f}s",
                    file=sys.stderr,
                )

                tracks_out.append((track_id, track_np))
                info = {
                    "track_id": track_id,
                    "frames": len(track_np),
                    "duration_sec": elapsed,
                    "cache_stats": stats,
                }
                if suggested_frame is not None:
                    info["suggested_frame"] = suggested_frame
                per_track_info.append(info)
        finally:
            # Close the video accessor if caching is disabled
            if video_accessor is not None and not cache_video:
                try:
                    video_accessor.close()
                except Exception:
                    pass

        if output_path:
            # Export with resolution metadata
            self._export_tracks_json(tracks_out, output_path, video_path, frame_start=frame_start)


        return {
            "status": "ok",
            "message": f"Optimized {len(tracks_out)} track(s)",
            "correction_method": correction_method,
            "output_path": output_path,
            "tracks": [self._track_to_json(track_np, track_id, frame_start=frame_start) for track_id, track_np in tracks_out],
            "per_track": per_track_info,
            "elapsed_time": f"{total_elapsed:.2f}s",
        }
    
    def _track_to_json(self, track, track_id, scale_x=1.0, scale_y=1.0, frame_start=None):
        """Convert track array to JSON format.
        
        Args:
            track: Numpy array of shape (T, 2) with x,y coordinates
            track_id: String identifier for the track
            scale_x: Scale factor to convert x coordinates to original resolution
            scale_y: Scale factor to convert y coordinates to original resolution
            frame_start: Optional global offset so exported frames stay global
        """
        frames_list = []
        for t in range(len(track)):
            frames_list.append({
                "frame": video_batch.to_global_frame(t, frame_start),
                "x": int(round(track[t, 0] * scale_x)),
                "y": int(round(track[t, 1] * scale_y)),
            })
        return {
            "track_id": track_id,
            "color": {"r": 255, "g": 0, "b": 0, "a": 200},
            "frames": frames_list,
        }

    def _export_tracks_json(self, tracks, output_path, video_path=None, frame_start=None):
        """Export tracks to JSON with coordinates in ORIGINAL resolution.
        
        All coordinates are automatically scaled to the original video resolution.
        This makes exported files portable and importable across different compression levels.
        
        Args:
            tracks: List of (track_id, track_np) tuples
            output_path: Path to save JSON file
            video_path: Optional video path to get resolution metadata for scaling
        """
        # Calculate scale factors to convert from working to original resolution
        scale_x = 1.0
        scale_y = 1.0
        
        if video_path and video_path in self.video_metadata:
            metadata = self.video_metadata[video_path]
            if 'original_shape' in metadata and 'resized_shape' in metadata:
                orig_shape = metadata['original_shape']
                resized_shape = metadata['resized_shape']
                # original_shape and resized_shape are (T, H, W) tuples
                if len(orig_shape) >= 3 and len(resized_shape) >= 3:
                    orig_H, orig_W = orig_shape[1], orig_shape[2]
                    resized_H, resized_W = resized_shape[1], resized_shape[2]
                    if resized_W > 0 and resized_H > 0:
                        scale_x = orig_W / resized_W
                        scale_y = orig_H / resized_H
        
        payload = {
            "metadata": {
                "total_frames": len(tracks[0][1]) if tracks else 0
            },
            "tracks": [self._track_to_json(track_np, track_id, scale_x, scale_y, frame_start) for track_id, track_np in tracks]
        }
        
        # Store source filename for validation (only check that remains)
        if video_path:
            import os
            payload["metadata"]["source_filename"] = os.path.basename(video_path)
        
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)

    def _export_track_json(self, track, output_path, track_id, video_path=None, frame_start=None):
        self._export_tracks_json([(track_id, track)], output_path, video_path, frame_start=frame_start)
    
    def _load_flow(self, request):
        """Load a pre-computed optical flow file into the cache.
        
        This allows switching between different flow methods without recomputing.
        
        Request parameters:
            video_path: Path to the original video file
            flow_path: Path to the .npz flow file to load
            method: The flow method name (dis or dis_fast)
        """
        video_path = request["video_path"]
        flow_path = request["flow_path"]
        method = request.get("method", "dis")
        frame_start, frame_end = self._request_frame_range(request)
        
        # Clear old flow cache if switching to a different video
        self._clear_flow_cache_for_new_video(video_path)
        
        if not os.path.exists(flow_path):
            return {
                "status": "error",
                "message": f"Flow file not found: {flow_path}"
            }
        
        print(f"Loading {method.upper()} flow from: {flow_path}")
        
        try:
            data = np.load(flow_path, allow_pickle=False, mmap_mode='r')
            # .npz members are read into a private in-memory array; do not copy it again.
            raw_flows = data['flows']
            if video_batch.has_frame_range(frame_start, frame_end):
                sliced = video_batch.slice_flow_to_range(raw_flows, frame_start, frame_end)
                if sliced is not raw_flows:
                    # Copy the clip so the full-video array can be freed.
                    raw_flows = np.array(sliced)
                    del sliced
                    print(f"  Sliced flow to frames {frame_start}-{frame_end}: {raw_flows.shape}")
            # Memory-efficient loading with automatic float16 compression
            flows = load_flows_memory_efficient(raw_flows)
            expected_steps = self._expected_flow_steps(video_path, frame_start, frame_end)
            if expected_steps is not None and int(flows.shape[0]) != expected_steps:
                raise UserFacingError(
                    f"The stored optical flow has {int(flows.shape[0])} steps, but this video needs "
                    f"{expected_steps} (one fewer than its frames). The flow belongs to another video or clip "
                    "with the same name: choose Recalculate when RIPPLE offers to load the stored flow.")
            del raw_flows
            
            # Load metadata - handle all fields that may be saved
            metadata = {
                'method': method
            }
            if 'original_shape' in data:
                metadata['original_shape'] = tuple(int(x) for x in data['original_shape'])
            if 'resized_shape' in data:
                metadata['resized_shape'] = tuple(int(x) for x in data['resized_shape'])
            if 'is_avi' in data:
                metadata['is_avi'] = bool(data['is_avi'])
            
            # CRITICAL: Load DIS-specific metadata for proper scaling
            if 'flow_shape' in data:
                metadata['flow_shape'] = tuple(int(x) for x in data['flow_shape'])
            if 'flow_to_input_scale' in data:
                metadata['flow_to_input_scale'] = float(data['flow_to_input_scale'])
            if 'downsample_factor' in data:
                metadata['downsample_factor'] = int(data['downsample_factor'])
            
            # If flow_to_input_scale is missing but this is DIS flow at reduced resolution,
            # try to infer it from the shapes
            if 'flow_to_input_scale' not in metadata and method == 'dis':
                if 'resized_shape' in metadata and len(flows.shape) == 4:
                    input_H = metadata['resized_shape'][-2]
                    flow_H = flows.shape[1]
                    if flow_H < input_H:
                        inferred_scale = input_H / flow_H
                        metadata['flow_to_input_scale'] = inferred_scale
                        metadata['flow_shape'] = flows.shape[:-1]  # (T-1, H, W)
                        print(f"  ⚠ Inferred flow_to_input_scale={inferred_scale:.1f} from shape mismatch")
            
            # Log what we loaded
            flow_scale = metadata.get('flow_to_input_scale', 1)
            print(f"  Metadata: method={method}, flow_to_input_scale={flow_scale}")
            if 'resized_shape' in metadata:
                print(f"  Input dims: {metadata['resized_shape']}, Flow dims: {flows.shape[1:3]}")
            
            if video_batch.has_frame_range(frame_start, frame_end):
                metadata['frame_start'] = int(frame_start)
                metadata['frame_end'] = int(frame_end)
            cache_key = self._flow_key(video_path, frame_start=frame_start, frame_end=frame_end)
            self.flow_cache[cache_key] = {
                "flows_np": flows,
                "timestamp": _pc(),
                "metadata": metadata
            }
            self._remember_flow(video_path, self.flow_cache[cache_key], request=request)
            self.video_metadata[video_path] = metadata
            self.video_metadata[cache_key] = metadata
            
            print(f"✓ {method.upper()} flow loaded into cache ({flows.shape})")
            
            return {
                "status": "ok",
                "message": f"{method.upper()} optical flow loaded",
                "shape": list(flows.shape),
                "method": method,
                "flow_to_input_scale": metadata.get('flow_to_input_scale', 1),
            }
            
        except Exception as e:
            import traceback

            traceback.print_exc()
            return {
                "status": "error",
                "message": video_batch.explain_os_error(e, flow_path) or f"Failed to load flow file: {e}"
            }
    
    def _visualize_flow(self, request):
        """Generate flow visualization as colored video.
        
        Uses the currently cached optical flow for the video.
        The visualization will reflect whichever method was last used to compute flow.
        """
        # Check for cancellation before starting
        self._check_cancelled("Flow visualization")
        
        video_path = request["video_path"]
        output_path = request.get("output_path")  # Can be directory or file path
        video_name = request.get("video_name")  # Optional video name override
        save_to_disk = request.get("save_to_disk", True)  # Default True - viz files are user-triggered
        
        entry = self._flow_entry_for(request)

        # Get method from cached entry for logging
        cached_method = entry.get("metadata", {}).get("method", "dis")
        
        # If output_path is a directory, construct the full file path
        if output_path and os.path.isdir(output_path):
            if video_name:
                base_name = video_name
            else:
                base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(output_path, f"{base_name}_{cached_method}_flow_viz.tif")
        elif output_path and "_flow_viz" in output_path:
            # Modify output path to include method name for clarity
            # e.g., video_flow_viz.tif -> video_dis_flow_viz.tif
            output_path = output_path.replace("_flow_viz", f"_{cached_method}_flow_viz")
        
        flows = entry["flows_np"]
        
        # Validate flow shape
        print(f"Flow array shape: {flows.shape}, ndim: {flows.ndim}")
        if flows.ndim != 4:
            raise RuntimeError(f"Invalid flow shape: {flows.shape}, expected 4D array (T-1, H, W, 2). "
                             f"Method: {cached_method}. Cache entry keys: {list(entry.keys())}")
        
        T_minus_1, H, W, _ = flows.shape
        
        print(f"Generating flow visualization for {video_path} (method: {cached_method})")
        start_time = _pc()
        
        # Compute global max flow for consistent coloring
        max_flow = np.sqrt(flows[:, :, :, 0]**2 + flows[:, :, :, 1]**2).max()
        
        # Convert each flow frame to color
        flow_viz_frames = []
        for i in range(T_minus_1):
            # Responsive cancellation while generating visualization
            self._check_cancelled("Flow visualization")
            flow_rgb = flow_to_color(flows[i], max_flow=max_flow)
            flow_viz_frames.append(flow_rgb)
        
        # Add black frame at the end (no flow for last frame)
        flow_viz_frames.append(np.zeros((H, W, 3), dtype=np.uint8))
        
        # Stack the frames
        flow_viz = np.stack(flow_viz_frames)
        
        # Save as TIFF only if save_to_disk is enabled and output_path is provided
        if output_path and save_to_disk:
            tifffile.imwrite(output_path, flow_viz, photometric='rgb')
            print(f"✓ Saved to {output_path}")
        
        elapsed = _pc() - start_time
        print(f"✓ Flow visualization generated in {elapsed:.2f}s")
        
        return {
            "status": "ok",
            "message": f"Flow visualization generated (method: {cached_method})",
            "output_path": output_path if (output_path and save_to_disk) else None,
            "shape": (len(flow_viz_frames), int(H), int(W), 3),
            "method": cached_method,
        }
    
    


    
    
    
    
    
    def stop(self):
        """Stop the server: close the listening socket and remove its file (safe to repeat)."""
        self.running = False
        if self.server_socket:
            try:
                self.server_socket.close()
            except OSError:
                pass
        # Only try to unlink socket file for Unix socket mode
        if not self.use_tcp and self.socket_path:
            try:
                os.unlink(self.socket_path)
            except FileNotFoundError:
                pass


# =============================================================================
# MAIN
# =============================================================================

def main():
    # A crash (a memory-mapped video on a drive that fails ends the process with
    # SIGBUS) leaves where it happened in the log instead of nothing.
    import faulthandler
    faulthandler.enable()

    parser = argparse.ArgumentParser(description="RIPPLE tracking engine")
    parser.add_argument(
        "--socket",
        default="/tmp/ripple-env.sock",
        help="Unix socket path (macOS and Linux)"
    )
    parser.add_argument(
        "--tcp-host",
        default=None,
        help="TCP host to listen on (Windows). If given, TCP is used instead of a Unix socket."
    )
    parser.add_argument(
        "--tcp-port",
        type=int,
        default=9876,
        help="TCP port (default: 9876, only used with --tcp-host)"
    )
    # Options of the removed GPU engine; accepted and ignored so an older
    # launcher cannot keep the engine from starting.
    for legacy in ("--model", "--device", "--mode", "--gpu"):
        parser.add_argument(legacy, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()

    # Windows Python has no Unix sockets, so it always uses TCP.
    if args.tcp_host is None and sys.platform == "win32":
        args.tcp_host = "127.0.0.1"
    use_tcp = args.tcp_host is not None

    print("=" * 60)
    print("RIPPLE TRACKING ENGINE")
    print("=" * 60)
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, OpenCV {cv2.__version__}")
    print("Optical flow: DIS (CPU)")
    print(f"Socket: TCP {args.tcp_host}:{args.tcp_port}" if use_tcp else f"Socket: {args.socket}")
    print("=" * 60)

    if use_tcp:
        server = TrackingServer(None, tcp_host=args.tcp_host, tcp_port=args.tcp_port)
    else:
        server = TrackingServer(args.socket)

    def signal_handler(sig, frame):
        print("\nShutting down server...")
        server.stop()
        release_memory()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start server (blocks)
    server.start()


if __name__ == "__main__":
    main()
