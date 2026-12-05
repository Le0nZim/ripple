# RIPPLE - Video Annotation Tool for Biology

A hybrid Java/Python application for video annotation and particle tracking in biological microscopy.

## 🎬 Demos

A small selection of demo videos is embedded below. The **complete set** (app demos, RIPPLE vs. full manual annotation comparisons, deep-learning tracker failures, and SLEAP results) is available in the companion Google Drive folder:

📁 **[Full demo collection on Google Drive](https://drive.google.com/drive/folders/186gzAZ_zwIbH4ug-lEKC2fDDzT9ss4Yr?usp=sharing)**

### App demo — neural-activity dataset

A walkthrough of the RIPPLE annotation workflow on a neural-activity microscopy video. *(Preview shows the first ~12s; click for the full video.)*

[![App demo — neural-activity dataset](https://github.com/Le0nZim/ripple/releases/download/demos-v1/app_demo_neural.gif)](https://github.com/Le0nZim/ripple/releases/download/demos-v1/app_demo_neural.mp4)

### RIPPLE vs. full manual annotation — freely-moving dataset

Overlay of RIPPLE predictions (squares) vs. ground-truth manual annotations (circles); line length encodes per-frame error. One color per matched track pair. *(Preview shows the first ~12s; click for the full video.)*

[![RIPPLE vs. full manual annotation — freely-moving dataset](https://github.com/Le0nZim/ripple/releases/download/demos-v1/ripple_vs_manual_freely.gif)](https://github.com/Le0nZim/ripple/releases/download/demos-v1/ripple_vs_manual_freely.mp4)

### Deep-learning tracker failure — freely-moving dataset

LocoTrack predictions on the same freely-moving dataset, illustrating typical failure modes of a state-of-the-art deep-learning point tracker on biological microscopy data. *(Preview shows the first ~12s; click for the full video.)*

[![Deep-learning tracker failure — freely-moving dataset](https://github.com/Le0nZim/ripple/releases/download/demos-v1/dl_tracker_failure_freely.gif)](https://github.com/Le0nZim/ripple/releases/download/demos-v1/dl_tracker_failure_freely.mp4)

> The Google Drive folder also contains companion `tracks.xlsx` files with the raw matched coordinates and per-dataset `README.txt` files describing the visual encoding and frame counts.

## 📥 Fast download (avoid copying local bloat)

The **git repository is only ~2–3 MB**. Most slow downloads come from copying the whole working folder, which accumulates local-only data:

| Path | Typical size | Needed for build? |
|------|--------------|-------------------|
| `.venv/` | ~460 MB | **No** — use `bash quickstart.sh` (creates conda `ripple-env`) |
| `tools/` | ~200 MB | **No** — portable JDK/Maven downloaded by quickstart if needed |
| `locotrack_pytorch/weights/*.ckpt` | ~76 MB | **No** for CPU; optional for GPU ([download links](locotrack_pytorch/weights/README.md)) |
| `target/` | ~5 MB | **No** — rebuilt by Maven |

**Recommended:**

```bash
git clone https://github.com/Le0nZim/ripple.git
cd ripple
bash quickstart.sh
```

**Minimal zip (tracked source only, no venv/weights/build):**

```bash
bash scripts/make_source_archive.sh
unzip ripple-source.zip -d ripple && cd ripple && bash quickstart.sh
```

Do **not** zip or sync the entire working tree if it contains `.venv/` — that alone adds hundreds of MB and is recreated by the installer.

## 🚀 Quick Start

You do **not** need to install Java, Maven, or Conda first. On the first run, quickstart looks for them on your PATH, then downloads a portable JDK and Maven into `tools/` and Miniconda into your home folder if they are missing (one `Y/n` prompt, no admin/sudo).

### macOS

```bash
git clone https://github.com/Le0nZim/ripple.git
cd ripple
bash quickstart.sh
```

If macOS Gatekeeper quarantines the folder, the script offers to clear it (`xattr -cr`). On Apple Silicon Macs it offers GPU mode, which runs RAFT and LocoTrack on the Mac's GPU. After setup, double-click `RIPPLE.command` or run `./RIPPLE.sh`.

### Linux (including WSL)

```bash
git clone https://github.com/Le0nZim/ripple.git
cd ripple
bash quickstart.sh
```

GPU mode is offered only when `nvidia-smi` works. Quickstart then installs the PyTorch build that matches your GPU and NVIDIA driver. After setup, use `./RIPPLE.sh` or the desktop / applications-menu shortcut.

### Windows

1. Download or clone the repository.
2. Double-click `quickstart.bat` (or run it from Command Prompt).
3. If SmartScreen appears, choose **More info → Run anyway**.

After setup, double-click `RIPPLE.bat` or the Desktop shortcut.

### Optional flags

```bash
bash quickstart.sh --help
bash quickstart.sh --yes --cpu --no-launch   # non-interactive setup
bash quickstart.sh --check                   # doctor: report tools only
```

Windows accepts the same flags: `quickstart.bat --yes`, `--cpu`, `--gpu`, `--check`, `--no-launch`.

That's it! The script will:
1. Detect or download JDK 17+, Maven 3.8+, and Miniconda
2. Create a conda environment `ripple-env` (or reuse it)
3. Install Python dependencies (GPU or CPU)
4. Build the Java application
5. Create launchers / shortcuts and start RIPPLE

## 🔄 Updating RIPPLE

Use the **Update** button (bottom-right, next to Help) to check [github.com/Le0nZim/ripple](https://github.com/Le0nZim/ripple) for a newer version. If one is available, RIPPLE installs it, closes, rebuilds, and reopens. On Windows a console window shows the rebuild; on macOS/Linux progress goes to `tools/ripple-update.log`.

- **`git clone` installs** update with a fast-forward. Local edits to source files cancel the update so they are not overwritten.
- **ZIP downloads** ("Code → Download ZIP") update by downloading the newest ZIP from GitHub and copying it over the RIPPLE folder. Git is not needed.
- In both cases your videos, annotations, and settings in `config.properties` are kept.

Older copies need one manual update before the button works. That applies if the Update button says the folder "is not a git clone", or reports "local source changes" in `config.properties`. For a ZIP copy, download the ZIP again. For a clone, run `git checkout -- config.properties && git pull` (this resets saved settings such as recent videos). Then run `quickstart`.

## 🗑️ Uninstalling

Close RIPPLE, then run `bash uninstall.sh` (macOS / Linux) or `uninstall.bat` (Windows). It removes the `ripple-env` environment, the shortcuts and launchers, the build, and the portable JDK/Maven in `tools/`. It keeps your videos, annotations, settings, and Miniconda itself. Add `--yes` to skip the question. Delete the RIPPLE folder afterwards to remove it completely.

## 🔨 Build & Run (Maven)

If you prefer to build/run manually (instead of using `quickstart.sh` / `quickstart.bat`), Maven produces a single shaded JAR at `target/ripple.jar`.

### Build

```bash
mvn clean package -DskipTests
```

Output:

- `target/ripple.jar`

### Run

```bash
java -jar target/ripple.jar
```

### Developer run (no packaging)

```bash
mvn exec:java
```

> Note: RIPPLE is a hybrid Java/Python app — you’ll typically still want your Conda environment set up so the Python tracking backend can run.

## 🧠 Tracking Engine

Tracking runs in a separate Python process, the tracking engine, which keeps models and optical flow in memory between requests. RIPPLE starts it when it opens, talks to it directly over a local socket (TCP `127.0.0.1:9876` on Windows, a Unix socket on macOS and Linux), and stops it when RIPPLE closes, including when the terminal or console it runs in is closed.

If the engine cannot start, RIPPLE shows the engine's own log lines (for example a missing package). The full log is in `%TEMP%\ripple-env.log` (Windows), `$XDG_RUNTIME_DIR/ripple-env.log` (Linux) or `/tmp/ripple-env.log` (macOS).

You can also manage the engine by hand:

```bash
./scripts/run_persistent_tracking.sh start     # macOS / Linux
./scripts/run_persistent_tracking.sh status
./scripts/run_persistent_tracking.sh stop
```

```cmd
scripts\run_persistent_tracking.bat start
scripts\run_persistent_tracking.bat status
scripts\run_persistent_tracking.bat stop
```

Environment overrides: `CONDA_ENV` (default `ripple-env`), `MODEL_SIZE` (default `large`), `RIPPLE_TRANSPORT` (`unix` or `tcp`), `SOCKET_PATH`, `SOCKET_HOST` / `SOCKET_PORT`, and `RIPPLE_SERVER_START_TIMEOUT` (seconds to wait for the first start, default 180).

On Windows, RIPPLE uses the native engine. To use a Linux engine inside WSL instead, set `tracking.backend=wsl` in `config.properties` (the `ripple-env` environment must then exist inside WSL).

One RIPPLE window runs at a time per user, because every window would share the same engine. Opening RIPPLE again while it is open shows "RIPPLE is already open"; switch to the open window instead.

## 📁 Project Structure

```
RIPPLE/
├── quickstart.sh / .bat         # One-click installer and launcher
├── pom.xml                      # Maven build configuration
│
├── src/main/
│   ├── java/com/ripple/         # Java GUI application
│   └── python/                  # Python tracking backend
│
├── requirements/                # Python dependencies
│   ├── requirements-cpu.txt     # CPU-only packages
│   └── requirements-gpu.txt     # GPU packages (NVIDIA or Apple Silicon)
│
├── conda/                       # Conda environment files
│   ├── environment.yml          # GPU environment
│   └── environment-cpu.yml      # CPU-only environment
│
└── scripts/                     # Build, doctor tests, and portable-tool bootstrap
```

## 📋 Requirements

### System Requirements
- **Java**: JDK 17+ (full JDK with `javac`, not a JRE). Quickstart can download a portable Temurin JDK into `tools/jdk`.
- **Conda**: Miniconda or Anaconda. Quickstart can install Miniconda to `~/miniconda3` (or `%USERPROFILE%\miniconda3`).
- **Maven**: 3.8+ (for building from source). Quickstart can download a portable copy into `tools/maven`.

### GPU Support

| Platform | GPU | Mode | Available Features |
|----------|-----|------|-------------------|
| Linux/Windows | NVIDIA (CUDA) | GPU | RAFT, LocoTrack, TrackPy, DIS |
| macOS (Apple Silicon) | Apple GPU (Metal) | GPU | RAFT, LocoTrack, TrackPy, DIS |
| Any | None | CPU | TrackPy, DIS |

> **Note:** RAFT and LocoTrack need an NVIDIA GPU or an Apple Silicon Mac. Without one, RIPPLE runs in CPU mode with TrackPy and DIS optical flow.
> If RIPPLE is in GPU mode but the engine cannot use the GPU, RIPPLE says why when it starts.

## 📖 Features

- **Video Annotation**: Load and annotate TIFF video stacks
- **Particle Tracking**:
  - RAFT optical flow (GPU only)
  - LocoTrack point tracking (GPU only)
  - TrackPy (CPU/GPU)
  - DIS optical flow (CPU)
- **Track Correction Methods**:
  - Full-Blend: Pure optical flow with bidirectional blending
  - Corridor-DP: Dynamic programming with adaptive corridor search
  - Blob-Assisted: Flow + blob detection for particle-like objects
  - AnchorTrack: Global path solver that also matches the object's appearance at your clicks ([AnchorTrack](https://github.com/Le0nZim/AnchorTrack)); best for fast, small, or blinking objects. Set **Object Radius** in Track Refinement; on large videos, **Search window only** makes it several times faster.
- **Trajectory Editing**: Multi-anchor trajectory optimization
- **Export**: JSON and CSV export formats

## 🔧 Troubleshooting

### Java, Maven, or Conda not found
Re-run the installer and accept the portable download:

```bash
# macOS / Linux
bash quickstart.sh --yes

# Windows
quickstart.bat --yes
```

If the download fails, check your network, firewall, or proxy, then try again. You can also install the tools yourself (JDK 17+ from [Adoptium](https://adoptium.net/), Maven 3.8+ from [maven.apache.org](https://maven.apache.org/download.cgi), Miniconda from the [Miniconda docs](https://docs.conda.io/en/latest/miniconda.html)) and re-run quickstart.

Doctor mode (no install, no launch):

```bash
bash quickstart.sh --check
quickstart.bat --check
```

### GPU not detected
Ensure NVIDIA drivers are installed and `nvidia-smi` works:

```bash
nvidia-smi  # Should show GPU info
```

With several GPUs, choose one in Settings (GPU Device); the numbers match `nvidia-smi`. Leave it on Auto otherwise.

On Apple Silicon Macs, GPU mode uses the Mac's GPU. Intel Macs run in CPU mode (TrackPy and DIS).

### "RIPPLE is already open"

RIPPLE is still running, perhaps behind other windows or still closing. Switch to it, or wait a few seconds after closing it and open it again.

### More detail in the console

Start RIPPLE with `RIPPLE_DEBUG=1` set to print extra diagnostics in the terminal.

## 📄 License

MIT License. See [LICENSE](https://github.com/Le0nZim/ripple/blob/main/LICENCE).

## 🙏 Acknowledgments

- [ImageJ](https://fiji.sc/) - Image analysis platform
- [RAFT](https://github.com/princeton-vl/RAFT) - Optical flow
- [LocoTrack](https://github.com/cvlab-kaist/locotrack) - Point tracking
- [TrackPy](https://soft-matter.github.io/trackpy/v0.7/) - Particle tracking
- [TAP-Vid](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md) - Track Assist
