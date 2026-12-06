# RIPPLE - Video Annotation Tool for Biology

A hybrid Java/Python application for video annotation and particle tracking in biological microscopy.

## ⬇️ Download

**Installers for Windows, macOS and Linux: [le0nzim.github.io/ripple](https://le0nzim.github.io/ripple/)**. They include everything RIPPLE needs (their own Java and Python), so nothing else has to be installed. On the first start RIPPLE offers a five-minute interactive tutorial (also under **Help › Interactive tutorial**).

To install from source instead (any system, and for development), see [Quick Start](#-quick-start) below.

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

This installs RIPPLE from source; the [installers](https://le0nzim.github.io/ripple/) are simpler if you only want to use it. You do **not** need to install Java, Maven, or Conda first. On the first run, quickstart looks for them on your PATH, then downloads a portable JDK and Maven into `tools/` and Miniconda into your home folder if they are missing (one `Y/n` prompt, no admin/sudo).

### macOS

```bash
git clone https://github.com/Le0nZim/ripple.git
cd ripple
bash quickstart.sh
```

If macOS Gatekeeper quarantines the folder, the script offers to clear it (`xattr -cr`). After setup, double-click `RIPPLE.command` or run `./RIPPLE.sh`.

### Linux (including WSL)

```bash
git clone https://github.com/Le0nZim/ripple.git
cd ripple
bash quickstart.sh
```

After setup, use `./RIPPLE.sh` or the desktop / applications-menu shortcut.

### Windows

1. Download or clone the repository.
2. Double-click `quickstart.bat` (or run it from Command Prompt).
3. If SmartScreen appears, choose **More info → Run anyway**.

After setup, double-click `RIPPLE.bat` or the Desktop shortcut.

### Optional flags

```bash
bash quickstart.sh --help
bash quickstart.sh --yes --no-launch         # non-interactive setup
bash quickstart.sh --check                   # doctor: report tools only
```

Windows accepts the same flags: `quickstart.bat --yes`, `--check`, `--no-launch`.

That's it! The script will:
1. Detect or download JDK 17+, Maven 3.8+, and Miniconda
2. Create a conda environment `ripple-env` (or reuse it)
3. Install Python dependencies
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

Tracking runs in a separate Python process, the tracking engine, which keeps the optical flow in memory between requests. RIPPLE starts it when it opens, talks to it directly over a local socket (TCP `127.0.0.1:9876` on Windows, a Unix socket on macOS and Linux), and stops it when RIPPLE closes, including when the terminal or console it runs in is closed.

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

Environment overrides: `CONDA_ENV` (default `ripple-env`), `RIPPLE_TRANSPORT` (`unix` or `tcp`), `SOCKET_PATH`, `SOCKET_HOST` / `SOCKET_PORT`, and `RIPPLE_SERVER_START_TIMEOUT` (seconds to wait for the first start, default 180).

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
│   └── requirements.txt         # Packages the tracking engine needs
│
├── conda/                       # Conda environment file
│   └── environment.yml          # Python 3.11 + ffmpeg
│
└── scripts/                     # Build, doctor tests, and portable-tool bootstrap
```

## 📋 Requirements

### System Requirements
- **Java**: JDK 17+ (full JDK with `javac`, not a JRE). Quickstart can download a portable Temurin JDK into `tools/jdk`.
- **Conda**: Miniconda or Anaconda. Quickstart can install Miniconda to `~/miniconda3` (or `%USERPROFILE%\miniconda3`).
- **Maven**: 3.8+ (for building from source). Quickstart can download a portable copy into `tools/maven`.

### Hardware

RIPPLE runs on the CPU on Windows, macOS (Apple Silicon and Intel) and Linux; no graphics card or CUDA is needed. Long videos are split into clips so their optical flow fits in memory.

## 📖 Features

- **Video Annotation**: Load and annotate TIFF video stacks
- **Optical Flow**: DIS (OpenCV) with a Downsample setting (1 = full resolution, most accurate), and the faster DIS Ultrafast preset
- **Track Correction Methods**:
  - **Full-Blend** (default, recommended): follows the optical flow forward from one click and back from the next and blends the two; each update takes well under a second
  - Blob-Assisted: Flow + blob detection for particle-like objects
  - AnchorTrack: a global path solver that also matches the object's appearance at your clicks, from the [AnchorTrack](https://github.com/dineth99-bit/AnchorTrack) project; useful for fast, small or blinking objects, and slower than Full-Blend. Set **Object Radius** in Track Refinement; on large videos, **Search window only** makes it several times faster.
- **Trajectory Editing**: Multi-anchor trajectory optimization
- **Labels and notes**: right-click a track to label it or add a note; both are saved with the tracks
- **Measurements**: Tools › Track statistics (path length, displacement, speed, straightness, effort per track) in µm and seconds once Tools › Set scale and frame interval is set (read from ImageJ TIFFs automatically)
- **Quality checks**: Tools › Check tracks for problems finds sudden jumps, tracks that touch (possible swaps) and tracks along the image edge
- **Export**: JSON and CSV, Fiji TrackMate XML, NumPy `.npz`, a video with the tracks drawn on it, or an image of the current view
- **Interactive tutorial**: Help › Interactive tutorial, on a short recording of jellyfish neurons that ships with RIPPLE; a box and an arrow show where to click at each step
- **Annotation activity log**: Tools › Annotation activity records, on your computer only, how you annotate (actions, what was on screen, every track version, the cursor) to measure annotation or train annotation software; see [docs/activity-log.md](docs/activity-log.md). It can be turned off there.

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

### "RIPPLE is already open"

RIPPLE is still running, perhaps behind other windows or still closing. Switch to it, or wait a few seconds after closing it and open it again.

### More detail in the console

Start RIPPLE with `RIPPLE_DEBUG=1` set to print extra diagnostics in the terminal.

## 📄 License

MIT License. See [LICENSE](https://github.com/Le0nZim/ripple/blob/main/LICENCE).

## 🙏 Acknowledgments

- [ImageJ](https://fiji.sc/) - Image analysis platform
- [OpenCV](https://opencv.org/) - DIS optical flow
- [TAP-Vid](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md) - Track Assist
