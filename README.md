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

## 📥 Getting the source

```bash
git clone https://github.com/Le0nZim/ripple.git
cd ripple
bash quickstart.sh
```

The repository is about 30 MB. To pass a copy on, send the clone or the archive that `bash scripts/make_source_archive.sh` writes (tracked files only), not your working folder: `tools/` (the JDK and Maven that quickstart downloads, about 200 MB) and `target/` are made again on the other computer.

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

Use the **Update** button (bottom-right, next to Help) to check [github.com/Le0nZim/ripple](https://github.com/Le0nZim/ripple) for a newer version. A copy installed with an installer opens the download page. A copy set up from the source installs the new version, closes, rebuilds, and reopens. On Windows a console window shows the rebuild; on macOS/Linux progress goes to `tools/ripple-update.log`.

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

- **Video Annotation**: Load and annotate TIFF stacks and AVI videos
- **Optical Flow**: DIS (OpenCV) with a Downsample setting (1 = full resolution, most accurate), and the faster DIS Ultrafast preset
- **Correction styles** (Settings › Track Refinement › Correction Style):
  - **RIPTIDE** (default): follows the optical flow from each of your clicks and, on every frame, moves the point to the spot that best matches what you clicked. It learns from your corrections how far to trust the flow, and it marks the frame most worth checking next (press **G**). It has no settings. See [RIPTIDE](#-riptide) below.
  - **Full-Blend (legacy)**: follows the optical flow forward from one click and back from the next and blends the two paths; the default before version 1.3
  - **Blob-Assisted**: Full-Blend that moves each point to the nearest detected bright spot, for particle-like objects
- **Trajectory Editing**: every click is an anchor that the track passes through; RIPPLE recomputes the frames between anchors
- **Finishing a track**: the check mark on a track's card offers **Trim start or end**, **Mark occlusions** and **Mark complete**; a trim stays with the track when it is corrected later
- **Divisions**: when an object divides (a cell, a nucleus, a droplet), select the mother's track on the first frame with two daughters and press **D**; the mother ends on the frame before, and the daughters are clicked or chosen among existing tracks. Divide on the mother again adds a third daughter. Saved files, the TrackMate export and the CTC export keep the lineage.
- **Link editing**: right-click a track to **Split** it, **Join** it with a later track, or **Swap** it with another track from the current frame on; the tracks to choose from are listed nearest first
- **Start from another tracker's tracks**: File › Import tracks from another tracker reads a TrackMate file (`.xml`, with divisions), a Cell Tracking Challenge result (`res_track.txt` or `man_track.txt` with its label images, as HOCT writes with `-f ctc`), a GEFF folder (as tracksdata, HOCT, Ultrack and Motile Tracker write), or a table (`.csv`) with one row per position, as TrackMate, trackpy, btrack, ilastik, napari and Motile Tracker write them. RIPPLE converts positions to pixels, recognises frames counted from 1, and warns when the tracks do not fit the video. Every imported position is fixed, so a click corrects one frame at once, without optical flow, and you correct the tracks instead of creating them.
- **Labels and notes**: right-click a track to label it or add a note; both are saved with the tracks
- **Measurements**: Tools › Track statistics (path length, displacement, speed, straightness, effort per track) in µm and seconds once Tools › Set scale and frame interval is set (read from ImageJ TIFFs automatically)
- **Quality checks**: Tools › Check tracks for problems finds sudden jumps, tracks that touch (possible swaps) and tracks along the image edge
- **Export**: JSON and CSV, Fiji TrackMate XML, Cell Tracking Challenge ground truth (`man_track.txt` with marker images), NumPy `.npz`, a video with the tracks drawn on it, or an image of the current view
- **Interactive tutorial**: Help › Interactive tutorial, on a short recording of jellyfish neurons that ships with RIPPLE; a box and an arrow show where to click at each step
- **Annotation activity log**: Tools › Annotation activity records, on your computer only, how you annotate (actions, what was on screen, every track version, the cursor) to measure annotation or train annotation software; see [docs/activity-log.md](docs/activity-log.md). It can be turned off there.

## 🌊 RIPTIDE

RIPTIDE (Robust Interpolation of Point Tracks via Image-Driven Evidence) is the correction style RIPPLE uses by default since version 1.3. It needs fewer corrections than Full-Blend, and an update takes about as long.

### What it does

Full-Blend moves a point along the optical flow from each click, forward and backward, and blends the two paths. It never looks at the image again, so the track drifts until the next click. RIPTIDE keeps the optical flow as its motion model and adds what the image and your clicks show:

1. **Pattern lock.** Each click stores a small template of what you clicked. Its size comes from the scale of the structure under the click (the strongest response of the scale-normalised Laplacian of Gaussian), and the template is the average of the patch and its rotations, so small rotations do not break the match. From each click a chain runs forward and backward: on every frame it predicts the position with the flow and then moves to the best template match near that prediction (normalised cross-correlation with a penalty on the distance). When the match is poor, it searches further and accepts a distant match only if it is the only one of its kind in the window. When nothing matches, it follows the flow and records that it did.
2. **Flow trust learned from your clicks.** How far the plain flow misses your next click sets, for each track, how far a chain may search. Fast or erratic objects get a wide search and slow ones a narrow one.
3. **Splice.** Between two clicks, the forward and the backward chain hand over once. The hand-over is most likely where the two chains agree and, where they disagree, where each chain matched more cleanly. With no such evidence, this is exactly Full-Blend's blend.
4. **Bridging.** On tracks where the flow is unreliable, a stretch where the two chains never meet is bridged by a short dynamic-programming (Viterbi) search over the template matches.
5. **Fall-back.** If the plain flow predicts your clicks on a track at least as well as the template chains, RIPTIDE solves that track with the flow alone. This keeps large cells that change shape from getting worse.

Every chain is cached under the click it starts from, so a new click recomputes only the two chains that leave it. The expected error per frame that the splice gives also names the frame most worth checking next, which RIPPLE marks with an amber triangle under the timeline.

### How much it helps

We compared the styles on 20 datasets with 140 tracks: 4 of RIPPLE's own recordings (22 tracks, ground truth from manual segmentations), 12 sequences from the [Cell Tracking Challenge](https://celltrackingchallenge.net/) training data (86 tracks of 6 cell types, ground truth from the centroids of the cell masks), and 4 synthetic scenes with exact ground truth (32 tracks). Each track starts with one click on its first frame; a simulated annotator then clicks the true position on the frame where the track is worst, 30 times. Accuracy is the average position precision (APP): the share of frames within 1, 2, 4, 8 and 16 pixels of the truth, averaged over the five distances. All requests went through RIPPLE's tracking engine with DIS optical flow at Downsample 2.

| Mean over the 20 datasets | Full-Blend | RIPTIDE |
|---|---|---|
| APP after the first click | 0.352 | **0.491** |
| APP after 5 corrections | 0.623 | **0.711** |
| APP after 10 corrections | 0.726 | **0.806** |
| Mean APP over 0 to 30 corrections | 0.748 | **0.809** |
| Tracks at APP 0.90 with no correction | 2% | **16%** |
| Tracks at APP 0.90 within 2 corrections | 6% | **25%** |
| Corrections to reach APP 0.90, mean per track (31 for a track that never reached it) | 17.1 | **12.8** |
| Median time of one update (all tracks of a dataset) | **63 ms** | 69 ms |
| First click of a track, per track | **about 6 ms** | about 35 ms |

- **RIPPLE's own recordings gain the most.** The median number of corrections to reach APP 0.90 fell from 21 to 0 on the pinned jellyfish and from 4 to 0 on the jellyfish neurons, and the swimming jellyfish went from APP 0.30 to 0.63 after ten corrections. On these recordings a RIPTIDE update was also faster than a Full-Blend update (median 85 ms against 97 ms).
- **Mean APP was higher on 13 datasets, the same (within 0.002) on 2 and lower on 5.** The five lower ones are large cells that change shape (U373, DIC HeLa) and one SIM+ sequence, by at most 0.010.
- **Runtime.** At the median over the 20 datasets, an update took 1.13 times as long as with Full-Blend (from 0.57 to 2.09 times, depending on the dataset). The first click of a track is slower, because it builds the template and the first chains; the slowest single update was 2.1 s, on the largest video, when a correction changed the learned flow trust and every chain of the track was recomputed. RIPTIDE also replaces the AnchorTrack style of versions 1.1 and 1.2, a global path solver from the [AnchorTrack](https://github.com/dineth99-bit/AnchorTrack) project: on the same benchmark RIPTIDE's mean APP was higher (0.809 against 0.777), and AnchorTrack's median update took 1.6 s, about 23 times as long. The four synthetic scenes come from that project's generator.
- **Limits.** Points on beating sperm flagella gain nothing (APP 0.29 after ten corrections with every style), because a point on a featureless moving curve needs a model of the curve. The frame RIPTIDE suggests checking is useful on small objects and close to a random frame on large cells. The benchmark tuned RIPTIDE on all of its datasets, so none of them is a clean hold-out.

### Where the ideas come from

- Most directly, the [AnchorTrack](https://github.com/dineth99-bit/AnchorTrack) project, whose solver was RIPPLE's AnchorTrack style in versions 1.1 and 1.2. We developed RIPTIDE after studying AnchorTrack's code, and RIPTIDE uses four of its ideas: a template stored with each click and matched by normalised cross-correlation, flow trust calibrated from how far the flow misses the next click, a Viterbi path search that weighs the template match against a truncated flow term, and suggesting the frame to check next.
- Combining a forward and a backward estimate: the two-filter smoother of [Fraser and Potter (1969)](https://doi.org/10.1109/TAC.1969.1099196). With equal uncertainty everywhere it is the linear blend that Full-Blend uses.
- Tracking forward and backward and comparing the two paths to find failures: [Kalal, Mikolajczyk and Matas (ICPR 2010)](https://dspace.cvut.cz/handle/10467/9553).
- Drift comes from updating a template; matching against the original template stops it: [Matthews, Ishikawa and Baker (PAMI 2004)](https://www.ri.cmu.edu/publications/the-template-update-problem/).
- Scale selection with the normalised Laplacian: [Lindeberg (IJCV 1998)](https://people.kth.se/~tony/papers/cvap198.pdf). The peak-to-sidelobe ratio as a test of a correlation peak: [Bolme et al. (CVPR 2010)](https://doi.org/10.1109/CVPR.2010.5539960).
- Paths constrained to pass through annotated key frames, solved by dynamic programming, and choosing the next frame to annotate: [Vondrick and Ramanan (NIPS 2011)](https://proceedings.neurips.cc/paper/2011/hash/182be0c5cdcd5072bb1864cdee4d3d6e-Abstract.html).
- Flow-assisted interpolation between annotator clicks: [TAP-Vid (NeurIPS 2022)](https://arxiv.org/abs/2211.03726). Choosing among flow chains by their estimated reliability: [MFT (WACV 2024)](https://arxiv.org/abs/2305.12998).
- Semi-supervised keypoint tracking in microscopy with few annotations: [ZephIR (PLOS Computational Biology 2024)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11142724/).

RIPTIDE's own parts are the chains from each click, which move to the best template match on every frame and are cached so that a new click recomputes only two of them; the hand-over between the forward and the backward chain, which reduces to the linear blend; the template size taken from the image, so there is no object radius to set; the rotation-averaged template; the test that accepts a distant match only if it is the only one of its kind; and the per-track fall-back to the plain flow when the flow predicts the clicks at least as well.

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

### Check that RIPPLE works on your computer

Close RIPPLE and run it with `--self-test` and a folder for the report, for example `./RIPPLE.sh --self-test ~/ripple-check` (on Windows `RIPPLE.bat --self-test "%USERPROFILE%\ripple-check"`; the commands for an installed copy are in Help › Troubleshooting). RIPPLE then runs a session by itself: it opens the sample video, starts the tracking engine, tracks and corrects a neuron, imports tracks, splits, joins, swaps and divides tracks, exports a video, splits the video into clips and saves everything. It writes each step with PASS or FAIL to `self-test-report.txt` in that folder and changes none of your settings. Add `--import` and a file or folder of another tracker to check that RIPPLE reads it.

### More detail in the console

Start RIPPLE with `RIPPLE_DEBUG=1` set to print extra diagnostics in the terminal.

## 📄 License

MIT License. See [LICENSE](https://github.com/Le0nZim/ripple/blob/main/LICENCE).

## 🙏 Acknowledgments

- [ImageJ](https://fiji.sc/) - Image analysis platform
- [OpenCV](https://opencv.org/) - DIS optical flow
- [TAP-Vid](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md) - Point-tracking benchmark
