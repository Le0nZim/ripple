RIPPLE now comes as an installer for Windows, macOS and Linux. The installers bring everything
RIPPLE needs (their own Java and Python), so nothing else has to be installed.
Download page: https://le0nzim.github.io/ripple/

| System | File |
|---|---|
| Windows 10 and 11 (64-bit) | `RIPPLE-Windows-x64.exe` |
| macOS, Apple Silicon (M1 and later) | `RIPPLE-macOS-AppleSilicon.dmg` |
| macOS, Intel | `RIPPLE-macOS-Intel.dmg` |
| Ubuntu, Debian and other Debian-based Linux (64-bit) | `RIPPLE-Linux-x64.deb` |

The installers are not signed yet. On Windows, choose **More info › Run anyway** if SmartScreen
appears. On macOS, drag RIPPLE to Applications, then the first time click **Open Anyway** in
System Settings › Privacy & Security (or run
`xattr -dr com.apple.quarantine /Applications/RIPPLE.app`). On Linux:
`sudo apt install ./RIPPLE-Linux-x64.deb`.

### New in this version

- **Interactive tutorial** (Help › Interactive tutorial, offered on the first start): track a spot
  in a short jellyfish clip that comes with RIPPLE, check the track, fix it with one click, mark it
  complete and save it.
- **Labels and notes** on tracks (right-click a track).
- **Scale and frame interval** (Tools › Set scale and frame interval), read from ImageJ TIFF
  metadata when present.
- **Track statistics** (Tools › Track statistics): path length, net displacement, speed,
  straightness, anchors and time spent per track, in calibrated units; export as CSV.
- **Check tracks for problems** (Tools): sudden jumps, tracks that touch (possible swaps) and
  tracks along the image edge.
- **Exports** for Fiji's TrackMate (XML) and NumPy (.npz), and Save view as image.
- **Annotation activity log** (Tools › Annotation activity): a record, kept on your computer, of
  how you annotate: every action with what was on screen, every version of every track and the
  cursor over the video. It shows active time, clicks, corrections and the order of work, and can
  be exported to measure annotation or train annotation software. You can turn it off; see
  [docs/activity-log.md](https://github.com/Le0nZim/ripple/blob/main/docs/activity-log.md).
- Opening the tutorial clip no longer asks about compression; "start the engine now?" continues the
  action once the engine is up; AVI files open without an ffmpeg program.

Copies installed from source keep updating themselves with the Update button.
