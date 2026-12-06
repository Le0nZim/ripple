RIPPLE comes as an installer for Windows, macOS and Linux. The installers bring everything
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

### New in 1.3.0

- **RIPTIDE is the default correction style.** From each of your clicks it follows the optical
  flow and, on every frame, moves the point to the spot that best matches what you clicked. It
  learns from your corrections how far to trust the flow. In a benchmark of 20 videos with 140
  tracks, a track needed 25% fewer corrections than with Full-Blend to reach the same accuracy,
  and an update took about as long (a median of 69 ms against 63 ms). On RIPPLE's recordings of
  pinned jellyfish and of jellyfish neurons, the median track reached that accuracy with no
  correction (Full-Blend needed 21 and 4). After each update, an amber triangle under
  the timeline marks the frame most worth checking; press **G** to go there.
- **Full-Blend is still available** as Full-Blend (legacy) in Correction Style. Settings that
  named Full-Blend move to RIPTIDE once when you install 1.3.0; choose Full-Blend again if you
  prefer it. The global path-solver style of versions 1.1 and 1.2 was removed: RIPTIDE is more
  accurate and about 23 times faster.
- **Trim works.** The check mark on a track's card now asks how to finish the track: Trim start
  or end, Mark occlusions, or Mark complete. A trim stays with the track when you correct it
  later. You can also trim from the track's right-click menu.
- **Cell divisions in one step.** Go to the first frame with two daughter cells, select the
  mother's track and press **D**. The mother ends on the frame before, and you click the two
  daughters (or choose two tracks you already have). Track cards show the links, and saved files
  keep them.
- **Fix links between tracks.** Right-click a track to Split it, Join it with a later track, or
  Swap it with another track from the current frame on.
- **Start from another tracker's tracks.** File › Import tracks from another tracker reads the
  Cell Tracking Challenge format (`res_track.txt` or `man_track.txt` with its label images),
  which HOCT and most cell trackers write. CSV files from other programs, such as TrackMate's
  spot table, import too, including sub-pixel positions.
- **New exports.** File › Export tracks in CTC format writes `man_track.txt` with the
  divisions and one marker image per frame. The TrackMate export stores each division as a
  branch.

### New in 1.2.1

- **Full-Blend is the recommended correction style.** It is the default, and the help now
  describes the styles most people need.
- **Tables that line up.** Track statistics, annotation activity and the quality check show the
  numbers in each column with the same number of decimals (exports keep full precision), with a
  little room between the text and the grid lines.

### New in 1.2.0

- **A new icon** and matching installer artwork: a fluorescent point with the ripples it leaves
  as it moves.
- **Icons that show on every system.** Symbols that Windows drew as empty boxes (play and pause,
  anchors, check marks, warnings, menu and dialog icons) are now drawn as vector icons.
- **The tutorial uses fluorescent neurons in a jellyfish.** One click tracks the neuron through
  94% of the frames, and one correction brings it to 100%. At every step a glowing box and an
  arrow show where to click: the New Track button, the neuron, the frame slider, the check-mark
  button and Save.
- **A faster Windows installer** that installs for the current user (no administrator rights)
  into `%LOCALAPPDATA%\Programs\RIPPLE`. Uninstalling (Settings › Apps) removes every file and
  asks whether to delete your settings and activity logs too. Installing 1.2.0 removes 1.1.0.
- **Nothing left behind.** The installed tracking engine no longer writes into RIPPLE's folder,
  and `sudo apt remove ripple` deletes `/opt/ripple` completely. Fewer files (the bundled Python
  no longer carries pip, Tk or IDLE) make installing and uninstalling faster on every system.

Copies installed from source keep updating themselves with the Update button.
