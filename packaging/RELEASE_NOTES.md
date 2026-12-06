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
