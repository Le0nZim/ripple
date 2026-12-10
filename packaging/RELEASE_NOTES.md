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

### New in 1.4.2

- **The tutorial takes about a minute and shows what one correction does.** It now follows a dim
  neuron: you make it easier to see with Brightness, start its track and watch the track slip off
  the neuron in the middle of the clip. One click on the last frame puts the whole track back on
  the neuron. The arrow that marks where to click stays inside the view when the target is near
  an edge.
- **Fixed: frames looked darker while you dragged the frame slider.** A Brightness change seemed
  to be undone as soon as the slider moved. Frames now look the same however you reach them.
- **Fixed: a clip switch failed with only "[Errno 5] Input/output error".** That error comes from
  the drive that holds the video (an external or network drive that disconnected, or a failing
  disk). RIPPLE now reads a frame the drive failed again, with the file opened anew, before it
  gives up, and then says which file it could not read and what to do.
- **Storing the optical flow can no longer fail a clip switch.** The flow of a clip is stored next
  to the video and takes several GB for long videos. When the drive is full or fails, RIPPLE keeps
  the flow in memory, says why it was not stored and removes the half-written file. It does not
  store a flow that would leave less than 1 GB free on the drive, so the tracks can still be saved.
- **RIPPLE says when your tracks could not be saved.** A failed autosave, a clip that could not be
  saved and an import whose clips could not be written now explain why in a window, instead of a
  line in the status bar after an "Imported" message, and tell you to save the tracks on another
  drive.
- **The engine's log and RIPPLE's console show where a request failed** (the Python traceback), so
  a report of a problem says which file and which step failed.

### New in 1.4.1

- **Fixed: a trajectories file saved by RIPPLE opened as another tracker's tracks.** A CSV file
  exported with Trajectories only opens again as RIPPLE's own, with its tracks and divisions,
  as before 1.4.0.
- **Fixed: the Cell Tracking Challenge export showed no progress and could not be cancelled.**
  Its progress window with Cancel now appears for exports that take longer than a moment.
- **Working copies in shared folders are left to their owner.** When RIPPLE removes working
  copies that an earlier session left next to a video, it now removes only your own, so two
  people who open the same video in a shared folder no longer remove each other's copy. The
  temporary folder of a RIPPLE that did not close normally is removed the next time RIPPLE
  tracks.
- **Imports of TrackMate files, tables and GEFF folders show their progress** and can be
  cancelled, like imports in the Cell Tracking Challenge format.
- **The self-check also opens a trajectories file and exports in the Cell Tracking Challenge
  format** (22 steps). Before a release, two accounts of one Linux computer run it at the
  same time on the installed RIPPLE.

### New in 1.4.0

- **Correct the tracks of any tracker.** File › Import tracks from another tracker now reads
  TrackMate files (`.xml`, with divisions), Cell Tracking Challenge results (`res_track.txt`
  with its label images, as HOCT writes with `-f ctc`), GEFF folders (what HOCT, tracksdata and
  Ultrack write by default) and tables (`.csv`) from TrackMate,
  trackpy, btrack, ilastik, napari and Motile Tracker. RIPPLE converts positions to pixels (it
  asks for the pixel size of a table in micrometres), recognises frames counted from 1, and
  warns when the tracks do not fit the open video. A click on an imported track corrects that
  frame at once, without optical flow and without a question.
- **RIPPLE can check itself.** `RIPPLE --self-test FOLDER` runs a short session without you:
  it opens the sample video, starts the tracking engine, computes optical flow, tracks a neuron
  from one click, corrects it, imports tracks of another tracker, splits, joins, swaps and
  divides tracks, saves the tracks and opens them again, exports a video and works in a video
  split into clips. It writes each step with PASS or FAIL to `self-test-report.txt` in the folder and
  changes none of your settings. Help › Troubleshooting has the command for each system. Every
  installer is now tested this way on its own system before it is published.
- **Divisions for any object, also into three or more.** Divide on a track that already divides
  adds one more daughter. A division made by clicking the daughters is one undo step. Join,
  Swap and Divide list the nearest tracks first, with the frame each starts on and its distance.
- **Fixed: a saved annotation file could be replaced and deleted.** Each tracking request wrote
  its result to `<video>_annotations.json` in the video's folder, the name Save proposes, and
  removed it afterwards. Results now go through RIPPLE's own temporary folder, which also
  makes tracking work for videos in read-only folders.
- **Fixed: copies installed with an installer stayed on Full-Blend.** Settings saved by 1.2.x
  now move to RIPTIDE as the 1.3.0 notes said. This release moves saved settings once more, so
  choose Full-Blend (legacy) again if you had picked it on purpose.
- **Fixed in saving and importing.** A save that fails (a full disk) no longer destroys the
  previous file, and a CSV save reports the failure. An import that cannot be read leaves your
  tracks as they were, and Ctrl+Z undoes an import. In a video split into clips, an import no
  longer overwrites the tracks of the other clips, and the whole-video save keeps hidden
  frames, frame ranges, completion and time of every clip. Opening another video no longer
  carries labels, notes and hidden frames over to its tracks.
- **Fixed in the track tools.** Swap between tracks without frames on both sides, Join of a
  track that divides, and Divide with a completed track no longer leave inconsistent tracks. A
  trimmed mother or daughter can be extended again up to its division. Marking a track
  complete is saved and can be undone. Keyboard shortcuts no longer act while a dialog or a
  text field has the focus (Ctrl+Z while a track was computed could bring back a deleted
  track, and Backspace in a file dialog deleted a point).
- **Fixed in the tracking engine.** LZW- and JPEG-compressed TIFF stacks are read. Videos whose
  names look like numbers (`007.tif`) can be corrected. Very short, wide frames no longer stop
  the engine. Exported videos draw the tracks in their own colours (red and blue were swapped).
  Fiji hyperstacks have one frame per plane, as RIPPLE shows them. After the engine restarts,
  RIPPLE loads the optical flow again with your settings.
- **Fixed elsewhere.** Check tracks for problems is fast with thousands of tracks and checks
  the tracks as they are when you click Check again. Annotation activity shows the open video
  only, and counts the time after selecting a track for that track. A scale with pixels that
  are not square is not applied. Three help pages show their tables again. The website no
  longer offers the Apple Silicon installer to Intel Macs in Safari and Firefox.
- **Fixed in videos split into clips.** Re-split on reopening a video no longer empties every
  clip, and splitting a video that already has tracks keeps their hidden frames, frame ranges,
  completion, time and lineage. A correction on the frame two clips share is no longer taken
  back when the clip is entered again, a track deleted in one clip does not return from its
  neighbour, and a clip session made at another working size is not resumed over the wrong
  positions. Exported videos include the tracks of every clip.
- **Fixed: exported videos drew every track one frame early.** A failed export now shows what
  the exporter reported and leaves no unfinished file.
- **Fixed in updating a copy set up from the source.** Settings with characters outside Latin-1
  (a folder named in Greek or Chinese) no longer stop the update and reset the settings; the
  settings are merged before any file is replaced; a download that stalls ends with a message;
  on macOS and Linux a failed rebuild keeps the previous build; a RIPPLE folder with `&` in its
  path works on Windows.
- **Fixed in installing and starting.** Installed copies read AVI files when ffmpeg is on the
  PATH. `quickstart.sh` finds Java when `_JAVA_OPTIONS` is set and no longer changes your shell
  start files; `quickstart.bat` works from a folder with accented letters and from a network
  path. On macOS, and on Linux without a runtime folder, each user has their own engine socket
  and log, and a PID file left by an earlier engine is not trusted. `uninstall.sh` refuses to
  run through a link. Opening a file that cannot be read leaves the open video as it was.
- **Also fixed.** On Windows, each person logged in to a computer gets their own tracking
  engine instead of sharing (and stopping) one: starting or closing RIPPLE no longer ends the
  engine of another account, and an engine says whose it is even when another account's
  program started it. The installer asks before it closes a RIPPLE that is still open. The Cell Tracking Challenge export runs in the background with
  progress and Cancel. A stored optical flow is written whole or not at all, and one that does
  not match the video's frames is refused. Compressed TIFF stacks are read frame by frame for
  RIPTIDE instead of being loaded whole. The video export no longer offers a quality setting
  that had no effect.
- **Less memory for long videos.** The video export reads and writes one frame at a time
  instead of loading the whole video, and an AVI is kept as it is stored when RIPTIDE reads it.
- **Trims count for the whole video in clips.** A track trimmed (or ended) in one clip ends
  there in the other clips, in the statistics and in every export; a point deleted on the
  frame two clips share is deleted in both.
- **The rich CSV keeps every anchor exactly**, and survives being saved again by a spreadsheet.
- **Working copies left next to a video** by a RIPPLE that was killed are removed the next time
  the video is opened, and the help says how large the activity log gets.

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
