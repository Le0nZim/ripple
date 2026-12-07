# RIPPLE activity log

RIPPLE records how a person annotates: every action, how they move through the video, what
was on the screen at each moment, every version of every track, and the cursor over the
video. The record serves two purposes:

1. **Measuring annotation**: how long it takes, where people hesitate, how much each
   correction changes a track.
2. **Teaching software to annotate**: each action can be paired with what the annotator
   saw and with the track before and after it, which is the material behaviour cloning
   and agent training need.

The log stays on the annotator's computer unless they export it (Tools › Annotation
activity › Export all sessions). This page describes the files, every event and field,
and the studies behind each choice. Users find a shorter description in Help › Activity Log.

## Files

One folder per annotator ID, one subfolder per session (one run of RIPPLE):

| OS | Folder |
|---|---|
| Windows | `%LOCALAPPDATA%\RIPPLE\activity\<annotator>\<date_time_id>\` |
| macOS | `~/Library/Application Support/RIPPLE/activity/<annotator>/<date_time_id>/` |
| Linux | `$XDG_DATA_HOME/ripple/activity/...` (default `~/.local/share/ripple/activity/...`) |

| File | Content |
|---|---|
| `session.json` | schema version, session UUID, annotator ID, self-reported experience, actor (`human`, or another value set with `-Dripple.actor=...` for agent runs), start and end time, RIPPLE version and commit, OS, Java, screen size and scale, the tracking settings, `pointer_logged` (whether the cursor was recorded when the session started), totals |
| `events.jsonl` | one event per line, flushed line by line (a crash loses at most one line) |
| `tracks.jsonl` | one track revision per line |
| `pointer.csv` | cursor samples over the video: `t_ms,frame,kind,x,y` |

Coordinates are pixels of the video as displayed in RIPPLE (the working copy when a video
was opened compressed). `point_added` events carry `scale_x` and `scale_y`: multiply by
them for pixels of the original file.

## Events

Every line has the same envelope:

| Field | Meaning |
|---|---|
| `v` | schema version (1) |
| `seq` | 1, 2, 3, ... without gaps within a session |
| `t_ms` | milliseconds since the session started (monotonic clock, 0.1 ms resolution) |
| `utc` | wall-clock time, ISO 8601 |
| `type` | event type (below) |
| `actor` | `human` unless set otherwise |
| `data` | the event's own fields (below) |
| `state` | what was on the screen when it happened (below) |

`state` holds `frame` (0-based), `track` (the selected track, if any), `zoom` (screen pixels
per image pixel), `pan_x`, `pan_y`, `view_w`, `view_h` (canvas size in screen pixels), `roi`
(the part of the image in view: x0, y0, x1, y1 in image pixels), `display_min`,
`display_max` (the intensity window, when set) and `clip` (in a split video).

Frames are 0-based everywhere in the log (RIPPLE shows them 1-based).

| `type` | `data` fields | When |
|---|---|---|
| `session_start`, `session_end` | `reason` | RIPPLE starts or exits, or recording is turned on or off |
| `video_opened` | `file`, `dir_hash`, `name`, `width`, `height`, `working_width`, `working_height`, `frames`, `calibration`, `fingerprint` | a video is opened |
| `flow_ready` | `method`, `source` (computed or loaded); for computed flow also `downsample` (text) and `ms` | optical flow is ready |
| `frame_changed` | `from`, `to`, `via` (`slider`, `step`, `goto`, `suggestion`, `review`, `anchor`, `table`, `tutorial`, `other`) | the frame on screen changes (not logged frame by frame during playback) |
| `playback` | `state` (`started`, `stopped`, `ended`), `fps` | playback starts or stops; with `state.frame` this gives the span played |
| `view_changed` | `action` (`zoom`, `pan`) | zoom or pan |
| `display_changed` | `min`, `max` | brightness and contrast, once the annotator stops adjusting |
| `track_created` | `track` | + New Track |
| `track_selected` | `track`, `previous`, `via` | a track is selected |
| `point_added` | `kind` (`seed` or `correction`), `track`, `frame`, `x`, `y`, `scale_x`, `scale_y`, `anchors`, `multi_seed`, `style`; for corrections also `estimate_x`, `estimate_y` (where the track was), `error_px` (distance from it), `replaced` (an existing anchor on that frame was moved), `local` | a click on the video |
| `track_updated` | `track`, `operation` (`propagation`, `correction`, `local_correction`, `batch`), `frames`, `frames_moved`, `mean_shift_px`, `max_shift_px`, `anchors`, `ms` (engine time) | RIPPLE has re-fitted a track |
| `suggestion_shown`, `suggestion_followed` | `track`, `target` (frame) | RIPPLE suggests a frame to check; the annotator goes there |
| `review_jump` | `kind` (a sentence for the user, such as "Track1 gap at frame 12", with the frame counted from 1), `direction`, `track`, `target` | jump to the next anchor, gap or flagged frame |
| `occlusion_saved` | `track`, `segments` | hidden (occluded) frames are marked |
| `trim_applied` | `track`, `start`, `end` | a track is trimmed |
| `track_edited` | `operation` (`divide`, `split`, `join`, `swap`, `unlink`), `track`, and `frame`, `daughters`, `new_track`, `joined`, `other` or `mother` as they apply | a cell division or a link between tracks is edited |
| `track_completed` | `track`, `time_ms`, `occluded_frames`, `batch` | ✓ (the annotator says the track is done) |
| `track_resumed` | `track`, `had_occlusions` | a completed track is reopened |
| `tracks_deleted` | `tracks`, `all` | tracks are deleted |
| `label_set`, `note_set` | `track`, `label`; `track`, `chars` | a label or note changes (note text is not logged) |
| `undo`, `redo` | `operation` (what was undone or redone) | undo or redo |
| `annotations_saved` | `file`, `dir_hash`, `format`, `content`, `tracks` | tracks are saved |
| `annotations_imported` | `tracks`; for tracks from another tracker also `format` (`trackmate`, `ctc`, `table`; `autosave` for a restored autosave) and `mother_links` | tracks are imported |
| `exported` | `kind`, `file`, `dir_hash`, ... | TrackMate, CTC (`file` is then the name of the folder written to), NumPy or activity export |
| `setting_changed` | `key`, `from`, `to` | a tracking setting changes |
| `clip_switched` | `clip` | another clip of a split video is opened |
| `focus` | `state` (`gained`, `lost`); `delay_ms` on `lost` | RIPPLE becomes or stops being the active window. `lost` is written only after RIPPLE has had no active window for `delay_ms` (1 s), so its own dialogs opening and closing do not count; the focus actually went `delay_ms` before the event |
| `help_opened` | `topic` | Help opens |
| `tutorial` | `action`, `step` | the interactive tutorial (filter these sessions out of training data) |

File paths never appear: `file` is the file name and `dir_hash` the first 12 hex digits of
the SHA-256 of the folder path. `fingerprint` identifies the video's content: SHA-256 of its
size, first MiB and last MiB.

## Track revisions

After every event that can change tracks, RIPPLE compares each track with its last revision
and writes the ones that changed:

```json
{"seq": 41, "track": "Track3", "rev": 6, "n": 240, "frames": [0, 1, ...], "x": [...], "y": [...], "hidden": [57, 58]}
```

`seq` is the event that caused the revision; a deleted track gets `{"seq": ..., "track": ...,
"rev": ..., "deleted": true}`. The track as it was before any event `k` is its last revision
with `seq < k`, so the state before and after every action can be rebuilt without screen
recordings. The outcome of a click is the revision written by the `track_updated` that
follows it.

## Common measures

- **Active time**: add the gaps between consecutive events and cursor samples that are no
  longer than an idle limit, leaving out time between `focus` lost and gained. RIPPLE's
  window uses 60 s; tools differ (CVAT 100 s, V7 60 s, Labelbox and Supervisely 5 min), so
  the raw times are kept.
- **Correction error**: `error_px` of `point_added` corrections; its effect on the whole
  track: `mean_shift_px`, `max_shift_px` and `frames_moved` of the next `track_updated`.
- **Hesitation**: time from arriving on a frame (`frame_changed`) to the next click, after
  dividing by the annotator's own median (people differ in speed).
- **Order of work**: the sequence of `frame_changed.to` values with their `via`, and the
  frames of corrections; Tools › Annotation activity draws it.
- **Suggestions**: `suggestion_followed` / `suggestion_shown`, and whether a correction
  followed on the suggested frame.
- **Per track**: active time while the track was selected, corrections, frames edited,
  time to `track_completed`.

## Reading the logs

`src/main/python/ripple_activity.py` (standard library only):

```python
import ripple_activity as ra

for folder in ra.find_sessions("~/.local/share/ripple/activity"):
    session = ra.load_session(folder)
    for step in session.steps():   # every action that changes a track
        step.event                 # the action (type, data, seq, t_ms)
        step.state                 # what was on the screen
        step.before, step.after    # the track before, and after RIPPLE re-fitted it
```

`session.track_at(track, seq)`, `session.navigation()` and `session.pointer()` give the
track at any moment, the frame changes and the cursor samples.

## Privacy and consent

- Recording is on by default and local only. Annotators see what is recorded on the first
  start (the welcome card, or a one-time notice after an update) and can turn it off, or
  leave out the cursor, in Tools › Annotation activity.
- Annotators are identified by a random ID (`annotator-xxxxxx`), which they can replace
  with a code from their lab. Keep the list linking codes to people separate from the logs.
- No file paths, note texts or screen captures are recorded.
- Exporting shows what the files contain and asks the annotator to look through them first.
- When logs are collected for research, tell annotators what is recorded and why (including
  training annotation software) and ask for their consent; ethics review may be needed.
  The studies below that collected such data all did this.

## Why these fields

The fields follow what earlier studies of annotation found worth recording:

- **Corrections and their effect.** Click positions relative to the current estimate, and
  how much each click changes the result, predict annotation quality without ground truth
  (Benenson et al., CVPR 2019); real clicks are not where simulated annotators put them
  (Antonov et al., *RClicks*, NeurIPS 2024). Interactive video benchmarks charge both human
  and engine time (Caelles et al., DAVIS 2018). SAM 2's data engine measured time per frame,
  share of frames edited and clicks per edited frame (Ravi et al., ICLR 2025).
- **Navigation and order.** Annotators choose frames worse than an automatic schedule, and
  jumping around the timeline costs time (Kuznetsova et al., WACV 2021); the worst frame is
  not always the most useful one to correct (Yin et al., CVPR 2021). Timestamped event logs
  of play, zoom, pan and edits explain where video annotation time goes (Rechkemmer et al.,
  HCOMP 2023). PathTrack recorded the cursor following objects during playback (Manen et al.,
  ICCV 2017).
- **What the annotator saw.** Zoom, pan and display window were logged with gaze in REFLACX
  (Bigolin Lanfredi et al., *Scientific Data* 2022); viewport logs alone located the regions
  pathologists studied (Mercan et al., *J. Digital Imaging* 2016).
- **Every revision, mistakes and undos kept.** Annotation platforms keep the history of each
  annotation (Label Studio; CVAT's event log). Agents learn to recover only from data that
  contains mistakes and their fixes (Qin et al., *UI-TARS*, 2025; Chandok & Park, ICML 2026).
  State should be captured before each action to avoid leaking the future (Wang et al.,
  *OpenCUA*, NeurIPS 2025).
- **One JSON line per event** with monotonic and wall-clock time, as in OpenAI's VPT data
  (Baker et al., NeurIPS 2022). Point tracking annotation with optical-flow assistance, the
  closest workflow to RIPPLE's, is described in TAP-Vid (Doersch et al., NeurIPS 2022).
- **Idle time.** CVAT, Labelbox, V7, Encord and Supervisely all exclude idle time but use
  different limits, so RIPPLE keeps raw times and focus changes.

### References

- Antonov et al. RClicks: Realistic Click Simulation for Benchmarking Interactive Segmentation. NeurIPS 2024. https://arxiv.org/abs/2410.11722
- Baker et al. Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos. NeurIPS 2022. https://arxiv.org/abs/2206.11795
- Benenson, Popov, Ferrari. Large-scale interactive object segmentation with human annotators. CVPR 2019. https://arxiv.org/abs/1903.10830
- Bigolin Lanfredi et al. REFLACX, a dataset of reports and eye-tracking data for localization of abnormalities in chest x-rays. Scientific Data 9:350, 2022. https://doi.org/10.1038/s41597-022-01441-z
- Caelles et al. The 2018 DAVIS Challenge on Video Object Segmentation. arXiv:1803.00557. https://arxiv.org/abs/1803.00557
- Chandok, Park. A Systematic Study of Behavioral Cloning for Scientific Data Annotation. ICML 2026. https://arxiv.org/abs/2606.07568
- CVAT documentation: Analytics and monitoring. https://docs.cvat.ai/docs/administration/community/advanced/analytics/
- Doersch et al. TAP-Vid: A Benchmark for Tracking Any Point in a Video. NeurIPS 2022. https://arxiv.org/abs/2211.03726
- Kuznetsova et al. Efficient video annotation with visual interpolation and frame selection guidance. WACV 2021. https://arxiv.org/abs/2012.12554
- Label Studio: Annotation history. https://api.labelstud.io/api-reference/api-reference/annotation-history/list
- Manen, Gygli, Dai, Van Gool. PathTrack: Fast Trajectory Annotation with Path Supervision. ICCV 2017. https://arxiv.org/abs/1703.02437
- Mercan et al. Localization of Diagnostically Relevant Regions of Interest in Whole Slide Images. Journal of Digital Imaging 29:496–506, 2016. https://doi.org/10.1007/s10278-016-9873-1
- Qin et al. UI-TARS: Pioneering Automated GUI Interaction with Native Agents. arXiv 2025. https://arxiv.org/abs/2501.12326
- Ravi et al. SAM 2: Segment Anything in Images and Videos. ICLR 2025. https://arxiv.org/abs/2408.00714
- Rechkemmer, Williams, Lease, Li. Characterizing Time Spent in Video Object Tracking Annotation Tasks. HCOMP 2023. https://rechkamy.github.io/papers/HCOMP23.pdf
- Wang et al. OpenCUA: Open Foundations for Computer-Use Agents. NeurIPS 2025. https://arxiv.org/abs/2508.09123
- Yin et al. Learning to Recommend Frame for Interactive Video Object Segmentation in the Wild. CVPR 2021. https://arxiv.org/abs/2103.10391
