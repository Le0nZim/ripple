package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Figures for the activity view, computed from a session's logged events: active time,
 * what the annotator clicked, how they moved through the video, and the effort per track.
 *
 * <p>Active time adds up the gaps between consecutive actions (events and cursor samples)
 * that are no longer than the idle limit, and leaves out time when RIPPLE was not the
 * active window. Annotation tools disagree on the limit (CVAT 100 s, V7 60 s, Labelbox and
 * Supervisely 5 min), which is why the log keeps raw times and this is computed afterwards.
 */
final class ActivityStats {

    static final long DEFAULT_IDLE_MS = 60_000;

    /** Effort on one track. */
    static final class TrackRow {
        final String track;
        double activeSeconds;
        int seeds;
        int corrections;
        final List<Double> errors = new ArrayList<>();
        final Set<Integer> framesVisited = new HashSet<>();
        double createdAt = Double.NaN;
        double completedAt = Double.NaN;

        TrackRow(String track) {
            this.track = track;
        }

        double medianError() {
            return median(errors);
        }
    }

    /** A point of the annotation timeline: when, which frame, and what happened. */
    static final class Mark {
        final double seconds;
        final int frame;
        final String kind;

        Mark(double seconds, int frame, String kind) {
            this.seconds = seconds;
            this.frame = frame;
            this.kind = kind;
        }
    }

    double wallSeconds;
    double activeSeconds;
    long idleLimitMs;
    int events;
    int seeds;
    int corrections;
    int undos;
    int redos;
    int tracksCreated;
    int tracksCompleted;
    int tracksDeleted;
    int saves;
    int suggestionsShown;
    int suggestionsFollowed;
    int playbacks;
    int maxFrame;
    final List<Double> correctionErrors = new ArrayList<>();
    /** Frame changes by how the annotator moved (slider, step, goto, playback, ...). */
    final Map<String, Integer> navigation = new TreeMap<>();
    final Set<Integer> framesVisited = new HashSet<>();
    final Map<String, TrackRow> tracks = new LinkedHashMap<>();
    /** The frame on screen over time. */
    final List<Mark> path = new ArrayList<>();
    /** Seeds, corrections, completions and undos, in order. */
    final List<Mark> marks = new ArrayList<>();

    private TrackRow row(String track) {
        return tracks.computeIfAbsent(track, TrackRow::new);
    }

    static ActivityStats compute(List<JSONObject> allEvents, long[] pointerMs, long idleMs) {
        // The numbers describe the video that is open: Track1 of an earlier video
        // of the same session is another track, and its frames are other frames.
        int from = 0;
        for (int i = 0; i < allEvents.size(); i++) {
            if (AnnotationEvents.Type.VIDEO_OPENED.equals(allEvents.get(i).optString("type"))) {
                from = i;
            }
        }
        List<JSONObject> events = allEvents.subList(from, allEvents.size());
        long since = events.isEmpty() ? 0 : Math.round(events.get(0).optDouble("t_ms", 0));
        ActivityStats s = new ActivityStats();
        s.idleLimitMs = idleMs;
        s.events = events.size();
        long[] pointer = pointerMs == null ? new long[0]
            : from == 0 ? pointerMs : Arrays.stream(pointerMs).filter(t -> t >= since).toArray();

        // When RIPPLE was not the active window.
        List<long[]> away = new ArrayList<>();
        long lostAt = -1;
        TreeMap<Long, String> selected = new TreeMap<>();
        Set<String> completedTracks = new HashSet<>();
        for (JSONObject e : events) {
            long t = Math.round(e.optDouble("t_ms", 0));
            if (AnnotationEvents.Type.FOCUS.equals(e.optString("type"))) {
                String state = data(e).optString("state");
                if ("lost".equals(state) && lostAt < 0) {
                    // Recorded after a grace period; the focus went delay_ms earlier.
                    lostAt = Math.max(0, t - data(e).optLong("delay_ms", 0));
                } else if ("gained".equals(state) && lostAt >= 0) {
                    away.add(new long[]{lostAt, t});
                    lostAt = -1;
                }
            }
            // The state of an event is the one before it: a selection takes effect with its own event.
            String track = state(e).optString("track", "");
            if (AnnotationEvents.Type.TRACK_SELECTED.equals(e.optString("type")) && data(e).has("track")) {
                track = data(e).optString("track", track);
            }
            selected.put(t, track);
        }
        if (lostAt >= 0) {
            away.add(new long[]{lostAt, Long.MAX_VALUE});
        }

        // Active time, overall and for the track selected at the time.
        long[] times = new long[events.size() + pointer.length];
        int k = 0;
        for (JSONObject e : events) {
            times[k++] = Math.round(e.optDouble("t_ms", 0));
        }
        for (long p : pointer) {
            times[k++] = p;
        }
        Arrays.sort(times);
        for (int i = 1; i < times.length; i++) {
            long a = times[i - 1];
            long b = times[i];
            long gap = b - a;
            if (gap <= 0 || gap > idleMs) {
                continue;
            }
            long active = gap - overlap(a, b, away);
            if (active <= 0) {
                continue;
            }
            s.activeSeconds += active / 1000.0;
            Map.Entry<Long, String> sel = selected.floorEntry(a);
            if (sel != null && !sel.getValue().isEmpty()) {
                s.row(sel.getValue()).activeSeconds += active / 1000.0;
            }
        }
        s.wallSeconds = times.length == 0 ? 0 : times[times.length - 1] / 1000.0;

        int playStart = -1;
        for (JSONObject e : events) {
            String type = e.optString("type");
            JSONObject data = data(e);
            JSONObject state = state(e);
            double t = e.optDouble("t_ms", 0) / 1000.0;
            int frame = state.optInt("frame", -1);
            String selectedTrack = state.optString("track", "");
            String track = data.optString("track", selectedTrack);
            if (frame >= 0) {
                s.framesVisited.add(frame);
                s.maxFrame = Math.max(s.maxFrame, frame);
                if (s.path.isEmpty() || s.path.get(s.path.size() - 1).frame != frame) {
                    s.path.add(new Mark(t, frame, "view"));
                }
                if (!selectedTrack.isEmpty()) {
                    s.row(selectedTrack).framesVisited.add(frame);
                }
            }
            switch (type) {
                case AnnotationEvents.Type.FRAME_CHANGED: {
                    s.navigation.merge(data.optString("via", "other"), 1, Integer::sum);
                    int to = data.optInt("to", -1);
                    if (to >= 0) {
                        s.framesVisited.add(to);
                        s.maxFrame = Math.max(s.maxFrame, to);
                    }
                    break;
                }
                case AnnotationEvents.Type.PLAYBACK:
                    if ("started".equals(data.optString("state"))) {
                        s.playbacks++;
                        s.navigation.merge("playback", 1, Integer::sum);
                        playStart = frame;
                    } else if (playStart >= 0 && frame >= 0) {
                        // Frames passed during playback are not logged one by one.
                        for (int f = Math.min(playStart, frame); f <= Math.max(playStart, frame); f++) {
                            s.framesVisited.add(f);
                        }
                        playStart = -1;
                    }
                    break;
                case AnnotationEvents.Type.POINT_ADDED: {
                    int at = data.optInt("frame", frame);
                    if ("seed".equals(data.optString("kind"))) {
                        s.seeds++;
                        if (!track.isEmpty()) {
                            s.row(track).seeds++;
                        }
                        s.marks.add(new Mark(t, at, "seed"));
                    } else if ("correction".equals(data.optString("kind"))) {
                        s.corrections++;
                        double err = data.optDouble("error_px", Double.NaN);
                        if (!track.isEmpty()) {
                            s.row(track).corrections++;
                        }
                        if (Double.isFinite(err)) {
                            s.correctionErrors.add(err);
                            if (!track.isEmpty()) {
                                s.row(track).errors.add(err);
                            }
                        }
                        s.marks.add(new Mark(t, at, "correction"));
                    }
                    break;
                }
                case AnnotationEvents.Type.TRACK_CREATED:
                    s.tracksCreated++;
                    if (!track.isEmpty()) {
                        s.row(track).createdAt = t;
                    }
                    break;
                case AnnotationEvents.Type.TRACK_COMPLETED:
                    // Completed, reopened and completed again is still one completed track.
                    if (track.isEmpty() || completedTracks.add(track)) {
                        s.tracksCompleted++;
                    }
                    if (!track.isEmpty()) {
                        s.row(track).completedAt = t;
                    }
                    s.marks.add(new Mark(t, Math.max(frame, 0), "complete"));
                    break;
                case AnnotationEvents.Type.TRACKS_DELETED: {
                    JSONArray deleted = data.optJSONArray("tracks");
                    s.tracksDeleted += deleted == null ? 1 : deleted.length();
                    break;
                }
                case AnnotationEvents.Type.UNDO:
                    s.undos++;
                    s.marks.add(new Mark(t, Math.max(frame, 0), "undo"));
                    break;
                case AnnotationEvents.Type.REDO:
                    s.redos++;
                    break;
                case AnnotationEvents.Type.ANNOTATIONS_SAVED:
                    s.saves++;
                    break;
                case AnnotationEvents.Type.SUGGESTION_SHOWN:
                    s.suggestionsShown++;
                    break;
                case AnnotationEvents.Type.SUGGESTION_FOLLOWED:
                    s.suggestionsFollowed++;
                    break;
                default:
                    break;
            }
        }
        return s;
    }

    double medianCorrectionError() {
        return median(correctionErrors);
    }

    /** Navigation counts as "slider 40%, arrow keys 35%, ..." (most used first). */
    String navigationSummary() {
        int total = navigation.values().stream().mapToInt(Integer::intValue).sum();
        if (total == 0) {
            return "none yet";
        }
        List<Map.Entry<String, Integer>> entries = new ArrayList<>(navigation.entrySet());
        entries.sort((a, b) -> b.getValue() - a.getValue());
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Integer> entry : entries) {
            if (sb.length() > 0) {
                sb.append(", ");
            }
            sb.append(navigationName(entry.getKey())).append(' ')
                .append(Math.round(100.0 * entry.getValue() / total)).append('%');
        }
        return sb.toString();
    }

    static String navigationName(String via) {
        switch (via) {
            case "slider": return "slider";
            case "step": return "arrow keys";
            case "goto": return "go to frame";
            case "playback": return "playback";
            case "suggestion": return "suggestions";
            case "review": return "review jumps";
            case "anchor": return "anchor jumps";
            case "table": return "tables";
            case "tutorial": return "tutorial";
            default: return via;
        }
    }

    /** "45 s", "12 min 5 s", "1 h 3 min". */
    static String duration(double seconds) {
        long s = Math.round(seconds);
        if (s < 60) {
            return s + " s";
        }
        if (s < 3600) {
            return (s / 60) + " min " + (s % 60) + " s";
        }
        return (s / 3600) + " h " + ((s % 3600) / 60) + " min";
    }

    static double median(List<Double> values) {
        if (values.isEmpty()) {
            return Double.NaN;
        }
        List<Double> sorted = new ArrayList<>(values);
        Collections.sort(sorted);
        int n = sorted.size();
        return n % 2 == 1 ? sorted.get(n / 2) : (sorted.get(n / 2 - 1) + sorted.get(n / 2)) / 2;
    }

    static String oneDecimal(double v) {
        return Double.isFinite(v) ? String.format(Locale.ROOT, "%.1f", v) : "";
    }

    private static long overlap(long a, long b, List<long[]> intervals) {
        long total = 0;
        for (long[] iv : intervals) {
            long lo = Math.max(a, iv[0]);
            long hi = Math.min(b, iv[1]);
            if (hi > lo) {
                total += hi - lo;
            }
        }
        return total;
    }

    private static JSONObject data(JSONObject e) {
        JSONObject d = e.optJSONObject("data");
        return d == null ? new JSONObject() : d;
    }

    private static JSONObject state(JSONObject e) {
        JSONObject s = e.optJSONObject("state");
        return s == null ? new JSONObject() : s;
    }
}
