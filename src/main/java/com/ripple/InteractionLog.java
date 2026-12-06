package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import javax.swing.SwingUtilities;
import java.awt.Point;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;

/**
 * Records how the annotator works, so that sessions can be measured, replayed and
 * used to train annotation agents (Help &gt; Activity log describes every field).
 *
 * <p>A session folder holds:
 * <ul>
 *   <li>{@code session.json}: annotator ID, software, screen and settings; totals at the end.</li>
 *   <li>{@code events.jsonl}: one action per line, with the view state at that moment
 *       (frame, selected track, zoom, visible region, display range).</li>
 *   <li>{@code tracks.jsonl}: every revision of every track (the whole trajectory after
 *       each change), tied to the event that caused it, so the state before and after any
 *       action can be rebuilt.</li>
 *   <li>{@code pointer.csv}: the cursor over the video, at most about 30 samples a second.</li>
 * </ul>
 *
 * <p>Nothing leaves the computer. File paths are reduced to the file name plus a hash of
 * the folder. Files are written on a background thread and flushed line by line, so a
 * crash loses at most the line being written. Frames passed during playback are not
 * logged one by one: the playback start and stop events carry the span.
 */
public final class InteractionLog implements AnnotationEvents.Listener {

    public static final int SCHEMA_VERSION = 1;
    /** Cursor moves closer together than this are not recorded (about 30 per second). */
    static final long POINTER_INTERVAL_MS = 33;
    /** Events kept in memory for the activity view (the files keep everything). */
    static final int MEMORY_LIMIT = 200_000;

    /** Events after which the tracks may have changed (and are compared with the last revision). */
    private static final Set<String> TRACK_CHANGING = new HashSet<>(Arrays.asList(
        AnnotationEvents.Type.VIDEO_OPENED, AnnotationEvents.Type.TRACK_CREATED, AnnotationEvents.Type.POINT_ADDED,
        AnnotationEvents.Type.TRACK_UPDATED, AnnotationEvents.Type.TRIM_APPLIED, AnnotationEvents.Type.OCCLUSION_SAVED,
        AnnotationEvents.Type.TRACK_EDITED,
        AnnotationEvents.Type.TRACK_COMPLETED, AnnotationEvents.Type.TRACK_RESUMED, AnnotationEvents.Type.TRACKS_DELETED,
        AnnotationEvents.Type.UNDO, AnnotationEvents.Type.REDO, AnnotationEvents.Type.ANNOTATIONS_IMPORTED,
        AnnotationEvents.Type.CLIP_SWITCHED));

    /** What the log reads from the window; called on the Swing thread. */
    public interface Host {
        /** Every track: id to (frame to point), in the coordinates of the displayed video. */
        Map<String, Map<Integer, Point>> tracks();

        /** Frames in which a track's object is hidden (occluded); empty when none. */
        Set<Integer> hiddenFrames(String trackId);
    }

    private final File dir;
    private final String sessionId;
    private final String actor;
    private final Host host;
    private final JSONObject session;
    private final long startNanos = System.nanoTime();
    private final ExecutorService writer = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "ripple-activity-log");
        t.setDaemon(true);
        return t;
    });
    private final Thread shutdownHook = new Thread(this::close, "ripple-activity-log-close");

    // Written by the writer thread only.
    private BufferedWriter eventsOut;
    private BufferedWriter tracksOut;
    private BufferedWriter pointerOut;

    // Guarded by this.
    private long seq;
    private int revisionCount;
    private int pointerCount;
    private long lastPointerMs = Long.MIN_VALUE / 2;
    private final List<JSONObject> memory = new ArrayList<>();
    private long[] pointerTimes = new long[1024];
    private int pointerTimesSize;

    // Swing thread only.
    private final Map<String, Integer> trackHashes = new HashMap<>();
    private final Map<String, Integer> revisions = new HashMap<>();

    private volatile boolean closed;

    private InteractionLog(File dir, String sessionId, String actor, JSONObject session, Host host) {
        this.dir = dir;
        this.sessionId = sessionId;
        this.actor = actor;
        this.session = session;
        this.host = host;
    }

    /**
     * Starts a session in a new folder: root/annotator/date_time_id. The extra fields in
     * info (software, system, settings) go into session.json.
     */
    public static InteractionLog start(File root, String annotator, JSONObject info, Host host) throws IOException {
        String id = UUID.randomUUID().toString();
        String stamp = DateTimeFormatter.ofPattern("yyyy-MM-dd_HH-mm-ss", Locale.ROOT)
            .withZone(ZoneId.systemDefault()).format(Instant.now());
        File dir = new File(new File(root, safeName(annotator)), stamp + "_" + id.substring(0, 8));
        Files.createDirectories(dir.toPath());
        String actor = System.getProperty("ripple.actor", "human");
        JSONObject session = new JSONObject();
        session.put("schema", SCHEMA_VERSION);
        session.put("session", id);
        session.put("annotator", annotator);
        session.put("actor", actor);
        session.put("started_utc", Instant.now().toString());
        if (info != null) {
            for (String key : info.keySet()) {
                session.put(key, info.get(key));
            }
        }
        InteractionLog log = new InteractionLog(dir, id, actor, session, host);
        log.open();
        return log;
    }

    private void open() throws IOException {
        eventsOut = Files.newBufferedWriter(new File(dir, "events.jsonl").toPath(), StandardCharsets.UTF_8,
            StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        tracksOut = Files.newBufferedWriter(new File(dir, "tracks.jsonl").toPath(), StandardCharsets.UTF_8,
            StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        pointerOut = Files.newBufferedWriter(new File(dir, "pointer.csv").toPath(), StandardCharsets.UTF_8,
            StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        pointerOut.write("t_ms,frame,kind,x,y\n");
        pointerOut.flush();
        writeSession();
        try {
            Runtime.getRuntime().addShutdownHook(shutdownHook);
        } catch (IllegalStateException alreadyShuttingDown) {
            // Nothing to protect.
        }
    }

    public File folder() {
        return dir;
    }

    public String sessionId() {
        return sessionId;
    }

    public boolean isClosed() {
        return closed;
    }

    // ------------------------------------------------------------------
    // Recording
    // ------------------------------------------------------------------

    @Override
    public void onEvent(AnnotationEvents.Event e) {
        if (closed) {
            return;
        }
        boolean playbackFrame = AnnotationEvents.Type.FRAME_CHANGED.equals(e.type)
            && "playback".equals(e.data.optString("via"));
        long eventSeq = -1;
        if (!playbackFrame) {
            String videoPath = AnnotationEvents.Type.VIDEO_OPENED.equals(e.type) ? e.data.optString("path", null) : null;
            JSONObject line = new JSONObject();
            line.put("v", SCHEMA_VERSION);
            line.put("t_ms", Math.round((e.nanos - startNanos) / 1e5) / 10.0);
            line.put("utc", Instant.ofEpochMilli(e.timeMs).toString());
            line.put("type", e.type);
            line.put("actor", actor);
            line.put("data", withoutPaths(e.data));
            line.put("state", new JSONObject(e.state.toString()));
            synchronized (this) {
                // Numbered and queued together, so the file is in sequence order.
                eventSeq = ++seq;
                line.put("seq", eventSeq);
                remember(new JSONObject(line.toString()));
                submit(() -> {
                    if (videoPath != null) {
                        line.getJSONObject("data").put("fingerprint", fingerprint(new File(videoPath)));
                    }
                    writeLine(eventsOut, line.toString());
                });
            }
        }
        if (eventSeq > 0 && TRACK_CHANGING.contains(e.type)) {
            long cause = eventSeq;
            if (SwingUtilities.isEventDispatchThread()) {
                recordTrackChanges(cause);
            } else {
                SwingUtilities.invokeLater(() -> recordTrackChanges(cause));
            }
        }
        if (AnnotationEvents.Type.SESSION_END.equals(e.type)) {
            close();
        }
    }

    /** A cursor sample over the video: kind is move, drag, enter or exit; x and y in image pixels. */
    public void pointer(String kind, int frame, double x, double y) {
        if (closed) {
            return;
        }
        long ms = (System.nanoTime() - startNanos) / 1_000_000;
        boolean move = "move".equals(kind) || "drag".equals(kind);
        synchronized (this) {
            if (move && ms - lastPointerMs < POINTER_INTERVAL_MS) {
                return;
            }
            lastPointerMs = ms;
            pointerCount++;
            if (pointerTimesSize == pointerTimes.length) {
                pointerTimes = Arrays.copyOf(pointerTimes, pointerTimes.length * 2);
            }
            pointerTimes[pointerTimesSize++] = ms;
        }
        String line = ms + "," + frame + "," + kind + "," + oneDecimal(x) + "," + oneDecimal(y);
        submit(() -> writeLine(pointerOut, line));
    }

    /** Compares every track with its last revision and writes the ones that changed. */
    private void recordTrackChanges(long cause) {
        if (closed) {
            return;
        }
        Map<String, Map<Integer, Point>> all;
        try {
            all = host.tracks();
        } catch (RuntimeException ex) {
            return;
        }
        List<String> lines = new ArrayList<>();
        Set<String> present = new HashSet<>();
        for (Map.Entry<String, Map<Integer, Point>> entry : new TreeMap<>(all).entrySet()) {
            String id = entry.getKey();
            present.add(id);
            Map<Integer, Point> points = entry.getValue();
            Set<Integer> hidden = host.hiddenFrames(id);
            int hash = 31 * (points == null ? 0 : points.hashCode()) + (hidden == null ? 0 : hidden.hashCode());
            Integer previous = trackHashes.put(id, hash);
            if (previous != null && previous == hash) {
                continue;
            }
            lines.add(revision(cause, id, points, hidden).toString());
        }
        for (String id : new ArrayList<>(trackHashes.keySet())) {
            if (!present.contains(id)) {
                trackHashes.remove(id);
                JSONObject gone = new JSONObject();
                gone.put("seq", cause);
                gone.put("track", id);
                gone.put("rev", revisions.merge(id, 1, Integer::sum));
                gone.put("deleted", true);
                lines.add(gone.toString());
            }
        }
        if (lines.isEmpty()) {
            return;
        }
        synchronized (this) {
            revisionCount += lines.size();
        }
        submit(() -> {
            for (String line : lines) {
                writeLine(tracksOut, line);
            }
        });
    }

    private JSONObject revision(long cause, String id, Map<Integer, Point> points, Set<Integer> hidden) {
        JSONObject r = new JSONObject();
        r.put("seq", cause);
        r.put("track", id);
        r.put("rev", revisions.merge(id, 1, Integer::sum));
        JSONArray frames = new JSONArray();
        JSONArray xs = new JSONArray();
        JSONArray ys = new JSONArray();
        if (points != null) {
            for (Map.Entry<Integer, Point> p : new TreeMap<>(points).entrySet()) {
                if (p.getValue() != null) {
                    frames.put(p.getKey());
                    xs.put(p.getValue().x);
                    ys.put(p.getValue().y);
                }
            }
        }
        r.put("n", frames.length());
        r.put("frames", frames);
        r.put("x", xs);
        r.put("y", ys);
        List<Integer> hiddenSorted = hidden == null ? new ArrayList<>() : new ArrayList<>(hidden);
        hiddenSorted.sort(null);
        r.put("hidden", new JSONArray(hiddenSorted));
        return r;
    }

    private void remember(JSONObject line) {
        memory.add(line);
        if (memory.size() > MEMORY_LIMIT) {
            memory.subList(0, memory.size() - MEMORY_LIMIT).clear();
        }
    }

    // ------------------------------------------------------------------
    // Reading back (for the activity view)
    // ------------------------------------------------------------------

    /** The events of this session so far (the most recent ones if there were very many). */
    public synchronized List<JSONObject> eventsSoFar() {
        return new ArrayList<>(memory);
    }

    /** Times (ms since the session started) of the recorded cursor samples. */
    public synchronized long[] pointerTimes() {
        return Arrays.copyOf(pointerTimes, pointerTimesSize);
    }

    public synchronized int eventCount() {
        return (int) seq;
    }

    // ------------------------------------------------------------------
    // Closing
    // ------------------------------------------------------------------

    /** Writes the totals into session.json and closes the files. Safe to call twice. */
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        synchronized (this) {
            JSONObject totals = new JSONObject();
            totals.put("events", seq);
            totals.put("track_revisions", revisionCount);
            totals.put("pointer_samples", pointerCount);
            session.put("totals", totals);
        }
        session.put("ended_utc", Instant.now().toString());
        submit(() -> {
            writeSession();
            for (BufferedWriter w : new BufferedWriter[]{eventsOut, tracksOut, pointerOut}) {
                try {
                    w.close();
                } catch (IOException ignored) {
                    // Already reported by the write that failed.
                }
            }
        });
        writer.shutdown();
        try {
            writer.awaitTermination(5, TimeUnit.SECONDS);
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
        }
        if (Thread.currentThread() != shutdownHook) {
            try {
                Runtime.getRuntime().removeShutdownHook(shutdownHook);
            } catch (IllegalStateException alreadyShuttingDown) {
                // The hook is running or about to; close() is idempotent.
            }
        }
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    private void submit(Runnable task) {
        try {
            writer.execute(task);
        } catch (RejectedExecutionException closedAlready) {
            // Writes after close are dropped.
        }
    }

    private void writeLine(BufferedWriter out, String line) {
        try {
            out.write(line);
            out.write('\n');
            out.flush();
        } catch (IOException e) {
            System.err.println("[RIPPLE] Activity log: could not write to " + dir + ": " + e.getMessage());
        }
    }

    private void writeSession() {
        File target = new File(dir, "session.json");
        File temp = new File(dir, "session.json.tmp");
        try {
            String text;
            synchronized (this) {
                text = session.toString(2);
            }
            Files.writeString(temp.toPath(), text + "\n", StandardCharsets.UTF_8);
            Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException e) {
            try {
                Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
            } catch (IOException again) {
                System.err.println("[RIPPLE] Activity log: could not write session.json: " + again.getMessage());
            }
        }
    }

    /**
     * A copy of the event fields with every file path ("path" or "..._path") replaced by
     * the file name, plus a short hash of its folder, so logs can be shared without
     * revealing folder names.
     */
    static JSONObject withoutPaths(JSONObject data) {
        JSONObject copy = new JSONObject(data.toString());
        for (String key : new ArrayList<>(copy.keySet())) {
            if ((key.equals("path") || key.endsWith("_path")) && copy.get(key) instanceof String) {
                File file = new File(copy.getString(key));
                String prefix = key.equals("path") ? "" : key.substring(0, key.length() - "path".length());
                copy.remove(key);
                copy.put(prefix + "file", file.getName());
                File parent = file.getAbsoluteFile().getParentFile();
                copy.put(prefix + "dir_hash", parent == null ? "" : shortHash(parent.getPath()));
            }
        }
        return copy;
    }

    /**
     * Identifies a video without reading all of it: SHA-256 of its size, first MiB and
     * last MiB. "" when the file cannot be read.
     */
    static String fingerprint(File file) {
        try (RandomAccessFile in = new RandomAccessFile(file, "r")) {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            long size = in.length();
            md.update(Long.toString(size).getBytes(StandardCharsets.US_ASCII));
            byte[] buffer = new byte[1 << 20];
            int n = in.read(buffer);
            if (n > 0) {
                md.update(buffer, 0, n);
            }
            if (size > 2L * buffer.length) {
                in.seek(size - buffer.length);
                n = in.read(buffer);
                if (n > 0) {
                    md.update(buffer, 0, n);
                }
            }
            return hex(md.digest());
        } catch (IOException | NoSuchAlgorithmException e) {
            return "";
        }
    }

    static String shortHash(String text) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return hex(md.digest(text.getBytes(StandardCharsets.UTF_8))).substring(0, 12);
        } catch (NoSuchAlgorithmException e) {
            return Integer.toHexString(text.hashCode());
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    static String safeName(String name) {
        String clean = name == null ? "" : name.trim().replaceAll("[^A-Za-z0-9._-]+", "_");
        return clean.isEmpty() || clean.startsWith(".") ? "annotator" : clean;
    }

    private static String oneDecimal(double v) {
        return Double.isFinite(v) ? String.format(Locale.ROOT, "%.1f", v) : "";
    }
}
