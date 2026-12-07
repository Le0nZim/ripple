package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.swing.SwingUtilities;
import java.awt.Point;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class InteractionLogTest {

    private final Map<String, Map<Integer, Point>> tracks = new HashMap<>();
    private final Map<String, Set<Integer>> hidden = new HashMap<>();

    private InteractionLog.Host host() {
        return new InteractionLog.Host() {
            @Override
            public Map<String, Map<Integer, Point>> tracks() {
                return tracks;
            }

            @Override
            public Set<Integer> hiddenFrames(String trackId) {
                return hidden.getOrDefault(trackId, Collections.emptySet());
            }
        };
    }

    private static List<JSONObject> readLines(File file) throws Exception {
        List<JSONObject> out = new ArrayList<>();
        for (String line : Files.readAllLines(file.toPath(), StandardCharsets.UTF_8)) {
            if (!line.isBlank()) {
                out.add(new JSONObject(line));
            }
        }
        return out;
    }

    @Test
    void recordsASessionThatCanBeReplayed(@TempDir Path root) throws Exception {
        Path videoDir = Files.createDirectories(root.resolve("private lab folder"));
        File video = videoDir.resolve("mouse 7.tif").toFile();
        Files.write(video.toPath(), new byte[5000]);
        AnnotationEvents events = new AnnotationEvents();
        int[] frame = {0};
        events.setStateProvider(() -> new JSONObject().put("frame", frame[0]).put("track", "Track1"));
        JSONObject info = new JSONObject().put("software", new JSONObject().put("version", "test"));
        InteractionLog log = InteractionLog.start(root.resolve("activity").toFile(), "lab code/7", info, host());
        events.addListener(log);

        SwingUtilities.invokeAndWait(() -> {
            events.emit(AnnotationEvents.Type.SESSION_START, "reason", "test");
            events.emit(AnnotationEvents.Type.VIDEO_OPENED, "path", video.getAbsolutePath(), "frames", 10);
            tracks.put("Track1", new HashMap<>());
            events.emit(AnnotationEvents.Type.TRACK_CREATED, "track", "Track1");
            Map<Integer, Point> t = new HashMap<>();
            for (int f = 0; f < 10; f++) {
                t.put(f, new Point(10 + f, 20));
            }
            tracks.put("Track1", t);
            events.emit(AnnotationEvents.Type.TRACK_UPDATED, "track", "Track1", "operation", "propagation");
            for (int f = 1; f <= 5; f++) {
                frame[0] = f;
                events.emit(AnnotationEvents.Type.FRAME_CHANGED, "from", f - 1, "to", f, "via", "playback");
            }
            frame[0] = 6;
            events.emit(AnnotationEvents.Type.FRAME_CHANGED, "from", 5, "to", 6, "via", "slider");
            // Nothing about the tracks changed: no new revision.
            events.emit(AnnotationEvents.Type.TRACK_COMPLETED, "track", "Track1");
            hidden.put("Track1", new HashSet<>(List.of(3, 4)));
            events.emit(AnnotationEvents.Type.OCCLUSION_SAVED, "track", "Track1");
            tracks.remove("Track1");
            events.emit(AnnotationEvents.Type.TRACKS_DELETED, "tracks", new JSONArray().put("Track1"));
        });
        long loopStart = System.nanoTime();
        for (int i = 0; i < 50; i++) {
            log.pointer("move", 6, 12.25, 20.0);  // usually within a few ms: kept as one sample
        }
        long loopMs = (System.nanoTime() - loopStart) / 1_000_000;
        log.pointer("exit", 6, 99.0, 20.0);
        SwingUtilities.invokeAndWait(() -> events.emit(AnnotationEvents.Type.SESSION_END, "reason", "exit"));
        assertTrue(log.isClosed());

        File dir = log.folder();
        assertEquals("lab_code_7", dir.getParentFile().getName(), "annotator ID made safe for a folder name");

        List<JSONObject> lines = readLines(new File(dir, "events.jsonl"));
        List<String> types = new ArrayList<>();
        for (int i = 0; i < lines.size(); i++) {
            JSONObject e = lines.get(i);
            assertEquals(i + 1, e.getLong("seq"), "events are numbered without gaps");
            for (String key : new String[]{"v", "t_ms", "utc", "type", "actor", "data", "state"}) {
                assertTrue(e.has(key), key + " missing in " + e);
            }
            types.add(e.getString("type"));
        }
        assertEquals(List.of("session_start", "video_opened", "track_created", "track_updated", "frame_changed",
            "track_completed", "occlusion_saved", "tracks_deleted", "session_end"), types,
            "frames passed during playback are not logged one by one");
        JSONObject opened = lines.get(1).getJSONObject("data");
        assertEquals("mouse 7.tif", opened.getString("file"));
        assertFalse(opened.has("path"));
        assertFalse(lines.get(1).toString().contains("private lab folder"), "no folder names in the log");
        assertEquals(12, opened.getString("dir_hash").length());
        assertEquals(64, opened.getString("fingerprint").length());

        List<JSONObject> revisions = readLines(new File(dir, "tracks.jsonl"));
        assertEquals(4, revisions.size(), revisions.toString());
        assertEquals(0, revisions.get(0).getInt("n"), "the new, empty track");
        JSONObject full = revisions.get(1);
        assertEquals(4, full.getLong("seq"), "tied to the track_updated event");
        assertEquals(10, full.getInt("n"));
        assertEquals(19, full.getJSONArray("x").getInt(9));
        assertEquals(List.of(3, 4), revisions.get(2).getJSONArray("hidden").toList());
        assertTrue(revisions.get(3).getBoolean("deleted"));
        assertEquals(4, revisions.get(3).getInt("rev"));

        List<String> pointer = Files.readAllLines(new File(dir, "pointer.csv").toPath());
        assertEquals("t_ms,frame,kind,x,y", pointer.get(0));
        // At most one move per 33 ms is kept, however fast the computer writes them.
        long moves = pointer.stream().filter(line -> line.contains(",move,")).count();
        assertTrue(moves >= 1 && moves <= 2 + loopMs / InteractionLog.POINTER_INTERVAL_MS,
            "rapid moves are thinned to about 30 per second (" + loopMs + " ms for 50 moves): " + pointer);
        assertEquals(moves + 2, pointer.size(), pointer.toString());
        assertTrue(pointer.get(1).endsWith(",6,move,12.3,20.0") || pointer.get(1).endsWith(",6,move,12.2,20.0"),
            pointer.get(1));
        assertTrue(pointer.get(pointer.size() - 1).endsWith(",6,exit,99.0,20.0"), pointer.toString());

        JSONObject session = new JSONObject(Files.readString(new File(dir, "session.json").toPath()));
        assertEquals(InteractionLog.SCHEMA_VERSION, session.getInt("schema"));
        assertEquals("lab code/7", session.getString("annotator"));
        assertEquals("test", session.getJSONObject("software").getString("version"));
        assertNotNull(session.optString("ended_utc", null));
        assertEquals(9, session.getJSONObject("totals").getInt("events"));
        assertEquals(4, session.getJSONObject("totals").getInt("track_revisions"));
        assertEquals(moves + 1, session.getJSONObject("totals").getInt("pointer_samples"), "the moves kept and the exit");
        assertEquals(9, log.eventsSoFar().size());
    }

    @Test
    void eventsAfterCloseAreIgnoredAndCloseIsSafeTwice(@TempDir Path root) throws Exception {
        InteractionLog log = InteractionLog.start(root.toFile(), "a", new JSONObject(), host());
        AnnotationEvents events = new AnnotationEvents();
        events.addListener(log);
        events.emit(AnnotationEvents.Type.UNDO, "operation", "x");
        log.close();
        log.close();
        events.emit(AnnotationEvents.Type.REDO, "operation", "x");
        log.pointer("move", 0, 1, 1);
        assertEquals(1, readLines(new File(log.folder(), "events.jsonl")).size());
    }

    @Test
    void pathsAreReducedToFileNames() {
        JSONObject data = new JSONObject().put("path", "/home/someone/secret/video.tif")
            .put("output_path", "/home/someone/out/tracks.xml").put("frames", 3);
        JSONObject clean = InteractionLog.withoutPaths(data);
        assertEquals("video.tif", clean.getString("file"));
        assertEquals("tracks.xml", clean.getString("output_file"));
        assertTrue(clean.has("output_dir_hash"));
        assertEquals(3, clean.getInt("frames"));
        assertFalse(clean.toString().contains("someone"));
        assertTrue(data.has("path"), "the event itself is not changed (other listeners read it)");
    }
}
