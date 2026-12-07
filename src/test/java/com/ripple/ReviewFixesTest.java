package com.ripple;

import org.json.JSONObject;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.Point;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Checks for defects found in the review of December 2026. */
class ReviewFixesTest {

    @Test
    void rippleCsvFilesOfBothKindsAreReadByRipple() {
        String rich = "# RIPPLE_META: format_type=rich; total_frames=3\n"
            + "track_id,frame,x,y,is_anchor\nTrack1,0,1,2,true\n";
        String trajectories = "\uFEFF# RIPPLE_META: format_type=trajectories; total_frames=3\n"
            + "track_id,frame,x,y\nTrack1,0,1,2\n";
        String other = "TRACK_ID,FRAME,POSITION_X,POSITION_Y\n1,0,1.5,2.5\n";
        assertTrue(VideoAnnotationTool.isRippleCsv(rich));
        assertTrue(VideoAnnotationTool.isRippleCsv(trajectories));
        assertFalse(VideoAnnotationTool.isRippleCsv(other));
        assertFalse(VideoAnnotationTool.isRippleCsv("# a comment\nid,t,x,y\n1,0,1,2\n"));
    }

    @Test
    void filesOfThisUserAreRecognised(@TempDir Path dir) throws Exception {
        File mine = Files.write(dir.resolve("cells_compressed_1700000000000.tif"), new byte[4]).toFile();
        String owner = Files.getOwner(mine.toPath()).getName();
        // Windows may give files of administrators to the Administrators group: then nothing is removed.
        boolean expected = owner.substring(owner.lastIndexOf('\\') + 1).equalsIgnoreCase(System.getProperty("user.name"));
        assertEquals(expected, VideoAnnotationTool.ownedByCurrentUser(mine));
        if (!System.getProperty("os.name", "").toLowerCase(java.util.Locale.ROOT).contains("win")) {
            assertTrue(VideoAnnotationTool.ownedByCurrentUser(mine));
        }
        assertFalse(VideoAnnotationTool.ownedByCurrentUser(dir.resolve("missing.tif").toFile()));
    }

    @Test
    void ctcExportReportsEachMarkerImage(@TempDir Path dir) throws Exception {
        Map<Integer, java.awt.Point> points = new HashMap<>();
        for (int f = 0; f < 6; f++) {
            points.put(f, new java.awt.Point(10 + f, 12));
        }
        List<Integer> reported = new ArrayList<>();
        CtcFormat.write(dir.toFile(), List.of(new CtcFormat.Output("Track1", points, null, null)), 32, 32, 6, 2,
            null, reported::add);
        assertEquals(List.of(0, 1, 2, 3, 4, 5), reported);
    }

    @TempDir
    Path dir;

    @Test
    void aFailedSaveLeavesTheOldFile() throws Exception {
        File target = dir.resolve("tracks.json").toFile();
        Files.write(target.toPath(), "old".getBytes(StandardCharsets.UTF_8));
        assertThrows(IOException.class, () -> SafeFiles.replace(target, file -> {
            Files.write(file.toPath(), "half".getBytes(StandardCharsets.UTF_8));
            throw new IOException("disk full");
        }));
        assertEquals("old", new String(Files.readAllBytes(target.toPath()), StandardCharsets.UTF_8));
        SafeFiles.write(target, "new".getBytes(StandardCharsets.UTF_8));
        assertEquals("new", new String(Files.readAllBytes(target.toPath()), StandardCharsets.UTF_8));
        assertEquals(1, dir.toFile().list().length, "no temporary file stays behind");
    }

    @Test
    void videoNamesThatLookLikeNumbersStayText() throws IOException {
        JSONObject request = TrackingServerClient.requestFromArgs(List.of(
            "track_seed", "--tiff", "007.tif", "--video-name", "007", "--output-dir", "1e5",
            "--seed-x", "12", "--use-blob-detection", "false"));
        assertEquals("007", request.get("video_name"));
        assertEquals("007.tif", request.get("video_path"));
        assertEquals("1e5", request.get("output_path"));
        assertEquals(12L, ((Number) request.get("seed_x")).longValue());
        assertEquals(false, request.get("use_blob_detection"));
        assertEquals("true", TrackingServerClient.requestFromArgs(List.of("track_seed", "--video-name", "true"))
            .get("video_name"));
    }

    @Test
    void aSmallValueInAColumnOfLargeOnesIsNotShownAsZero() {
        int decimals = TableFormat.decimals(List.of(1500.0, 0.4, 0.04));
        assertEquals("1500", TableFormat.format(1500.0, decimals));
        assertEquals("0.40", TableFormat.format(0.4, decimals));
        assertEquals("0.040", TableFormat.format(0.04, decimals));
        assertEquals("0", TableFormat.format(0.0, decimals));
        assertEquals("3", TableFormat.format(2.5, decimals));
    }

    @Test
    void aScaleInPixelsOrFramesIsNoCalibration() {
        Calibration pixels = new Calibration(0.65, "px", 0.5, "frame");
        assertFalse(pixels.hasSpace());
        assertFalse(pixels.hasTime());
        assertEquals(1.0, pixels.pixelSize);
        assertEquals(1.0, pixels.frameInterval);
        assertEquals(1.0, new Calibration(0.65, null, 1, null).pixelSize);
        Calibration real = new Calibration(0.65, "micron", 2.5, "sec");
        assertTrue(real.hasSpace());
        assertEquals(0.65, real.pixelSize);
        assertEquals(2.5, real.frameInterval);
    }

    @Test
    void closeTracksAreTheSameAsWithEveryPairCompared() {
        Random random = new Random(7);
        Map<String, Map<Integer, Point>> tracks = new HashMap<>();
        List<String> ids = new ArrayList<>();
        for (int i = 0; i < 60; i++) {
            Map<Integer, Point> points = new HashMap<>();
            int x = random.nextInt(120);
            int y = random.nextInt(120);
            for (int f = random.nextInt(5); f < 30; f++) {
                x += random.nextInt(5) - 2;
                y += random.nextInt(5) - 2;
                points.put(f, new Point(x, y));
            }
            String id = "Track" + (i + 1);
            tracks.put(id, points);
            ids.add(id);
        }
        TrackMeasurements.Checks checks = new TrackMeasurements.Checks();
        checks.closeDistancePixels = 6;
        double scaleX = 1.5;
        double scaleY = 1.0;
        List<String> expected = new ArrayList<>();
        for (int a = 0; a < ids.size(); a++) {
            for (int b = a + 1; b < ids.size(); b++) {
                int run = 0;
                for (int f = 0; f <= 30; f++) {
                    Point pa = tracks.get(ids.get(a)).get(f);
                    Point pb = tracks.get(ids.get(b)).get(f);
                    boolean close = pa != null && pb != null
                        && TrackMeasurements.distance(pa, pb, scaleX, scaleY) < checks.closeDistancePixels;
                    if (close) {
                        run++;
                    } else if (run > 0) {
                        expected.add(ids.get(a) + "|" + ids.get(b) + "|" + (f - run) + "|" + run);
                        run = 0;
                    }
                }
            }
        }
        List<String> found = new ArrayList<>();
        for (TrackMeasurements.Issue issue : TrackMeasurements.closeTracks(ids, tracks, null, scaleX, scaleY, checks)) {
            found.add(issue.trackId + "|" + issue.otherTrackId + "|" + issue.frame + "|" + issue.frames);
        }
        assertFalse(expected.isEmpty());
        assertEquals(expected, found);
    }

    @Test
    void mergedSettingsKeepCharactersOutsideLatin1() throws IOException {
        // The app saves a folder named in Greek as Unicode escapes; the merged file must too.
        String user = "ui.recent.videos=C\\:\\\\Users\\\\\\u039B\\u03B5\\u03C9\\\\cells.tif\nflow.method=dis_fast\n";
        String merged = UserConfigMerger.merge("flow.method=dis\n", user, "flow.method=dis\ncorrection.method=riptide\n");
        assertTrue(merged.chars().allMatch(c -> c < 128), merged);
        java.util.Properties read = UserConfigMerger.parse(merged);
        assertEquals("C:\\Users\\\u039B\u03B5\u03C9\\cells.tif", read.getProperty("ui.recent.videos"));
        assertEquals("dis_fast", read.getProperty("flow.method"));
        assertEquals("riptide", read.getProperty("correction.method"));
    }

    @Test
    void aRequestThatStallsEndsWithAnErrorInsteadOfWaitingForEver() {
        java.util.concurrent.CompletableFuture<String> never = new java.util.concurrent.CompletableFuture<>();
        IOException stalled = assertThrows(IOException.class, () -> SourceArchiveUpdater.within(never, 1, "The download"));
        assertTrue(stalled.getMessage().contains("did not finish"), stalled.getMessage());
        assertTrue(never.isCancelled());
    }

    @Test
    void theSharedFrameDoesNotBringBackDeletedOrTrimmedTracks() throws Exception {
        VideoBatchStore.ClipSnapshot neighbour = new VideoBatchStore.ClipSnapshot();
        for (String id : List.of("Track1", "Track2", "Track3")) {
            Map<Integer, Point> points = new HashMap<>();
            points.put(100, new Point(7, 7));
            neighbour.tracks.put(id, points);
        }
        VideoBatchStore.ClipSnapshot clip = new VideoBatchStore.ClipSnapshot();
        clip.deleted.add("Track1");                      // deleted in this clip only
        clip.trimRange.put("Track2", new int[]{0, 50});  // trimmed to end before the shared frame
        Map<Integer, Point> own = new HashMap<>();
        own.put(40, new Point(1, 1));
        clip.tracks.put("Track2", own);
        VideoBatchStore.syncOverlapSnapshots(neighbour, clip, 100);
        assertFalse(clip.tracks.containsKey("Track1"));
        assertFalse(clip.tracks.get("Track2").containsKey(100));
        assertEquals(new Point(7, 7), clip.tracks.get("Track3").get(100));

        // Lineage and the deletions of a clip are kept in its file.
        clip.parents.put("Track3", "Track2");
        File file = dir.resolve("clip.json").toFile();
        VideoBatchStore.save(file, clip, "cells", null, 200);
        VideoBatchStore.ClipSnapshot read = VideoBatchStore.load(file);
        assertEquals("Track2", read.parents.get("Track3"));
        assertTrue(read.deleted.contains("Track1"));
    }

    @Test
    void aTrackCompletedTwiceIsOneCompletedTrack() {
        List<JSONObject> events = new ArrayList<>();
        events.add(event(0, "session_start", null));
        events.add(event(1, "track_completed", "Track1", "track", "Track1"));
        events.add(event(5, "track_completed", "Track1", "track", "Track1"));
        events.add(event(6, "track_completed", "Track2", "track", "Track2"));
        assertEquals(2, ActivityStats.compute(events, null, 60_000).tracksCompleted);
    }

    @Test
    void anotherUsersEngineOnThePortIsPassedOver() throws Exception {
        try (java.nio.channels.ServerSocketChannel alice = java.nio.channels.ServerSocketChannel.open()) {
            alice.bind(new java.net.InetSocketAddress("127.0.0.1", 0));
            int alicePort = ((java.net.InetSocketAddress) alice.getLocalAddress()).getPort();
            Thread engine = new Thread(() -> {
                while (true) {
                    try (java.nio.channels.SocketChannel connection = alice.accept()) {
                        java.nio.ByteBuffer buffer = java.nio.ByteBuffer.allocate(4096);
                        while (connection.read(buffer) >= 0) {
                            buffer.clear();
                        }
                        connection.write(java.nio.ByteBuffer.wrap(
                            "{\"status\": \"ok\", \"message\": \"pong\", \"user\": \"alice\"}\n".getBytes(StandardCharsets.UTF_8)));
                    } catch (IOException closed) {
                        return;
                    }
                }
            });
            engine.setDaemon(true);
            engine.start();
            int freePort;
            try (java.net.ServerSocket probe = new java.net.ServerSocket(0)) {
                freePort = probe.getLocalPort();
            }
            int[] ports = {alicePort, freePort};
            assertEquals(freePort, TrackingServerClient.pickTcpPort("127.0.0.1", ports, "bob"),
                "bob does not take alice's engine");
            assertEquals(alicePort, TrackingServerClient.pickTcpPort("127.0.0.1", ports, "Alice"),
                "alice finds her own engine again");
        }
    }

    @Test
    void batchRepliesCarryTheFrameToCheckForEachTrack() {
        JSONObject reply = new JSONObject("{\"status\":\"ok\",\"per_track\":[{\"track_id\":\"Track1\",\"suggested_frame\":10},"
            + "{\"track_id\":\"Track2\"}]}");
        Map<String, Integer> frames = BatchTracking.suggestedFrames(reply);
        assertEquals(10, frames.get("Track1"));
        assertFalse(frames.containsKey("Track2"));
    }

    private static JSONObject event(double seconds, String type, String selected, Object... data) {
        JSONObject d = new JSONObject();
        for (int i = 0; i + 1 < data.length; i += 2) {
            d.put((String) data[i], data[i + 1]);
        }
        JSONObject state = new JSONObject().put("frame", 0);
        if (selected != null) {
            state.put("track", selected);
        }
        return new JSONObject().put("t_ms", seconds * 1000).put("type", type).put("data", d).put("state", state);
    }

    @Test
    void timeAfterSelectingATrackBelongsToThatTrack() {
        List<JSONObject> events = new ArrayList<>();
        events.add(event(0, "session_start", null));
        events.add(event(1, "frame_changed", "Track1", "via", "step", "to", 1));
        // The state of an event is the one before it: Track1 is still selected in it.
        events.add(event(2, "track_selected", "Track1", "track", "Track2"));
        events.add(event(22, "frame_changed", "Track2", "via", "step", "to", 2));
        ActivityStats stats = ActivityStats.compute(events, null, 60_000);
        assertEquals(20.0, stats.tracks.get("Track2").activeSeconds, 0.01);
        assertEquals(1.0, stats.tracks.get("Track1").activeSeconds, 0.01);
    }

    @Test
    void theStatisticsAreThoseOfTheVideoThatIsOpen() {
        List<JSONObject> events = new ArrayList<>();
        events.add(event(0, "session_start", null));
        events.add(event(1, "video_opened", null, "frames", 500));
        events.add(event(2, "frame_changed", "Track1", "via", "slider", "to", 400));
        events.add(event(30, "video_opened", null, "frames", 100));
        events.add(event(31, "frame_changed", "Track1", "via", "slider", "to", 10));
        ActivityStats stats = ActivityStats.compute(events, new long[]{1500, 30500}, 60_000);
        assertFalse(stats.framesVisited.contains(400), "frames of the first video are not counted for the second");
        assertTrue(stats.maxFrame <= 100);
    }
}
