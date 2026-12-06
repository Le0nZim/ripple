package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ActivityStatsTest {

    private final List<JSONObject> events = new ArrayList<>();

    private void add(double seconds, String type, int frame, String track, Object... data) {
        JSONObject d = new JSONObject();
        for (int i = 0; i + 1 < data.length; i += 2) {
            d.put((String) data[i], data[i + 1]);
        }
        JSONObject state = new JSONObject().put("frame", frame);
        if (track != null) {
            state.put("track", track);
        }
        events.add(new JSONObject().put("t_ms", seconds * 1000).put("type", type).put("data", d).put("state", state));
    }

    @Test
    void activeTimeLeavesOutPausesAndOtherPrograms() {
        add(0, "session_start", 0, null);
        add(10, "frame_changed", 1, "T1", "via", "slider", "to", 1);
        add(20, "frame_changed", 2, "T1", "via", "step", "to", 2);
        add(200, "frame_changed", 3, "T1", "via", "step", "to", 3);       // 180 s pause: idle
        add(206, "focus", 3, "T1", "state", "lost", "delay_ms", 1000);  // recorded after 1 s of grace
        add(225, "focus", 3, "T1", "state", "gained");                    // 20 s in another program
        add(230, "frame_changed", 4, "T2", "via", "goto", "to", 4);
        ActivityStats s = ActivityStats.compute(events, new long[0], 60_000);
        assertEquals(10 + 10 + 5 + 5, s.activeSeconds, 1e-9);
        assertEquals(230, s.wallSeconds, 1e-9);
        // 0-10 s had no track selected; 10-20, 200-205 and 225-230 s had T1.
        assertEquals(20, s.tracks.get("T1").activeSeconds, 1e-9, "time goes to the track selected at the time");
        assertTrue(s.navigationSummary().startsWith("arrow keys 50%"), s.navigationSummary());
    }

    @Test
    void cursorMovementCountsAsActivity() {
        add(0, "session_start", 0, null);
        add(100, "frame_changed", 1, null, "via", "slider", "to", 1);
        long[] pointer = new long[11];
        for (int i = 0; i <= 10; i++) {
            pointer[i] = 40_000 + i * 5_000;  // moving the cursor from 40 s to 90 s
        }
        ActivityStats s = ActivityStats.compute(events, pointer, 60_000);
        assertEquals(40 + 50 + 10, s.activeSeconds, 1e-9);
    }

    @Test
    void countsClicksCorrectionsAndPlaybackSpans() {
        add(0, "track_created", 0, "T1", "track", "T1");
        add(1, "point_added", 0, "T1", "kind", "seed", "track", "T1", "frame", 0);
        add(5, "playback", 0, "T1", "state", "started");
        add(9, "playback", 40, "T1", "state", "stopped");
        add(12, "point_added", 40, "T1", "kind", "correction", "track", "T1", "frame", 40, "error_px", 6.0);
        add(15, "point_added", 20, "T1", "kind", "correction", "track", "T1", "frame", 20, "error_px", 2.0);
        add(16, "point_added", 25, "T1", "kind", "correction", "track", "T1", "frame", 25, "error_px", JSONObject.NULL);
        add(17, "undo", 25, "T1", "operation", "Add correction");
        add(20, "track_completed", 25, "T1", "track", "T1");
        add(21, "tracks_deleted", 25, null, "tracks", new JSONArray().put("T9").put("T8"));
        ActivityStats s = ActivityStats.compute(events, null, 60_000);
        assertEquals(1, s.seeds);
        assertEquals(3, s.corrections);
        assertEquals(4.0, s.medianCorrectionError(), 1e-9, "corrections without an estimate are not averaged");
        assertEquals(1, s.undos);
        assertEquals(1, s.tracksCompleted);
        assertEquals(2, s.tracksDeleted);
        assertTrue(s.framesVisited.size() >= 41, "frames passed during playback count as viewed");
        ActivityStats.TrackRow row = s.tracks.get("T1");
        assertEquals(3, row.corrections);
        assertEquals(20, row.completedAt, 1e-9);
        assertEquals(List.of("seed", "correction", "correction", "correction", "undo", "complete"),
            s.marks.stream().map(m -> m.kind).collect(java.util.stream.Collectors.toList()));
        assertEquals(40, s.maxFrame);
    }

    @Test
    void readableDurations() {
        assertEquals("45 s", ActivityStats.duration(45));
        assertEquals("12 min 5 s", ActivityStats.duration(725));
        assertEquals("1 h 3 min", ActivityStats.duration(3790));
    }
}
