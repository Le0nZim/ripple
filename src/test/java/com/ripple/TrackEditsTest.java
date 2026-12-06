package com.ripple;

import org.junit.jupiter.api.Test;

import java.awt.Point;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class TrackEditsTest {

    private static Map<Integer, Point> line(int first, int last, int y) {
        Map<Integer, Point> points = new HashMap<>();
        for (int f = first; f <= last; f++) {
            points.put(f, new Point(f, y));
        }
        return points;
    }

    private static TrackEdits.Piece piece(int first, int last, int y, int... anchorFrames) {
        List<Anchor> anchors = new ArrayList<>();
        for (int f : anchorFrames) {
            anchors.add(new Anchor(f, f, y));
        }
        List<int[]> occlusions = new ArrayList<>();
        return new TrackEdits.Piece(line(first, last, y), anchors, occlusions, null);
    }

    @Test
    void cutKeepsOnlyTheFramesInRange() {
        TrackEdits.Piece track = piece(0, 9, 5, 0, 4, 9);
        track.occlusions.add(new int[]{3, 6, 1});
        TrackEdits.Piece head = TrackEdits.cut(track, 0, 4);
        assertEquals(5, head.points.size());
        assertEquals(List.of(0, 4), head.anchors.stream().map(a -> a.frame).toList());
        assertArrayEquals(new int[]{3, 4, 1}, head.occlusions.get(0));
        assertArrayEquals(new int[]{0, 4}, head.range);
        TrackEdits.Piece tail = TrackEdits.cut(track, 5, 9);
        assertEquals(List.of(9), tail.anchors.stream().map(a -> a.frame).toList());
        assertArrayEquals(new int[]{5, 6, 1}, tail.occlusions.get(0));
        assertEquals(10, track.points.size(), "the original track is not changed");
    }

    @Test
    void trackerOutputIsLimitedToTheTrackRange() {
        Map<Integer, Point> tracked = line(0, 99, 1);
        assertEquals(41, TrackEdits.withinRange(tracked, new int[]{20, 60}).size());
        assertSame(tracked, TrackEdits.withinRange(tracked, null));
        assertEquals(100, tracked.size());
    }

    @Test
    void joinAppendsTheLaterTrackAndAnchorsBothEnds() {
        TrackEdits.Piece a = piece(0, 9, 1, 0);
        TrackEdits.Piece b = piece(15, 20, 2, 20);
        TrackEdits.Piece joined = TrackEdits.join(a, b);
        assertEquals(16, joined.points.size(), "frames 10-14 wait for tracking");
        assertFalse(joined.points.containsKey(12));
        assertEquals(List.of(0, 9, 15, 20), joined.anchors.stream().map(x -> x.frame).toList());
        assertArrayEquals(new int[]{0, 20}, joined.range);
        assertThrows(IllegalArgumentException.class, () -> TrackEdits.join(b, a));
        assertThrows(IllegalArgumentException.class, () -> TrackEdits.join(a, piece(9, 12, 3)));
    }

    @Test
    void swapExchangesEverythingFromTheFrameOn() {
        TrackEdits.Piece a = piece(0, 9, 1, 0, 8);
        TrackEdits.Piece b = piece(0, 9, 2, 1, 7);
        TrackEdits.Piece[] swapped = TrackEdits.swapFrom(a, b, 5, 99);
        assertEquals(1, swapped[0].points.get(4).y);
        assertEquals(2, swapped[0].points.get(5).y);
        assertEquals(2, swapped[1].points.get(4).y);
        assertEquals(1, swapped[1].points.get(9).y);
        assertEquals(List.of(0, 7), swapped[0].anchors.stream().map(x -> x.frame).toList());
        assertEquals(List.of(1, 8), swapped[1].anchors.stream().map(x -> x.frame).toList());
    }

    @Test
    void daughtersFollowTheEndOfTheirMother() {
        Map<String, String> parents = new LinkedHashMap<>();
        parents.put("Track10", "Track3");
        parents.put("Track4", "Track3");
        parents.put("Track5", "Track1");
        assertEquals(List.of("Track4", "Track10"), TrackEdits.daughters(parents, "Track3"));
        TrackEdits.moveDaughters(parents, "Track3", "Track9");
        assertEquals("Track9", parents.get("Track4"));
        assertEquals("Track9", parents.get("Track10"));
        assertEquals("Track1", parents.get("Track5"));
    }

    @Test
    void lineageLoopsAreDetected() {
        Map<String, String> parents = new HashMap<>();
        parents.put("Track2", "Track1");
        parents.put("Track3", "Track2");
        assertTrue(TrackEdits.wouldLoop(parents, "Track1", "Track3"));
        assertTrue(TrackEdits.wouldLoop(parents, "Track1", "Track1"));
        assertFalse(TrackEdits.wouldLoop(parents, "Track4", "Track3"));
    }

    @Test
    void fullyAnchoredTracksAreRecognised() {
        List<Anchor> anchors = new ArrayList<>();
        for (int f = 3; f <= 6; f++) {
            anchors.add(new Anchor(f, 0, 0));
        }
        assertTrue(TrackEdits.fullyAnchored(anchors, 3, 6));
        assertFalse(TrackEdits.fullyAnchored(anchors, 3, 7));
        assertArrayEquals(new int[]{3, 6}, TrackEdits.frameSpan(line(3, 6, 0)));
        assertNull(TrackEdits.frameSpan(new HashMap<>()));
    }
}
