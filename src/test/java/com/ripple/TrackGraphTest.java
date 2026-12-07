package com.ripple;

import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

class TrackGraphTest {

    private static TrackGraph chain(TrackGraph g, long firstId, int firstFrame, int count, double x, double y) {
        for (int i = 0; i < count; i++) {
            g.addNode(firstId + i, firstFrame + i, x + i, y);
            if (i > 0) {
                g.addEdge(firstId + i - 1, firstId + i);
            }
        }
        return g;
    }

    @Test
    void aChainOfLinksIsOneTrack() {
        TrackGraph.Result r = chain(new TrackGraph(), 10, 3, 5, 100, 50).toTracks();
        assertEquals(1, r.tracks.size());
        TrackGraph.Track t = r.tracks.get(0);
        assertEquals(5, t.points.size());
        assertEquals(3, t.points.firstKey());
        assertEquals(7, t.points.lastKey());
        assertArrayEquals(new double[]{102, 50}, t.points.get(5));
        assertEquals(-1, t.parent);
        assertEquals(0, r.divisions);
        assertEquals(0, r.gapFrames);
    }

    @Test
    void aLinkAcrossFramesWithoutADetectionKeepsOneTrack() {
        TrackGraph g = new TrackGraph();
        g.addNode(1, 0, 10, 10);
        g.addNode(2, 1, 11, 10);
        g.addNode(3, 5, 15, 10);
        g.addEdge(1, 2);
        g.addEdge(2, 3);
        TrackGraph.Result r = g.toTracks();
        assertEquals(1, r.tracks.size());
        assertEquals(3, r.tracks.get(0).points.size());
        assertEquals(3, r.gapFrames);
    }

    @Test
    void aDivisionEndsTheTrackAndStartsOneTrackPerPart() {
        TrackGraph g = chain(new TrackGraph(), 1, 0, 3, 50, 50);       // frames 0..2
        chain(g, 10, 3, 4, 40, 50);                                    // first part, frames 3..6
        chain(g, 20, 3, 2, 60, 50);                                    // second part, frames 3..4
        g.addEdge(3, 10);
        g.addEdge(3, 20);
        TrackGraph.Result r = g.toTracks();
        assertEquals(3, r.tracks.size());
        assertEquals(1, r.divisions);
        assertEquals(2, r.tracks.get(0).points.lastKey());
        assertEquals(-1, r.tracks.get(0).parent);
        assertEquals(0, r.tracks.get(1).parent);
        assertEquals(0, r.tracks.get(2).parent);
        assertEquals(3, r.tracks.get(1).points.firstKey());
        assertEquals(3, r.tracks.get(2).points.firstKey());
    }

    @Test
    void aTrackMayDivideIntoMoreThanTwo() {
        TrackGraph g = chain(new TrackGraph(), 1, 0, 2, 50, 50);
        for (int part = 0; part < 3; part++) {
            chain(g, 10 + 10 * part, 2, 2, 30 + 20 * part, 50);
            g.addEdge(2, 10 + 10 * part);
        }
        TrackGraph.Result r = g.toTracks();
        assertEquals(4, r.tracks.size());
        assertEquals(1, r.divisions);
        for (int i = 1; i < 4; i++) {
            assertEquals(0, r.tracks.get(i).parent);
        }
    }

    @Test
    void whereTwoTracksMergeTheNearerOneContinues() {
        TrackGraph g = chain(new TrackGraph(), 1, 0, 3, 10, 10);      // ends at (12, 10) on frame 2
        chain(g, 10, 0, 3, 40, 10);                                   // ends at (42, 10) on frame 2
        chain(g, 20, 3, 3, 14, 10);                                   // starts at (14, 10) on frame 3
        g.addEdge(12, 20);                                            // the far track comes first in the file
        g.addEdge(3, 20);
        TrackGraph.Result r = g.toTracks();
        assertEquals(2, r.tracks.size());
        assertEquals(1, r.mergesCut);
        assertEquals(0, r.divisions);
        TrackGraph.Track near = r.tracks.get(0);
        TrackGraph.Track far = r.tracks.get(1);
        assertEquals(6, near.points.size());
        assertArrayEquals(new double[]{10, 10}, near.points.get(0));
        assertEquals(3, far.points.size());
        assertEquals(2, far.points.lastKey());
    }

    @Test
    void linksThatCannotBeFollowedAreDropped() {
        TrackGraph g = new TrackGraph();
        g.addNode(1, 0, 0, 0);
        g.addNode(2, 1, 1, 0);
        g.addNode(3, 1, 9, 9);
        g.addEdge(2, 1);     // written backwards: still a link from frame 0 to frame 1
        g.addEdge(2, 3);     // same frame
        g.addEdge(1, 99);    // unknown detection
        g.addEdge(1, 2);     // the first link again
        TrackGraph.Result r = g.toTracks();
        assertEquals(2, r.linksDropped);
        assertEquals(2, r.tracks.size());
        assertEquals(2, r.tracks.get(0).points.size());
        assertEquals(1, r.tracks.get(1).points.size());
    }

    @Test
    void aSecondDetectionWithTheSameIdIsLeftOut() {
        TrackGraph g = new TrackGraph();
        g.addNode(1, 0, 0, 0);
        g.addNode(1, 1, 5, 5);
        assertEquals(1, g.nodeCount());
        assertEquals(1, g.duplicateNodes());
    }

    private static TreeMap<Integer, double[]> run(int first, int last, double x) {
        TreeMap<Integer, double[]> points = new TreeMap<>();
        for (int f = first; f <= last; f++) {
            points.put(f, new double[]{x, f});
        }
        return points;
    }

    @Test
    void numberedTracksKeepTheirNumbersAndTheirDivisions() {
        Map<Long, TreeMap<Integer, double[]>> points = new LinkedHashMap<>();
        points.put(7L, run(0, 4, 10));
        points.put(8L, run(5, 9, 5));
        points.put(9L, run(5, 9, 15));
        Map<Long, Long> parents = new HashMap<>();
        parents.put(8L, 7L);
        parents.put(9L, 7L);
        TrackGraph.Result r = TrackGraph.fromTracks(points, parents).toTracks();
        assertEquals(3, r.tracks.size());
        assertEquals(1, r.divisions);
        assertEquals(7L, r.tracks.get(0).label);
        assertEquals(8L, r.tracks.get(1).label);
        assertEquals(9L, r.tracks.get(2).label);
        assertEquals(0, r.tracks.get(1).parent);
        assertEquals(0, r.tracks.get(2).parent);
    }

    @Test
    void aTrackWithOneSuccessorIsTheSameObjectAfterAGap() {
        // The Cell Tracking Challenge format writes an object that is hidden for
        // some frames as two tracks, the second naming the first as its parent.
        Map<Long, TreeMap<Integer, double[]>> points = new LinkedHashMap<>();
        points.put(1L, run(0, 3, 10));
        points.put(2L, run(6, 9, 12));
        Map<Long, Long> parents = new HashMap<>();
        parents.put(2L, 1L);
        TrackGraph.Result r = TrackGraph.fromTracks(points, parents).toTracks();
        assertEquals(1, r.tracks.size());
        assertEquals(0, r.divisions);
        assertEquals(1L, r.tracks.get(0).label);
        assertEquals(8, r.tracks.get(0).points.size());
        assertEquals(2, r.gapFrames);
    }

    @Test
    void aTrackThatGoesOnAfterAnotherSplitsOffIsCutAtThatFrame() {
        Map<Long, TreeMap<Integer, double[]>> points = new LinkedHashMap<>();
        points.put(1L, run(0, 9, 10));
        points.put(2L, run(5, 9, 20));
        Map<Long, Long> parents = new HashMap<>();
        parents.put(2L, 1L);
        TrackGraph.Result r = TrackGraph.fromTracks(points, parents).toTracks();
        assertEquals(3, r.tracks.size());
        assertEquals(1, r.divisions);
        assertEquals(4, r.tracks.get(0).points.lastKey());
        assertEquals(1L, r.tracks.get(0).label);
        // The rest of track 1 is a new track, so its number is free again.
        assertNull(r.tracks.get(1).label);
        assertEquals(2L, r.tracks.get(2).label);
        assertEquals(0, r.tracks.get(1).parent);
        assertEquals(0, r.tracks.get(2).parent);
    }

    @Test
    void parentsThatAreMissingOrStartLaterAreIgnored() {
        Map<Long, TreeMap<Integer, double[]>> points = new LinkedHashMap<>();
        points.put(1L, run(5, 9, 10));
        points.put(2L, run(0, 9, 20));
        Map<Long, Long> parents = new HashMap<>();
        parents.put(2L, 1L);     // the parent starts after the track
        parents.put(1L, 42L);    // not in the file
        TrackGraph.Result r = TrackGraph.fromTracks(points, parents).toTracks();
        assertEquals(2, r.tracks.size());
        assertEquals(-1, r.tracks.get(0).parent);
        assertEquals(-1, r.tracks.get(1).parent);
    }

    @Test
    void positionsScaleFromTheFilesUnitToPixels() {
        TrackGraph g = new TrackGraph();
        g.addNode(1, 0, 6.5, 13.0);
        g.addNode(2, 1, 650, 1300);
        g.scale(0.65, 1.3);
        TrackGraph.Result r = g.toTracks();
        assertArrayEquals(new double[]{10, 10}, r.tracks.get(0).points.get(0), 1e-9);
        assertEquals(0.5, g.shareInside(100, 100), 1e-9);
    }

    @Test
    void framesCountedFromOneAreShifted() {
        TrackGraph g = chain(new TrackGraph(), 1, 1, 4, 0, 0);
        assertArrayEquals(new int[]{1, 4}, g.frameSpan());
        assertEquals(-1, TrackImport.frameOffset(g.frameSpan(), 4));
        assertEquals(0, TrackImport.frameOffset(g.frameSpan(), 5));
        assertEquals(0, TrackImport.frameOffset(new int[]{0, 3}, 4));
        TrackGraph shifted = g.shiftedFrames(-1);
        assertArrayEquals(new int[]{0, 3}, shifted.frameSpan());
        assertEquals(1, shifted.toTracks().tracks.size());
    }
}
