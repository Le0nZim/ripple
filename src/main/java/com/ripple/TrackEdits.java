package com.ripple;

import java.awt.Point;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Frame-range edits on tracks: trimming, cutting a track in two, joining two
 * tracks and exchanging their ends. These are the operations behind Trim,
 * Divide (a cell division), Split, Join and Swap.
 *
 * A track here is its positions (frame to point), its anchors (the clicks the
 * tracker must pass through), its occlusion segments ({start, end, type}) and
 * its frame range ({first, last}, inclusive, 0-indexed), which RIPPLE keeps
 * after every update so that a trimmed track or the mother of a division does
 * not grow back. All methods copy what they return.
 */
final class TrackEdits {

    private TrackEdits() {
    }

    /** The data of one track that the edits move around. */
    static final class Piece {
        final Map<Integer, Point> points;
        final List<Anchor> anchors;
        final List<int[]> occlusions;
        /** {first, last} frame the track may cover, or null when it is not limited. */
        final int[] range;

        Piece(Map<Integer, Point> points, List<Anchor> anchors, List<int[]> occlusions, int[] range) {
            this.points = points == null ? new HashMap<>() : points;
            this.anchors = anchors == null ? new ArrayList<>() : anchors;
            this.occlusions = occlusions == null ? new ArrayList<>() : occlusions;
            this.range = range;
        }
    }

    /** {first, last} frame with a position, or null for an empty track. */
    static int[] frameSpan(Map<Integer, Point> points) {
        if (points == null || points.isEmpty()) {
            return null;
        }
        int first = Integer.MAX_VALUE;
        int last = Integer.MIN_VALUE;
        for (Integer frame : points.keySet()) {
            if (frame != null) {
                first = Math.min(first, frame);
                last = Math.max(last, frame);
            }
        }
        return first == Integer.MAX_VALUE ? null : new int[]{first, last};
    }

    /** Positions on frames first..last (inclusive), copied. */
    static Map<Integer, Point> points(Map<Integer, Point> points, int first, int last) {
        Map<Integer, Point> out = new HashMap<>();
        if (points != null) {
            for (Map.Entry<Integer, Point> e : points.entrySet()) {
                Integer frame = e.getKey();
                if (frame != null && e.getValue() != null && frame >= first && frame <= last) {
                    out.put(frame, new Point(e.getValue()));
                }
            }
        }
        return out;
    }

    /** Anchors on frames first..last (inclusive), copied and sorted by frame. */
    static List<Anchor> anchors(List<Anchor> anchors, int first, int last) {
        List<Anchor> out = new ArrayList<>();
        if (anchors != null) {
            for (Anchor a : anchors) {
                if (a != null && a.frame >= first && a.frame <= last) {
                    out.add(new Anchor(a));
                }
            }
        }
        out.sort((a, b) -> Integer.compare(a.frame, b.frame));
        return out;
    }

    /** Occlusion segments clipped to first..last; segments outside are dropped. */
    static List<int[]> occlusions(List<int[]> segments, int first, int last) {
        List<int[]> out = new ArrayList<>();
        if (segments != null) {
            for (int[] seg : segments) {
                if (seg == null || seg.length < 2 || seg[1] < first || seg[0] > last) {
                    continue;
                }
                int type = seg.length >= 3 ? seg[2] : 0;
                int start = Math.max(seg[0], first);
                int end = Math.min(seg[1], last);
                if (start <= end) {
                    out.add(new int[]{start, end, type});
                }
            }
        }
        return out;
    }

    /** The part of a track on frames first..last, with that range kept. */
    static Piece cut(Piece track, int first, int last) {
        return new Piece(points(track.points, first, last), anchors(track.anchors, first, last),
            occlusions(track.occlusions, first, last), new int[]{first, last});
    }

    /**
     * Positions the tracker returned, limited to the track's frame range. The
     * tracker always follows the object through the whole clip; a trimmed track,
     * the mother of a division and a daughter keep only their own frames.
     */
    static Map<Integer, Point> withinRange(Map<Integer, Point> points, int[] range) {
        if (range == null || range.length < 2 || points == null) {
            return points;
        }
        Map<Integer, Point> out = new HashMap<>(points);
        out.keySet().removeIf(frame -> frame == null || frame < range[0] || frame > range[1]);
        return out;
    }

    /**
     * Track A followed by track B: B's frames, anchors and occlusions appended to
     * A's. The frames between them (if any) have no position until RIPPLE tracks
     * the joined track again from its anchors.
     *
     * @throws IllegalArgumentException when B does not start after A ends
     */
    static Piece join(Piece a, Piece b) {
        int[] spanA = frameSpan(a.points);
        int[] spanB = frameSpan(b.points);
        if (spanA == null || spanB == null) {
            throw new IllegalArgumentException("Both tracks need positions to be joined.");
        }
        if (spanB[0] <= spanA[1]) {
            throw new IllegalArgumentException("The second track must start after the first one ends.");
        }
        Map<Integer, Point> points = points(a.points, spanA[0], spanA[1]);
        points.putAll(points(b.points, spanB[0], spanB[1]));
        List<Anchor> anchors = anchors(a.anchors, spanA[0], spanA[1]);
        anchors.addAll(anchors(b.anchors, spanB[0], spanB[1]));
        // Each part keeps its ends as anchors, so tracking the joined track again
        // fills the gap between them without moving either part.
        addAnchorAt(anchors, a.points, spanA[1]);
        addAnchorAt(anchors, b.points, spanB[0]);
        anchors.sort((x, y) -> Integer.compare(x.frame, y.frame));
        List<int[]> occlusions = occlusions(a.occlusions, spanA[0], spanA[1]);
        occlusions.addAll(occlusions(b.occlusions, spanB[0], spanB[1]));
        int first = a.range != null ? Math.min(a.range[0], spanA[0]) : spanA[0];
        int last = b.range != null ? Math.max(b.range[1], spanB[1]) : spanB[1];
        return new Piece(points, anchors, occlusions, new int[]{first, last});
    }

    private static void addAnchorAt(List<Anchor> anchors, Map<Integer, Point> points, int frame) {
        for (Anchor a : anchors) {
            if (a.frame == frame) {
                return;
            }
        }
        Point p = points.get(frame);
        if (p != null) {
            anchors.add(new Anchor(frame, p.x, p.y));
        }
    }

    /**
     * Exchanges everything from {@code frame} on between two tracks: the fix for
     * an identity swap, where each track jumped to the other object.
     *
     * @return the new A and B, in that order
     */
    static Piece[] swapFrom(Piece a, Piece b, int frame, int lastFrame) {
        int[] rangeA = a.range == null ? new int[]{0, lastFrame} : a.range;
        int[] rangeB = b.range == null ? new int[]{0, lastFrame} : b.range;
        Piece headA = cut(a, Integer.MIN_VALUE, frame - 1);
        Piece tailA = cut(a, frame, Integer.MAX_VALUE);
        Piece headB = cut(b, Integer.MIN_VALUE, frame - 1);
        Piece tailB = cut(b, frame, Integer.MAX_VALUE);
        Piece newA = merge(headA, tailB, new int[]{rangeA[0], rangeB[1]});
        Piece newB = merge(headB, tailA, new int[]{rangeB[0], rangeA[1]});
        return new Piece[]{newA, newB};
    }

    private static Piece merge(Piece head, Piece tail, int[] range) {
        Map<Integer, Point> points = new HashMap<>(head.points);
        points.putAll(tail.points);
        List<Anchor> anchors = new ArrayList<>(head.anchors);
        anchors.addAll(tail.anchors);
        anchors.sort((x, y) -> Integer.compare(x.frame, y.frame));
        List<int[]> occlusions = new ArrayList<>(head.occlusions);
        occlusions.addAll(tail.occlusions);
        return new Piece(points, anchors, occlusions, range);
    }

    /** True when every frame from first to last has an anchor (an imported or hand-placed track). */
    static boolean fullyAnchored(List<Anchor> anchors, int first, int last) {
        if (anchors == null || last < first) {
            return false;
        }
        java.util.Set<Integer> frames = new java.util.HashSet<>();
        for (Anchor a : anchors) {
            frames.add(a.frame);
        }
        for (int f = first; f <= last; f++) {
            if (!frames.contains(f)) {
                return false;
            }
        }
        return true;
    }

    /**
     * Who divided from whom after a track was cut at a frame: the mother's
     * daughters move to the piece that now holds the mother's end.
     */
    static void moveDaughters(Map<String, String> parents, String from, String to) {
        for (Map.Entry<String, String> e : parents.entrySet()) {
            if (from.equals(e.getValue())) {
                e.setValue(to);
            }
        }
    }

    /** The daughters of a track (tracks whose mother it is). */
    static List<String> daughters(Map<String, String> parents, String mother) {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, String> e : parents.entrySet()) {
            if (mother.equals(e.getValue())) {
                out.add(e.getKey());
            }
        }
        out.sort(TrackEdits::compareTrackIds);
        return out;
    }

    /** Orders track IDs by their number ("Track2" before "Track10"), then by name. */
    static int compareTrackIds(String a, String b) {
        long na = trackNumber(a);
        long nb = trackNumber(b);
        if (na != nb) {
            return Long.compare(na, nb);
        }
        return a.compareTo(b);
    }

    private static long trackNumber(String id) {
        String digits = id == null ? "" : id.replaceAll("[^0-9]", "");
        if (digits.isEmpty() || digits.length() > 18) {
            return Long.MAX_VALUE;
        }
        return Long.parseLong(digits);
    }

    /** True when making {@code mother} the mother of {@code daughter} would create a loop. */
    static boolean wouldLoop(Map<String, String> parents, String daughter, String mother) {
        String current = mother;
        int guard = 0;
        while (current != null && guard++ <= parents.size()) {
            if (current.equals(daughter)) {
                return true;
            }
            current = parents.get(current);
        }
        return false;
    }
}
