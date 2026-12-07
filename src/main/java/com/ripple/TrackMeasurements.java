package com.ripple;

import java.awt.Point;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Track measurements (path length, speed, straightness, ...) and automatic quality
 * checks (sudden jumps, tracks that touch, tracks at the image edge).
 *
 * Positions are in working-resolution pixels, as RIPPLE stores them; scaleX and
 * scaleY convert them to original-resolution pixels, and the {@link Calibration}
 * then converts those to physical units. Hidden frames (occlusions) are left out of
 * paths and speeds: the position there is RIPPLE's guess, not a seen object.
 */
public final class TrackMeasurements {

    private TrackMeasurements() {
    }

    /** One row of the track statistics table. */
    public static final class Row {
        public final String trackId;
        /** Frames with a position. */
        public final int points;
        /** Frames with a position that are not hidden. */
        public final int visibleFrames;
        /** First and last frame with a position (0-indexed), or -1 for an empty track. */
        public final int firstFrame;
        public final int lastFrame;
        /** (lastFrame - firstFrame) frame intervals, in the time unit. */
        public final double duration;
        /** Sum of the steps between consecutive visible positions, in the space unit. */
        public final double pathLength;
        /** Distance from the first to the last visible position, in the space unit. */
        public final double netDisplacement;
        /** pathLength divided by the time those steps span, in space/time units. */
        public final double meanSpeed;
        /** Fastest single step, in space/time units. */
        public final double maxSpeed;
        /** netDisplacement / pathLength (1 = straight line); NaN when the object did not move. */
        public final double straightness;

        Row(String trackId, int points, int visibleFrames, int firstFrame, int lastFrame, double duration,
            double pathLength, double netDisplacement, double meanSpeed, double maxSpeed, double straightness) {
            this.trackId = trackId;
            this.points = points;
            this.visibleFrames = visibleFrames;
            this.firstFrame = firstFrame;
            this.lastFrame = lastFrame;
            this.duration = duration;
            this.pathLength = pathLength;
            this.netDisplacement = netDisplacement;
            this.meanSpeed = meanSpeed;
            this.maxSpeed = maxSpeed;
            this.straightness = straightness;
        }
    }

    public static Row measure(String trackId, Map<Integer, Point> positions, Set<Integer> hidden,
                              double scaleX, double scaleY, Calibration cal) {
        TreeMap<Integer, Point> sorted = new TreeMap<>();
        if (positions != null) {
            for (Map.Entry<Integer, Point> e : positions.entrySet()) {
                if (e.getKey() != null && e.getValue() != null) {
                    sorted.put(e.getKey(), e.getValue());
                }
            }
        }
        if (sorted.isEmpty()) {
            return new Row(trackId, 0, 0, -1, -1, 0, 0, 0, Double.NaN, Double.NaN, Double.NaN);
        }
        int first = sorted.firstKey();
        int last = sorted.lastKey();
        double path = 0;
        double maxSpeed = Double.NaN;
        long stepFrames = 0;
        int visible = 0;
        Integer prevFrame = null;
        Point prev = null;
        Point firstVisible = null;
        Point lastVisible = null;
        for (Map.Entry<Integer, Point> e : sorted.entrySet()) {
            if (hidden != null && hidden.contains(e.getKey())) {
                continue;
            }
            visible++;
            Point p = e.getValue();
            if (firstVisible == null) {
                firstVisible = p;
            }
            lastVisible = p;
            if (prev != null) {
                double d = distance(prev, p, scaleX, scaleY) * cal.pixelSize;
                int frames = e.getKey() - prevFrame;
                path += d;
                stepFrames += frames;
                double speed = d / (frames * cal.frameInterval);
                maxSpeed = Double.isNaN(maxSpeed) ? speed : Math.max(maxSpeed, speed);
            }
            prev = p;
            prevFrame = e.getKey();
        }
        double net = firstVisible == null ? 0 : distance(firstVisible, lastVisible, scaleX, scaleY) * cal.pixelSize;
        double meanSpeed = stepFrames > 0 ? path / (stepFrames * cal.frameInterval) : Double.NaN;
        double straightness = path > 0 ? net / path : Double.NaN;
        return new Row(trackId, sorted.size(), visible, first, last, (last - first) * cal.frameInterval,
            path, net, meanSpeed, maxSpeed, straightness);
    }

    static double distance(Point a, Point b, double scaleX, double scaleY) {
        double dx = (b.x - a.x) * scaleX;
        double dy = (b.y - a.y) * scaleY;
        return Math.sqrt(dx * dx + dy * dy);
    }

    // ------------------------------------------------------------------
    // Quality checks
    // ------------------------------------------------------------------

    public enum IssueType {
        JUMP("Sudden jump"),
        CLOSE_TRACKS("Tracks touch"),
        AT_EDGE("At image edge");

        public final String label;

        IssueType(String label) {
            this.label = label;
        }
    }

    /** One problem the checks found, at the frame to look at (0-indexed). */
    public static final class Issue {
        public final IssueType type;
        public final String trackId;
        /** The other track, for {@link IssueType#CLOSE_TRACKS}; otherwise null. */
        public final String otherTrackId;
        public final int frame;
        /** How many consecutive frames the problem lasts. */
        public final int frames;
        public final String detail;

        Issue(IssueType type, String trackId, String otherTrackId, int frame, int frames, String detail) {
            this.type = type;
            this.trackId = trackId;
            this.otherTrackId = otherTrackId;
            this.frame = frame;
            this.frames = frames;
            this.detail = detail;
        }
    }

    /** Thresholds for the quality checks, in original-resolution pixels. */
    public static final class Checks {
        /** A step is a jump when it is this many times the track's median step... */
        public double jumpFactor = 5.0;
        /** ...and at least this long. */
        public double minJumpPixels = 5.0;
        /** Two tracks closer than this may have swapped objects. */
        public double closeDistancePixels = 3.0;
        /** Positions within this many working pixels of the border count as at the edge. */
        public int edgeMarginPixels = 0;
    }

    public static List<Issue> check(Map<String, Map<Integer, Point>> tracks, Map<String, Set<Integer>> hidden,
                                    int width, int height, double scaleX, double scaleY, Checks checks) {
        List<Issue> issues = new ArrayList<>();
        List<String> ids = new ArrayList<>(tracks.keySet());
        Collections.sort(ids);
        for (String id : ids) {
            Set<Integer> h = hidden == null ? null : hidden.get(id);
            issues.addAll(jumps(id, tracks.get(id), h, scaleX, scaleY, checks));
            if (width > 0 && height > 0) {
                issues.addAll(edges(id, tracks.get(id), h, width, height, checks));
            }
        }
        issues.addAll(closeTracks(ids, tracks, hidden, scaleX, scaleY, checks));
        issues.sort(Comparator.comparing((Issue i) -> i.trackId).thenComparingInt(i -> i.frame)
            .thenComparing(i -> i.type));
        return issues;
    }

    static List<Issue> jumps(String id, Map<Integer, Point> positions, Set<Integer> hidden,
                             double scaleX, double scaleY, Checks checks) {
        List<Issue> out = new ArrayList<>();
        if (positions == null || positions.size() < 3) {
            return out;
        }
        TreeMap<Integer, Point> sorted = visibleSorted(positions, hidden);
        List<double[]> steps = new ArrayList<>();  // {toFrame, pixels per frame}
        Map.Entry<Integer, Point> prev = null;
        for (Map.Entry<Integer, Point> e : sorted.entrySet()) {
            if (prev != null) {
                int frames = e.getKey() - prev.getKey();
                double perFrame = distance(prev.getValue(), e.getValue(), scaleX, scaleY) / frames;
                steps.add(new double[]{e.getKey(), perFrame});
            }
            prev = e;
        }
        if (steps.size() < 2) {
            return out;
        }
        double[] values = steps.stream().mapToDouble(s -> s[1]).toArray();
        double median = median(values);
        double threshold = Math.max(checks.jumpFactor * median, checks.minJumpPixels);
        for (double[] s : steps) {
            if (s[1] > threshold) {
                out.add(new Issue(IssueType.JUMP, id, null, (int) s[0], 1, String.format(java.util.Locale.ROOT,
                    "moves %.1f px in one frame (usually %.1f px)", s[1], median)));
            }
        }
        return out;
    }

    static List<Issue> edges(String id, Map<Integer, Point> positions, Set<Integer> hidden,
                             int width, int height, Checks checks) {
        List<Issue> out = new ArrayList<>();
        if (positions == null) {
            return out;
        }
        int m = Math.max(0, checks.edgeMarginPixels);
        int runStart = -1;
        int runLength = 0;
        int lastFrame = Integer.MIN_VALUE;
        for (Map.Entry<Integer, Point> e : visibleSorted(positions, hidden).entrySet()) {
            Point p = e.getValue();
            boolean atEdge = p.x <= m || p.y <= m || p.x >= width - 1 - m || p.y >= height - 1 - m;
            boolean continues = atEdge && runLength > 0 && e.getKey() == lastFrame + 1;
            if (atEdge && !continues) {
                if (runLength > 0) {
                    out.add(edgeIssue(id, runStart, runLength));
                }
                runStart = e.getKey();
                runLength = 1;
            } else if (continues) {
                runLength++;
            } else if (runLength > 0) {
                out.add(edgeIssue(id, runStart, runLength));
                runLength = 0;
            }
            lastFrame = e.getKey();
        }
        if (runLength > 0) {
            out.add(edgeIssue(id, runStart, runLength));
        }
        return out;
    }

    private static Issue edgeIssue(String id, int start, int length) {
        return new Issue(IssueType.AT_EDGE, id, null, start, length,
            length == 1 ? "on the image border" : "on the image border for " + length + " frames");
    }

    static List<Issue> closeTracks(List<String> ids, Map<String, Map<Integer, Point>> tracks,
                                   Map<String, Set<Integer>> hidden, double scaleX, double scaleY, Checks checks) {
        List<Issue> out = new ArrayList<>();
        double limit = checks.closeDistancePixels;
        if (limit <= 0) {
            return out;
        }
        // Comparing every pair of tracks takes minutes with thousands of tracks.
        // A grid with cells of the limit's size gives, frame by frame, the pairs
        // that come within the limit at all; only those are examined.
        Map<Integer, Map<Long, List<Integer>>> grids = new java.util.HashMap<>();
        for (int i = 0; i < ids.size(); i++) {
            Map<Integer, Point> points = tracks.get(ids.get(i));
            if (points == null) {
                continue;
            }
            Set<Integer> hide = hidden == null ? null : hidden.get(ids.get(i));
            for (Map.Entry<Integer, Point> e : points.entrySet()) {
                if (e.getKey() == null || e.getValue() == null || (hide != null && hide.contains(e.getKey()))) {
                    continue;
                }
                long cell = cellOf(e.getValue(), scaleX, scaleY, limit, 0, 0);
                grids.computeIfAbsent(e.getKey(), k -> new java.util.HashMap<>())
                    .computeIfAbsent(cell, k -> new ArrayList<>()).add(i);
            }
        }
        java.util.TreeSet<Long> pairs = new java.util.TreeSet<>();
        long n = ids.size();
        for (Map.Entry<Integer, Map<Long, List<Integer>>> frame : grids.entrySet()) {
            for (Map.Entry<Long, List<Integer>> cell : frame.getValue().entrySet()) {
                for (int i : cell.getValue()) {
                    Point p = tracks.get(ids.get(i)).get(frame.getKey());
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dx = -1; dx <= 1; dx++) {
                            List<Integer> near = frame.getValue().get(cellOf(p, scaleX, scaleY, limit, dx, dy));
                            if (near == null) {
                                continue;
                            }
                            for (int j : near) {
                                if (j > i && distance(p, tracks.get(ids.get(j)).get(frame.getKey()), scaleX, scaleY) < limit) {
                                    pairs.add(i * n + j);
                                }
                            }
                        }
                    }
                }
            }
        }
        for (long pair : pairs) {
            closeRuns(ids.get((int) (pair / n)), ids.get((int) (pair % n)), tracks, hidden, scaleX, scaleY, limit, out);
        }
        return out;
    }

    /** Grid cell of a point, moved by (dx, dy) cells, as one number. */
    private static long cellOf(Point p, double scaleX, double scaleY, double limit, int dx, int dy) {
        long cx = (long) Math.floor(p.x * scaleX / limit) + dx;
        long cy = (long) Math.floor(p.y * scaleY / limit) + dy;
        return cx * 4_000_003L + cy;
    }

    /** The stretches of frames on which two tracks are closer than the limit. */
    private static void closeRuns(String idA, String idB, Map<String, Map<Integer, Point>> tracks,
                                  Map<String, Set<Integer>> hidden, double scaleX, double scaleY, double limit,
                                  List<Issue> out) {
        Map<Integer, Point> ta = tracks.get(idA);
        Map<Integer, Point> tb = tracks.get(idB);
        Set<Integer> ha = hidden == null ? null : hidden.get(idA);
        Set<Integer> hb = hidden == null ? null : hidden.get(idB);
        int[] frames = ta.keySet().stream().filter(tb::containsKey)
            .filter(f -> (ha == null || !ha.contains(f)) && (hb == null || !hb.contains(f)))
            .mapToInt(Integer::intValue).sorted().toArray();
        int runStart = -1;
        int runLength = 0;
        double closest = Double.MAX_VALUE;
        int last = Integer.MIN_VALUE;
        for (int f : frames) {
            double d = distance(ta.get(f), tb.get(f), scaleX, scaleY);
            boolean close = d < limit;
            if (close && runLength > 0 && f == last + 1) {
                runLength++;
                closest = Math.min(closest, d);
            } else {
                if (runLength > 0) {
                    out.add(closeIssue(idA, idB, runStart, runLength, closest));
                    runLength = 0;
                }
                if (close) {
                    runStart = f;
                    runLength = 1;
                    closest = d;
                }
            }
            last = f;
        }
        if (runLength > 0) {
            out.add(closeIssue(idA, idB, runStart, runLength, closest));
        }
    }

    private static Issue closeIssue(String a, String b, int start, int length, double closest) {
        return new Issue(IssueType.CLOSE_TRACKS, a, b, start, length, String.format(java.util.Locale.ROOT,
            "comes within %.1f px of %s%s; check that the two did not swap objects", closest, b,
            length > 1 ? " for " + length + " frames" : ""));
    }

    private static TreeMap<Integer, Point> visibleSorted(Map<Integer, Point> positions, Set<Integer> hidden) {
        TreeMap<Integer, Point> sorted = new TreeMap<>();
        for (Map.Entry<Integer, Point> e : positions.entrySet()) {
            if (e.getKey() != null && e.getValue() != null && (hidden == null || !hidden.contains(e.getKey()))) {
                sorted.put(e.getKey(), e.getValue());
            }
        }
        return sorted;
    }

    static double median(double[] values) {
        double[] v = values.clone();
        Arrays.sort(v);
        int n = v.length;
        return n % 2 == 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
    }
}
