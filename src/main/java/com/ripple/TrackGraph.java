package com.ripple;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * The result of another tracker as a graph: one node per detection (frame, x, y)
 * and one edge from a detection to the next detection of the same object. An
 * object that divides has edges to each of its parts. Every format RIPPLE
 * imports (GEFF, TrackMate, Cell Tracking Challenge, tables) is first turned
 * into this graph, and {@link #toTracks()} turns the graph into RIPPLE tracks.
 *
 * Positions are in whatever unit the file uses until {@link #scale} is called.
 */
final class TrackGraph {

    /** One detection. */
    static final class Node {
        final long id;
        final int frame;
        double x;
        double y;
        /** The other tracker's number for the track this detection belongs to, or null. */
        final Long label;

        Node(long id, int frame, double x, double y, Long label) {
            this.id = id;
            this.frame = frame;
            this.x = x;
            this.y = y;
            this.label = label;
        }
    }

    /** One RIPPLE track made from the graph. */
    static final class Track {
        /** Position {x, y} by 0-indexed frame. */
        final TreeMap<Integer, double[]> points = new TreeMap<>();
        /** Index (in {@link Result#tracks}) of the track this one split off from, or -1. */
        int parent = -1;
        /** The other tracker's number for this track, when it has one that no other track uses. */
        Long label;
    }

    /** The tracks of a graph and what was changed to fit RIPPLE's tracks. */
    static final class Result {
        final List<Track> tracks = new ArrayList<>();
        /** Detections that divide into two or more tracks. */
        int divisions;
        /** Links removed because two tracks merged into one detection; the link to the nearer track is kept. */
        int mergesCut;
        /** Links removed because they name a detection that is not in the file or do not go forward in time. */
        int linksDropped;
        /** Frames inside tracks on which the other tracker has no detection. */
        int gapFrames;
    }

    private final Map<Long, Node> nodes = new LinkedHashMap<>();
    private final List<long[]> edges = new ArrayList<>();
    private int duplicateNodes;

    /** Adds a detection. A second detection with an ID already used is counted and left out. */
    void addNode(long id, int frame, double x, double y, Long label) {
        if (nodes.containsKey(id)) {
            duplicateNodes++;
            return;
        }
        nodes.put(id, new Node(id, frame, x, y, label));
    }

    void addNode(long id, int frame, double x, double y) {
        addNode(id, frame, x, y, null);
    }

    /** Links a detection to the next detection of the same object (or to one of the parts it divides into). */
    void addEdge(long from, long to) {
        edges.add(new long[]{from, to});
    }

    int nodeCount() {
        return nodes.size();
    }

    int edgeCount() {
        return edges.size();
    }

    /** The links as {from, to} detection IDs, in the order they were added. */
    List<long[]> edges() {
        return java.util.Collections.unmodifiableList(edges);
    }

    int duplicateNodes() {
        return duplicateNodes;
    }

    Iterable<Node> nodes() {
        return nodes.values();
    }

    /** {first, last} frame of all detections, or null for an empty graph. */
    int[] frameSpan() {
        if (nodes.isEmpty()) {
            return null;
        }
        int first = Integer.MAX_VALUE;
        int last = Integer.MIN_VALUE;
        for (Node n : nodes.values()) {
            first = Math.min(first, n.frame);
            last = Math.max(last, n.frame);
        }
        return new int[]{first, last};
    }

    /** Divides every position by the size of a pixel in the file's unit, which gives pixels. */
    void scale(double unitsPerPixelX, double unitsPerPixelY) {
        for (Node n : nodes.values()) {
            n.x /= unitsPerPixelX;
            n.y /= unitsPerPixelY;
        }
    }

    /** Moves every detection by this number of frames (for files that number frames from 1). */
    TrackGraph shiftedFrames(int offset) {
        TrackGraph out = new TrackGraph();
        for (Node n : nodes.values()) {
            out.nodes.put(n.id, new Node(n.id, n.frame + offset, n.x, n.y, n.label));
        }
        out.edges.addAll(edges);
        out.duplicateNodes = duplicateNodes;
        return out;
    }

    /** Share of the detections (0 to 1) that lie inside an image of this size, with positions taken as pixels. */
    double shareInside(double width, double height) {
        if (nodes.isEmpty()) {
            return 1.0;
        }
        int inside = 0;
        for (Node n : nodes.values()) {
            if (n.x >= -0.5 && n.y >= -0.5 && n.x <= width - 0.5 && n.y <= height - 0.5) {
                inside++;
            }
        }
        return inside / (double) nodes.size();
    }

    /**
     * The tracks of the graph. A track follows the links from one detection to
     * the next while each detection has exactly one successor, also across
     * frames without a detection. Where a detection has two or more successors
     * the track ends and each successor starts a new track that names it as
     * its parent. RIPPLE's tracks cannot merge, so where two tracks lead into
     * one detection the link from the nearer one is kept and the other track
     * ends there.
     */
    Result toTracks() {
        Result result = new Result();
        Map<Long, Long> parentOf = new HashMap<>();
        Map<Long, List<Long>> childrenOf = new HashMap<>();
        for (long[] edge : edges) {
            Node a = nodes.get(edge[0]);
            Node b = nodes.get(edge[1]);
            if (a == null || b == null || a.frame == b.frame) {
                result.linksDropped++;
                continue;
            }
            if (a.frame > b.frame) {
                Node swap = a;
                a = b;
                b = swap;
            }
            Long current = parentOf.get(b.id);
            if (current != null && current == a.id) {
                continue;  // the same link twice
            }
            if (current != null) {
                result.mergesCut++;
                if (!nearer(a, nodes.get(current), b)) {
                    continue;
                }
                childrenOf.get(current).remove(Long.valueOf(b.id));
            }
            parentOf.put(b.id, a.id);
            childrenOf.computeIfAbsent(a.id, k -> new ArrayList<>()).add(b.id);
        }

        List<Node> starts = new ArrayList<>();
        for (Node n : nodes.values()) {
            Long parent = parentOf.get(n.id);
            if (parent == null || childrenOf.get(parent).size() >= 2) {
                starts.add(n);
            }
        }
        starts.sort((a, b) -> {
            if (a.frame != b.frame) {
                return Integer.compare(a.frame, b.frame);
            }
            long ka = a.label != null ? a.label : a.id;
            long kb = b.label != null ? b.label : b.id;
            return ka != kb ? Long.compare(ka, kb) : Long.compare(a.id, b.id);
        });

        Map<Long, Integer> trackOfNode = new HashMap<>();
        Set<Long> usedLabels = new HashSet<>();
        for (Node start : starts) {
            Track track = new Track();
            int index = result.tracks.size();
            if (start.label != null && usedLabels.add(start.label)) {
                track.label = start.label;
            }
            Node node = start;
            while (node != null) {
                track.points.put(node.frame, new double[]{node.x, node.y});
                trackOfNode.put(node.id, index);
                List<Long> children = childrenOf.get(node.id);
                if (children == null || children.size() != 1) {
                    if (children != null && children.size() >= 2) {
                        result.divisions++;
                    }
                    break;
                }
                node = nodes.get(children.get(0));
            }
            result.gapFrames += track.points.lastKey() - track.points.firstKey() + 1 - track.points.size();
            result.tracks.add(track);
        }
        for (int i = 0; i < starts.size(); i++) {
            Long parent = parentOf.get(starts.get(i).id);
            if (parent != null) {
                result.tracks.get(i).parent = trackOfNode.get(parent);
            }
        }
        return result;
    }

    /** True when {@code a} is the better predecessor of {@code target} than {@code b}: nearer in space, then in time. */
    private static boolean nearer(Node a, Node b, Node target) {
        double da = Math.hypot(a.x - target.x, a.y - target.y);
        double db = Math.hypot(b.x - target.x, b.y - target.y);
        if (da != db) {
            return da < db;
        }
        int ta = target.frame - a.frame;
        int tb = target.frame - b.frame;
        return ta != tb ? ta < tb : a.id < b.id;
    }

    /**
     * A graph from tracks that already have numbers, as the Cell Tracking
     * Challenge format, napari and most tables give them: the detections of
     * one track are linked in frame order, and a track that names a parent is
     * linked to the parent's last detection before it starts.
     *
     * @param points  positions {x, y} by frame for each track number
     * @param parents the parent's track number for each track that has one
     * @return the graph; links to parents that are not in {@code points} or that
     *         have no detection before the track starts are left out
     */
    static TrackGraph fromTracks(Map<Long, TreeMap<Integer, double[]>> points, Map<Long, Long> parents) {
        TrackGraph graph = new TrackGraph();
        Map<Long, TreeMap<Integer, Long>> nodeIds = new HashMap<>();
        long next = 1;
        for (Map.Entry<Long, TreeMap<Integer, double[]>> track : points.entrySet()) {
            TreeMap<Integer, Long> ids = new TreeMap<>();
            Long previous = null;
            for (Map.Entry<Integer, double[]> p : track.getValue().entrySet()) {
                long id = next++;
                graph.addNode(id, p.getKey(), p.getValue()[0], p.getValue()[1], track.getKey());
                ids.put(p.getKey(), id);
                if (previous != null) {
                    graph.addEdge(previous, id);
                }
                previous = id;
            }
            nodeIds.put(track.getKey(), ids);
        }
        if (parents != null) {
            for (Map.Entry<Long, Long> link : parents.entrySet()) {
                TreeMap<Integer, Long> child = nodeIds.get(link.getKey());
                TreeMap<Integer, Long> parent = nodeIds.get(link.getValue());
                if (child == null || parent == null || child.isEmpty() || link.getKey().equals(link.getValue())) {
                    continue;
                }
                Map.Entry<Integer, Long> before = parent.lowerEntry(child.firstKey());
                if (before != null) {
                    graph.addEdge(before.getValue(), child.firstEntry().getValue());
                }
            }
        }
        return graph;
    }
}
