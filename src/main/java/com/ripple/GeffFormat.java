package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.function.BooleanSupplier;

/**
 * Reads tracks in GEFF, the Graph Exchange File Format that trackers built on
 * tracksdata, motile and Ultrack write (HOCT writes it by default). A GEFF is
 * a Zarr folder: nodes/ids holds the detection IDs, nodes/props/NAME/values
 * one property of every detection (time, x, y, ...), edges/ids the links as
 * pairs of detection IDs, and the folder's attributes say which properties
 * are the time and the positions.
 */
final class GeffFormat {

    private static final Set<String> TIME_NAMES = new HashSet<>(Arrays.asList(
        "t", "time", "frame", "frames", "frameid", "timepoint", "tp", "positiont"));
    private static final Set<String> X_NAMES = new HashSet<>(Arrays.asList(
        "x", "posx", "positionx", "centroidx", "centerx", "xcoord", "cx"));
    private static final Set<String> Y_NAMES = new HashSet<>(Arrays.asList(
        "y", "posy", "positiony", "centroidy", "centery", "ycoord", "cy"));
    private static final Set<String> TRACK_NAMES = new HashSet<>(Arrays.asList(
        "trackletid", "tracklet", "trackid", "track"));
    private static final Set<String> FRAME_UNITS = new HashSet<>(Arrays.asList(
        "", "frame", "frames", "timepoint", "timepoints", "index"));

    private GeffFormat() {
    }

    /**
     * The GEFF folder the user meant: the folder they chose, a folder above it
     * (when they chose something inside the GEFF) or the first one below it
     * (when they chose the Zarr store the GEFF is in). Null when there is none.
     */
    static File find(File chosen) {
        File folder = chosen;
        if (!chosen.isDirectory()) {
            String name = chosen.getName();
            if (!name.equals("zarr.json") && !name.equals(".zattrs") && !name.equals(".zgroup")
                    && !name.equals(".zarray") && !name.equals(".zmetadata")) {
                return null;
            }
            folder = chosen.getAbsoluteFile().getParentFile();
        }
        File up = folder;
        for (int i = 0; i < 6 && up != null; i++) {
            if (isGeff(up)) {
                return up;
            }
            if (!isZarr(up)) {
                break;
            }
            up = up.getAbsoluteFile().getParentFile();
        }
        return folder == null ? null : below(folder, 3, new int[]{4000});
    }

    private static File below(File folder, int depth, int[] budget) {
        File[] children = folder.listFiles(File::isDirectory);
        if (children == null || depth == 0) {
            return null;
        }
        Arrays.sort(children);
        for (File child : children) {
            if (--budget[0] < 0) {
                return null;
            }
            if (isGeff(child)) {
                return child;
            }
        }
        for (File child : children) {
            if (budget[0] < 0) {
                return null;
            }
            if (!ZarrArray.isArray(child)) {
                File found = below(child, depth - 1, budget);
                if (found != null) {
                    return found;
                }
            }
        }
        return null;
    }

    private static boolean isZarr(File folder) {
        try {
            return ZarrArray.attributes(folder) != null;
        } catch (IOException e) {
            return false;
        }
    }

    private static boolean isGeff(File folder) {
        try {
            JSONObject attributes = ZarrArray.attributes(folder);
            return attributes != null && (attributes.optJSONObject("geff") != null || attributes.has("geff_version"))
                && new File(folder, "nodes").isDirectory();
        } catch (IOException e) {
            return false;
        }
    }

    private static final class Axis {
        final String name;
        final String type;
        final String unit;

        Axis(String name, String type, String unit) {
            this.name = name;
            this.type = type;
            this.unit = unit;
        }
    }

    static TrackImport read(File chosen, BooleanSupplier cancelled) throws IOException {
        return read(chosen, cancelled, null);
    }

    /** @param progress told (arrays read, arrays to read), or null */
    static TrackImport read(File chosen, BooleanSupplier cancelled, java.util.function.BiConsumer<Integer, Integer> progress)
            throws IOException {
        File root = find(chosen);
        if (root == null) {
            throw new IOException(chosen.getName() + " is not a GEFF folder.");
        }
        JSONObject attributes = ZarrArray.attributes(root);
        JSONObject meta = attributes.optJSONObject("geff");
        if (meta == null) {
            meta = attributes;
        }
        File nodes = new File(root, "nodes");
        File props = propsFolder(nodes);
        List<String> names = propNames(props);

        // Which properties are the time and the positions.
        List<Axis> axes = new ArrayList<>();
        JSONArray listed = meta.optJSONArray("axes");
        for (int i = 0; listed != null && i < listed.length(); i++) {
            JSONObject a = listed.optJSONObject(i);
            String name = a == null ? null : a.optString("name", null);
            if (name != null && names.contains(name)) {
                axes.add(new Axis(name, a.optString("type", null), a.optString("unit", null)));
            }
        }
        Axis time = null;
        for (Axis a : axes) {
            if (time == null && "time".equals(a.type)) {
                time = a;
            }
        }
        for (Axis a : axes) {
            if (time == null && a.type == null && TIME_NAMES.contains(plain(a.name))) {
                time = a;
            }
        }
        if (time == null) {
            String name = named(names, TIME_NAMES);
            time = name == null ? null : new Axis(name, "time", null);
        }
        List<Axis> space = new ArrayList<>();
        for (Axis a : axes) {
            if (a != time && "space".equals(a.type)) {
                space.add(a);
            }
        }
        if (space.isEmpty()) {
            for (Axis a : axes) {
                if (a != time && a.type == null) {
                    space.add(a);
                }
            }
        }
        Axis x = null;
        Axis y = null;
        JSONObject hints = meta.optJSONObject("display_hints");
        if (hints != null) {
            x = axisNamed(space, names, hints.optString("display_horizontal", null));
            y = axisNamed(space, names, hints.optString("display_vertical", null));
        }
        if (x == null || y == null || x.name.equals(y.name)) {
            x = null;
            y = null;
            for (Axis a : space) {
                if (x == null && X_NAMES.contains(plain(a.name))) {
                    x = a;
                } else if (y == null && Y_NAMES.contains(plain(a.name))) {
                    y = a;
                }
            }
            if ((x == null || y == null) && space.size() >= 2) {
                // The usual order of the axes is (z,) y, x.
                x = space.get(space.size() - 1);
                y = space.get(space.size() - 2);
            }
        }
        if (x == null || y == null) {
            String xName = named(names, X_NAMES);
            String yName = named(names, Y_NAMES);
            x = xName == null ? null : new Axis(xName, "space", null);
            y = yName == null ? null : new Axis(yName, "space", null);
        }
        if (time == null || x == null || y == null) {
            throw new IOException(root.getName() + " does not say which properties of its detections are the time "
                + "and the positions. RIPPLE needs a time axis and two position axes.");
        }

        int arrays = 5;
        ZarrArray ids = ZarrArray.read(new File(nodes, "ids"));
        tell(progress, 1, arrays);
        int n = ids.length();
        ZarrArray[] values = new ZarrArray[3];
        boolean[] missing = new boolean[n];
        Axis[] wanted = {time, x, y};
        for (int k = 0; k < 3; k++) {
            check(cancelled);
            values[k] = property(props, wanted[k].name, n);
            tell(progress, 2 + k, arrays);
            ZarrArray gaps = optional(new File(new File(props, wanted[k].name), "missing"), n);
            for (int i = 0; gaps != null && i < n; i++) {
                missing[i] |= gaps.longAt(i) != 0;
            }
        }
        // Trackers that write the links they considered beside the ones they chose mark the chosen ones.
        ZarrArray chosenNodes = names.contains("solution") ? flags(new File(new File(props, "solution"), "values"), n)
            : null;
        boolean anyChosen = false;
        for (int i = 0; chosenNodes != null && i < n; i++) {
            anyChosen |= chosenNodes.longAt(i) != 0;
        }
        if (!anyChosen) {
            chosenNodes = null;
        }
        int notChosen = 0;
        int withoutPosition = 0;
        boolean whole = true;
        for (int i = 0; i < n; i++) {
            double t = values[0].doubleAt(i);
            if (missing[i] || !Double.isFinite(t) || Math.abs(t) > 1e9 || !Double.isFinite(values[1].doubleAt(i))
                    || !Double.isFinite(values[2].doubleAt(i))) {
                missing[i] = true;
                withoutPosition++;
            } else if (chosenNodes != null && chosenNodes.longAt(i) == 0) {
                missing[i] = true;
                notChosen++;
            } else {
                whole &= Math.abs(t - Math.rint(t)) < 1e-6;
            }
        }
        String timeUnit = time.unit == null ? "" : time.unit.trim().toLowerCase(Locale.ROOT);
        boolean frames = whole && FRAME_UNITS.contains(timeUnit);
        int[] frameOf = new int[n];
        if (frames) {
            for (int i = 0; i < n; i++) {
                frameOf[i] = missing[i] ? 0 : (int) Math.rint(values[0].doubleAt(i));
            }
        } else {
            double[] times = new double[n - withoutPosition - notChosen];
            for (int i = 0, k = 0; i < n; i++) {
                if (!missing[i]) {
                    times[k++] = values[0].doubleAt(i);
                }
            }
            int[] numbered = TrackImport.framesFromTimes(times);
            for (int i = 0, k = 0; i < n; i++) {
                if (!missing[i]) {
                    frameOf[i] = numbered[k++];
                }
            }
        }

        String trackName = null;
        JSONObject trackProps = meta.optJSONObject("track_node_props");
        if (trackProps != null && names.contains(trackProps.optString("tracklet", null))) {
            trackName = trackProps.optString("tracklet");
        }
        if (trackName == null) {
            trackName = named(names, TRACK_NAMES);
        }
        ZarrArray labels = trackName == null ? null : flags(new File(new File(props, trackName), "values"), n);

        TrackGraph graph = new TrackGraph();
        TrackImport result = new TrackImport(TrackImport.Format.GEFF, graph);
        for (int i = 0; i < n; i++) {
            if (!missing[i]) {
                long label = labels == null ? -1 : labels.longAt(i);
                graph.addNode(ids.longAt(i), frameOf[i], values[1].doubleAt(i), values[2].doubleAt(i),
                    label > 0 ? label : null);
            }
        }
        check(cancelled);
        int candidates = 0;
        File edges = new File(root, "edges");
        if (ZarrArray.isArray(new File(edges, "ids"))) {
            ZarrArray links = ZarrArray.read(new File(edges, "ids"));
            tell(progress, arrays, arrays);
            check(cancelled);
            if (links.length() > 0 && (links.shape.length != 2 || links.shape[1] != 2)) {
                throw new IOException("The links in " + root.getName() + " are not pairs of detections.");
            }
            int count = links.length() / 2;
            ZarrArray chosenLinks = flags(new File(new File(propsFolder(edges), "solution"), "values"), count);
            boolean any = false;
            for (int e = 0; chosenLinks != null && e < count; e++) {
                any |= chosenLinks.longAt(e) != 0;
            }
            for (int e = 0; e < count; e++) {
                if (any && chosenLinks.longAt(e) == 0) {
                    candidates++;
                } else {
                    graph.addEdge(links.longAt(2 * e), links.longAt(2 * e + 1));
                }
            }
        }

        if (!TrackImport.isPixelUnit(x.unit)) {
            result.spaceUnit = x.unit;
        }
        // The user chose a folder that holds several GEFFs (a Zarr store with one per position or run).
        File parent = root.getAbsoluteFile().getParentFile();
        File[] together = parent == null ? null : parent.listFiles(f -> f.isDirectory() && isGeff(f));
        if (together != null && together.length > 1 && chosen.isDirectory()
                && root.getAbsoluteFile().toPath().startsWith(chosen.getAbsoluteFile().toPath())
                && !root.getAbsoluteFile().equals(chosen.getAbsoluteFile())) {
            result.notes.add(chosen.getName() + " holds " + together.length + " GEFF folders; RIPPLE read "
                + root.getName() + ". To read another one, choose its folder.");
        }
        if (!frames) {
            result.notes.add(!FRAME_UNITS.contains(timeUnit)
                ? "The unit of the times in the file is " + time.unit.trim() + ", not frames; RIPPLE took the "
                    + "smallest step between two times as one frame."
                : "The times in the file are not whole numbers; RIPPLE took the smallest step between two times "
                    + "as one frame.");
        }
        if (withoutPosition > 0) {
            result.notes.add(count(withoutPosition, "detection") + " without a time or a position "
                + (withoutPosition == 1 ? "was" : "were") + " left out.");
        }
        if (notChosen > 0 || candidates > 0) {
            String what = notChosen > 0 && candidates > 0
                ? count(notChosen, "detection") + " and " + count(candidates, "link")
                : notChosen > 0 ? count(notChosen, "detection") : count(candidates, "link");
            result.notes.add("The file also holds " + what + " that the tracker considered and did not choose; "
                + "RIPPLE left " + (notChosen + candidates == 1 ? "it" : "them") + " out.");
        }
        if (space.size() > 2) {
            result.notes.add("The file is from a 3D image; RIPPLE reads x and y and leaves out z.");
        }
        if (graph.nodeCount() == 0) {
            throw new IOException(root.getName() + " holds no detections with a time and a position.");
        }
        return result;
    }

    private static void tell(java.util.function.BiConsumer<Integer, Integer> progress, int done, int total) {
        if (progress != null) {
            progress.accept(done, total);
        }
    }

    private static void check(BooleanSupplier cancelled) throws IOException {
        if (cancelled != null && cancelled.getAsBoolean()) {
            throw new IOException("Reading was cancelled.");
        }
    }

    private static String count(int n, String noun) {
        return n + " " + noun + (n == 1 ? "" : "s");
    }

    /** Lower-case letters and digits of a name: POSITION_X and position-x are the same property. */
    private static String plain(String name) {
        return name.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]", "");
    }

    private static String named(List<String> names, Set<String> wanted) {
        for (String name : names) {
            if (wanted.contains(plain(name))) {
                return name;
            }
        }
        return null;
    }

    private static Axis axisNamed(List<Axis> space, List<String> names, String name) {
        if (name == null || !names.contains(name)) {
            return null;
        }
        for (Axis a : space) {
            if (a.name.equals(name)) {
                return a;
            }
        }
        return new Axis(name, "space", null);
    }

    /** nodes/props, or nodes/attrs as the first versions of the format called it. */
    private static File propsFolder(File group) {
        File props = new File(group, "props");
        return props.isDirectory() ? props : new File(group, "attrs");
    }

    private static List<String> propNames(File props) {
        List<String> names = new ArrayList<>();
        File[] children = props.listFiles(File::isDirectory);
        if (children != null) {
            Arrays.sort(children);
            for (File child : children) {
                if (ZarrArray.isArray(new File(child, "values"))) {
                    names.add(child.getName());
                }
            }
        }
        return names;
    }

    private static ZarrArray property(File props, String name, int n) throws IOException {
        ZarrArray a = ZarrArray.read(new File(new File(props, name), "values"));
        if (a.shape.length != 1 || a.shape[0] != n) {
            throw new IOException("The property " + name + " has " + a.length() + " values for "
                + count(n, "detection") + ".");
        }
        return a;
    }

    /** An array of n whole numbers or true/false values, or null when there is none of that kind. */
    private static ZarrArray flags(File folder, int n) {
        ZarrArray a = optional(folder, n);
        return a != null && a.isWholeNumbers() ? a : null;
    }

    private static ZarrArray optional(File folder, int n) {
        if (!ZarrArray.isArray(folder)) {
            return null;
        }
        try {
            ZarrArray a = ZarrArray.read(folder);
            return a.shape.length == 1 && a.shape[0] == n ? a : null;
        } catch (IOException e) {
            return null;
        }
    }
}
