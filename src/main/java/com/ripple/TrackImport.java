package com.ripple;

import org.xml.sax.Attributes;
import org.xml.sax.SAXException;
import org.xml.sax.helpers.DefaultHandler;

import javax.xml.parsers.SAXParser;
import javax.xml.parsers.SAXParserFactory;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.function.BiConsumer;
import java.util.function.BooleanSupplier;

/**
 * Reads the result of another tracker so that its tracks can be corrected in
 * RIPPLE instead of being made from nothing. The formats:
 *
 * <ul>
 * <li>a TrackMate file (.xml), either the saved session or "Export tracks to
 *     XML file";</li>
 * <li>the Cell Tracking Challenge format (res_track.txt or man_track.txt with
 *     its label images), see {@link CtcFormat};</li>
 * <li>a table (.csv, .tsv, .txt) with one row per position, as TrackMate,
 *     trackpy, btrack, ilastik, napari and Motile Tracker write them.</li>
 * </ul>
 *
 * Every reader gives a {@link TrackGraph} in the units of its file, with what
 * the file says about those units.
 */
final class TrackImport {

    /** The formats, with the name shown to the user. */
    enum Format {
        TRACKMATE("TrackMate"), CTC("Cell Tracking Challenge"), TABLE("table"), GEFF("GEFF");

        final String title;

        Format(String title) {
            this.title = title;
        }
    }

    final Format format;
    final TrackGraph graph;
    /** Unit of the positions as the file names it, or null when the file does not say. */
    String spaceUnit;
    /** Size of a pixel in the file's unit when the file gives it, else NaN. */
    double pixelWidth = Double.NaN;
    double pixelHeight = Double.NaN;
    /** Size in pixels of the image the tracks were made on when the file gives it, else 0. */
    int imageWidth;
    int imageHeight;
    /** What the reader left out or changed, in sentences for the user. */
    final List<String> notes = new ArrayList<>();

    TrackImport(Format format, TrackGraph graph) {
        this.format = format;
        this.graph = graph;
    }

    /** True when the file says its positions are pixels, or says nothing about the unit. */
    boolean positionsArePixels() {
        return isPixelUnit(spaceUnit);
    }

    static boolean isPixelUnit(String unit) {
        if (unit == null) {
            return true;
        }
        String u = unit.trim().toLowerCase(Locale.ROOT);
        return u.isEmpty() || u.equals("pixel") || u.equals("pixels") || u.equals("px") || u.equals("pix");
    }

    // ------------------------------------------------------------------
    // Choosing the reader
    // ------------------------------------------------------------------

    /**
     * The format of a file or folder the user chose.
     *
     * @throws IOException with a sentence that says what RIPPLE can read, when it is none of them
     */
    static Format detect(File chosen) throws IOException {
        if (chosen.isDirectory()) {
            if (ctcTrackFile(chosen) != null) {
                return Format.CTC;
            }
            if (GeffFormat.find(chosen) != null) {
                return Format.GEFF;
            }
            throw new IOException(chosen.getName() + " holds no tracks RIPPLE can read. Choose a TrackMate .xml file, "
                + "a Cell Tracking Challenge res_track.txt, a GEFF folder, or a table (.csv) with one row per "
                + "position.");
        }
        String name = chosen.getName().toLowerCase(Locale.ROOT);
        if (GeffFormat.find(chosen) != null) {
            return Format.GEFF;
        }
        if (name.endsWith(".zip") && (name.contains(".geff") || name.contains(".zarr"))) {
            throw new IOException("RIPPLE reads a GEFF as a folder. Unzip " + chosen.getName()
                + " and choose the folder.");
        }
        if (name.endsWith(".xml")) {
            return Format.TRACKMATE;
        }
        if (name.endsWith(".json")) {
            throw new IOException("A .json file is RIPPLE's own format. Open it with File > Import Annotations.");
        }
        if (name.endsWith(".h5") || name.endsWith(".hdf5") || name.endsWith(".hdf")) {
            throw new IOException("RIPPLE does not read HDF5 files. Export the tracks from the other program as a "
                + "table (.csv), in the Cell Tracking Challenge format, or as TrackMate XML.");
        }
        if (name.endsWith(".txt") && looksLikeCtc(chosen)) {
            return Format.CTC;
        }
        if (name.endsWith(".csv") || name.endsWith(".tsv") || name.endsWith(".tab") || name.endsWith(".txt")) {
            return Format.TABLE;
        }
        throw new IOException(chosen.getName() + " is not a file RIPPLE can read tracks from. Choose a TrackMate "
            + ".xml file, a Cell Tracking Challenge res_track.txt, a GEFF folder, or a table (.csv) with one row "
            + "per position.");
    }

    /** res_track.txt or man_track.txt in a folder, or null. */
    static File ctcTrackFile(File folder) {
        for (String name : new String[]{"res_track.txt", "man_track.txt"}) {
            File f = new File(folder, name);
            if (f.isFile()) {
                return f;
            }
        }
        return null;
    }

    /** True when the first lines of a text file are four whole numbers each (L B E P). */
    static boolean looksLikeCtc(File file) throws IOException {
        try (BufferedReader reader = Files.newBufferedReader(file.toPath(), StandardCharsets.UTF_8)) {
            int checked = 0;
            String line;
            while ((line = reader.readLine()) != null && checked < 5) {
                line = stripBom(line).trim();
                if (line.isEmpty() || line.startsWith("#")) {
                    continue;
                }
                String[] parts = line.split("\\s+");
                if (parts.length != 4) {
                    return false;
                }
                for (String p : parts) {
                    if (!p.matches("\\d+")) {
                        return false;
                    }
                }
                checked++;
            }
            return checked > 0;
        } catch (java.nio.charset.MalformedInputException e) {
            return false;
        }
    }

    /**
     * Reads the tracks of a file or folder in any of the formats.
     *
     * @param cancelled polled while reading; reading stops with an IOException when it returns true
     * @param progress  told (done, total): frames for the Cell Tracking Challenge format, thousandths of
     *                  the file for TrackMate files and tables, arrays for GEFF; or null
     */
    static TrackImport read(File chosen, BooleanSupplier cancelled, BiConsumer<Integer, Integer> progress)
            throws IOException {
        Format format = detect(chosen);
        switch (format) {
            case TRACKMATE:
                return readTrackMate(chosen, cancelled, progress);
            case CTC:
                return readCtc(chosen.isDirectory() ? ctcTrackFile(chosen) : chosen, cancelled, progress);
            case GEFF:
                return GeffFormat.read(chosen, cancelled, progress);
            default:
                return readTable(chosen, cancelled, progress);
        }
    }

    /**
     * A file's stream that tells {@code progress} how much of it was read (in
     * thousandths) and stops with an IOException when {@code cancelled} says so.
     */
    static InputStream watched(File file, BooleanSupplier cancelled, BiConsumer<Integer, Integer> progress)
            throws IOException {
        long size = Math.max(1, file.length());
        return new java.io.FilterInputStream(Files.newInputStream(file.toPath())) {
            private long read;
            private int told = -1;

            private void count(long n) throws IOException {
                if (n > 0) {
                    read += n;
                }
                if (cancelled != null && cancelled.getAsBoolean()) {
                    throw new IOException("Reading was cancelled.");
                }
                int done = (int) Math.min(1000, 1000 * read / size);
                if (progress != null && done != told) {
                    told = done;
                    progress.accept(done, 1000);
                }
            }

            @Override
            public int read() throws IOException {
                int b = super.read();
                count(b < 0 ? 0 : 1);
                return b;
            }

            @Override
            public int read(byte[] buffer, int offset, int length) throws IOException {
                int n = super.read(buffer, offset, length);
                count(n);
                return n;
            }
        };
    }

    // ------------------------------------------------------------------
    // Cell Tracking Challenge
    // ------------------------------------------------------------------

    static TrackImport readCtc(File trackFile, BooleanSupplier cancelled, BiConsumer<Integer, Integer> progress)
            throws IOException {
        CtcFormat.Dataset dataset = CtcFormat.readDataset(trackFile, cancelled, progress);
        Map<Integer, CtcFormat.Track> tracks = dataset.tracks;
        Map<Long, TreeMap<Integer, double[]>> points = new LinkedHashMap<>();
        Map<Long, Long> parents = new HashMap<>();
        int empty = 0;
        for (CtcFormat.Track t : tracks.values()) {
            if (t.centroids.isEmpty()) {
                empty++;
                continue;
            }
            points.put((long) t.label, t.centroids);
            if (t.parent > 0) {
                parents.put((long) t.label, (long) t.parent);
            }
        }
        if (points.isEmpty()) {
            throw new IOException("None of the labels in " + trackFile.getName() + " appear in the label images.");
        }
        TrackImport result = new TrackImport(Format.CTC, TrackGraph.fromTracks(points, parents));
        result.spaceUnit = "pixel";
        result.imageWidth = dataset.width;
        result.imageHeight = dataset.height;
        if (dataset.missingFrames > 0) {
            result.notes.add(count(dataset.missingFrames, "frame") + " between the first and the last track "
                + (dataset.missingFrames == 1 ? "has" : "have") + " no label image; the tracks have no position there.");
        }
        if (empty > 0) {
            result.notes.add(count(empty, "track") + " listed in " + trackFile.getName()
                + (empty == 1 ? " has" : " have") + " no pixels in the label images and "
                + (empty == 1 ? "was" : "were") + " left out.");
        }
        return result;
    }

    // ------------------------------------------------------------------
    // TrackMate XML
    // ------------------------------------------------------------------

    /**
     * Reads a TrackMate session file (spots and links, with divisions) or the
     * simpler file of "Export tracks to XML file" (one list of positions per
     * track). A session file lists the tracks that passed TrackMate's filters;
     * only those are read, and spots that belong to no track are left out.
     */
    static TrackImport readTrackMate(File file) throws IOException {
        return readTrackMate(file, null, null);
    }

    static TrackImport readTrackMate(File file, BooleanSupplier cancelled, BiConsumer<Integer, Integer> progress)
            throws IOException {
        TrackMateHandler handler = new TrackMateHandler();
        try (InputStream in = watched(file, cancelled, progress)) {
            SAXParserFactory factory = SAXParserFactory.newInstance();
            // The file comes from outside: no document type, no external entities.
            factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
            factory.setFeature("http://xml.org/sax/features/external-general-entities", false);
            factory.setFeature("http://xml.org/sax/features/external-parameter-entities", false);
            factory.setXIncludeAware(false);
            SAXParser parser = factory.newSAXParser();
            parser.parse(in, handler);
        } catch (SAXException | javax.xml.parsers.ParserConfigurationException e) {
            throw new IOException(file.getName() + " is not a readable XML file: " + e.getMessage());
        }
        if (handler.root == null || !(handler.root.equals("TrackMate") || handler.root.equals("Tracks"))) {
            throw new IOException(file.getName() + " is not a TrackMate file (its first element is "
                + (handler.root == null ? "missing" : "<" + handler.root + ">") + ").");
        }
        TrackGraph graph = new TrackGraph();
        TrackImport result = new TrackImport(Format.TRACKMATE, graph);
        result.spaceUnit = handler.spaceUnit;
        result.pixelWidth = handler.pixelWidth > 0 ? handler.pixelWidth : Double.NaN;
        result.pixelHeight = handler.pixelHeight > 0 ? handler.pixelHeight : Double.NaN;
        result.imageWidth = handler.imageWidth;
        result.imageHeight = handler.imageHeight;
        if (handler.root.equals("Tracks")) {
            for (double[] d : handler.simpleDetections) {
                graph.addNode((long) d[0], (int) d[1], d[2], d[3], (long) d[4]);
            }
            for (long[] e : handler.simpleEdges) {
                graph.addEdge(e[0], e[1]);
            }
        } else {
            Set<Long> used = new HashSet<>();
            List<long[]> kept = new ArrayList<>();
            for (long[] e : handler.edges) {
                if (handler.filteredListed && !handler.filtered.contains(e[2])) {
                    continue;
                }
                kept.add(e);
                used.add(e[0]);
                used.add(e[1]);
            }
            Map<Long, Long> trackOfSpot = new HashMap<>();
            for (long[] e : kept) {
                trackOfSpot.putIfAbsent(e[0], e[2]);
                trackOfSpot.putIfAbsent(e[1], e[2]);
            }
            int unlinked = 0;
            for (Map.Entry<Long, double[]> spot : handler.spots.entrySet()) {
                if (!used.contains(spot.getKey())) {
                    unlinked++;
                    continue;
                }
                double[] s = spot.getValue();
                graph.addNode(spot.getKey(), (int) s[0], s[1], s[2], trackOfSpot.get(spot.getKey()));
            }
            for (long[] e : kept) {
                graph.addEdge(e[0], e[1]);
            }
            if (unlinked > 0) {
                result.notes.add(count(unlinked, "spot") + " that " + (unlinked == 1 ? "belongs" : "belong")
                    + " to no track, or to a track that TrackMate's filters removed, "
                    + (unlinked == 1 ? "was" : "were") + " left out.");
            }
            if (handler.depth > 1) {
                result.notes.add("The file is from a 3D image; RIPPLE reads x and y and leaves out z.");
            }
        }
        if (graph.nodeCount() == 0) {
            throw new IOException(file.getName() + " holds no tracks. In TrackMate, run the tracking step before saving.");
        }
        return result;
    }

    private static final class TrackMateHandler extends DefaultHandler {
        String root;
        String spaceUnit;
        double pixelWidth = Double.NaN;
        double pixelHeight = Double.NaN;
        int depth = 1;
        int imageWidth;
        int imageHeight;
        final Map<Long, double[]> spots = new LinkedHashMap<>();   // id -> {frame, x, y}
        final List<long[]> edges = new ArrayList<>();               // {source, target, track}
        final Set<Long> filtered = new HashSet<>();
        boolean filteredListed;
        private long currentTrack = -1;
        private boolean inFiltered;
        // "Export tracks to XML file"
        final List<double[]> simpleDetections = new ArrayList<>();  // {id, frame, x, y, track}
        final List<long[]> simpleEdges = new ArrayList<>();
        private long particle = -1;
        private long previousDetection = -1;
        private long nextId = 1;

        @Override
        public void startElement(String uri, String localName, String qName, Attributes a) throws SAXException {
            if (root == null) {
                root = qName;
                if (qName.equals("Tracks")) {
                    spaceUnit = a.getValue("spaceUnits");
                }
                return;
            }
            try {
                switch (qName) {
                    case "Model":
                        spaceUnit = a.getValue("spatialunits");
                        break;
                    case "ImageData":
                        pixelWidth = number(a, "pixelwidth", Double.NaN);
                        pixelHeight = number(a, "pixelheight", Double.NaN);
                        depth = (int) number(a, "nslices", 1);
                        imageWidth = (int) number(a, "width", 0);
                        imageHeight = (int) number(a, "height", 0);
                        break;
                    case "Spot":
                        if (a.getValue("ID") != null && a.getValue("POSITION_X") != null) {
                            double frame = a.getValue("FRAME") != null ? number(a, "FRAME", 0) : number(a, "POSITION_T", 0);
                            spots.put(Long.parseLong(a.getValue("ID").trim()),
                                new double[]{Math.round(frame), number(a, "POSITION_X", 0), number(a, "POSITION_Y", 0)});
                        }
                        break;
                    case "Track":
                        currentTrack = a.getValue("TRACK_ID") == null ? -1 : Long.parseLong(a.getValue("TRACK_ID").trim());
                        break;
                    case "Edge":
                        if (a.getValue("SPOT_SOURCE_ID") != null && a.getValue("SPOT_TARGET_ID") != null) {
                            edges.add(new long[]{Long.parseLong(a.getValue("SPOT_SOURCE_ID").trim()),
                                Long.parseLong(a.getValue("SPOT_TARGET_ID").trim()), currentTrack});
                        }
                        break;
                    case "FilteredTracks":
                        inFiltered = true;
                        filteredListed = true;
                        break;
                    case "TrackID":
                        if (inFiltered && a.getValue("TRACK_ID") != null) {
                            filtered.add(Long.parseLong(a.getValue("TRACK_ID").trim()));
                        }
                        break;
                    case "particle":
                        particle++;
                        previousDetection = -1;
                        break;
                    case "detection":
                        if (particle >= 0 && a.getValue("t") != null && a.getValue("x") != null && a.getValue("y") != null) {
                            long id = nextId++;
                            simpleDetections.add(new double[]{id, Math.round(number(a, "t", 0)), number(a, "x", 0),
                                number(a, "y", 0), particle});
                            if (previousDetection >= 0) {
                                simpleEdges.add(new long[]{previousDetection, id});
                            }
                            previousDetection = id;
                        }
                        break;
                    default:
                        break;
                }
            } catch (NumberFormatException e) {
                throw new SAXException("<" + qName + "> has a value that is not a number (" + e.getMessage() + ")");
            }
        }

        @Override
        public void endElement(String uri, String localName, String qName) {
            if (qName.equals("FilteredTracks")) {
                inFiltered = false;
            } else if (qName.equals("Track")) {
                currentTrack = -1;
            }
        }

        private static double number(Attributes a, String name, double fallback) {
            String v = a.getValue(name);
            if (v == null || v.trim().isEmpty()) {
                return fallback;
            }
            double d = Double.parseDouble(v.trim());
            if (!Double.isFinite(d)) {
                throw new NumberFormatException(name + "=" + v);
            }
            return d;
        }
    }

    // ------------------------------------------------------------------
    // Tables
    // ------------------------------------------------------------------

    private static final String[] TRACK_COLUMNS = {"track_id", "trackid", "track id", "track", "tracklet_id",
        "particle", "lineage_id", "id"};
    private static final String[] FRAME_COLUMNS = {"frame", "t", "time_index", "timepoint", "time point",
        "frame_number", "time", "position_t"};
    private static final String[] X_COLUMNS = {"x", "position_x", "pos_x", "centroid_x", "x_px", "x_pixel",
        "object_center_0", "centroid-1", "x [px]", "x (px)"};
    private static final String[] Y_COLUMNS = {"y", "position_y", "pos_y", "centroid_y", "y_px", "y_pixel",
        "object_center_1", "centroid-0", "y [px]", "y (px)"};
    private static final String[] PARENT_COLUMNS = {"parent_track_id", "parenttrackid", "parent_id", "parent",
        "mother", "mother_id"};
    private static final String[] NODE_COLUMNS = {"id", "node_id", "spot_id", "label"};

    /**
     * Reads a table with one row per position. It needs a column for the
     * frame, one for x and one for y, and either a column that names the track
     * of each row (with an optional column for the track it split off from) or
     * a column with an ID for each row and one with the ID of the row before it
     * in the same track. The columns may be in any order and are found by
     * their names; values may be separated by commas, tabs, semicolons or
     * spaces.
     */
    static TrackImport readTable(File file) throws IOException {
        return readTable(file, null, null);
    }

    static TrackImport readTable(File file, BooleanSupplier cancelled, BiConsumer<Integer, Integer> progress)
            throws IOException {
        byte[] bytes;
        try (InputStream in = watched(file, cancelled, progress)) {
            bytes = in.readAllBytes();
        }
        List<String> lines;
        try {
            lines = linesOf(bytes, StandardCharsets.UTF_8);
        } catch (java.nio.charset.CharacterCodingException e) {
            lines = linesOf(bytes, StandardCharsets.ISO_8859_1);
        }
        return readTable(lines, file.getName());
    }

    /** The lines of a text, as Files.readAllLines splits them; a byte that is not in the charset is an error. */
    private static List<String> linesOf(byte[] bytes, java.nio.charset.Charset charset) throws IOException {
        java.nio.charset.CharsetDecoder decoder = charset.newDecoder()
            .onMalformedInput(java.nio.charset.CodingErrorAction.REPORT)
            .onUnmappableCharacter(java.nio.charset.CodingErrorAction.REPORT);
        List<String> lines = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(
                new java.io.InputStreamReader(new java.io.ByteArrayInputStream(bytes), decoder))) {
            for (String line = reader.readLine(); line != null; line = reader.readLine()) {
                lines.add(line);
            }
        }
        return lines;
    }

    static TrackImport readTable(List<String> lines, String name) throws IOException {
        int headerIndex = -1;
        for (int i = 0; i < lines.size(); i++) {
            String line = stripBom(lines.get(i)).trim();
            if (!line.isEmpty() && !line.startsWith("#")) {
                headerIndex = i;
                break;
            }
        }
        if (headerIndex < 0) {
            throw new IOException(name + " is empty.");
        }
        String headerLine = stripBom(lines.get(headerIndex));
        char separator = separator(headerLine);
        String[] header = split(headerLine, separator);
        Map<String, Integer> columns = new HashMap<>();
        for (int i = 0; i < header.length; i++) {
            columns.putIfAbsent(header[i].trim().toLowerCase(Locale.ROOT), i);
        }
        Integer frameCol = first(columns, FRAME_COLUMNS);
        Integer xCol = first(columns, X_COLUMNS);
        Integer yCol = first(columns, Y_COLUMNS);
        if (frameCol == null || xCol == null || yCol == null) {
            throw new IOException(name + " needs columns for the frame, x and y of each position (for example "
                + "frame, x, y). Its columns are: " + String.join(", ", header) + ".");
        }
        Integer trackCol = first(columns, TRACK_COLUMNS);
        Integer parentCol = first(columns, PARENT_COLUMNS);
        Integer nodeCol = first(columns, NODE_COLUMNS);

        List<String[]> rows = new ArrayList<>();
        int unreadable = 0;
        String unitRowX = null;
        boolean decimalComma = separator == ';';
        for (int i = headerIndex + 1; i < lines.size(); i++) {
            String line = lines.get(i);
            if (line.trim().isEmpty() || line.trim().startsWith("#")) {
                continue;
            }
            String[] cells = split(line, separator);
            if (cells.length <= Math.max(frameCol, Math.max(xCol, yCol))
                    || !isNumber(cells[frameCol], decimalComma) || !isNumber(cells[xCol], decimalComma)
                    || !isNumber(cells[yCol], decimalComma)) {
                // TrackMate writes three more header rows; the last one holds the units.
                if (rows.isEmpty() && cells.length > xCol && cells[xCol].trim().startsWith("(")) {
                    unitRowX = cells[xCol].trim().replaceAll("[()]", "");
                }
                if (!rows.isEmpty() || i > headerIndex + 3) {
                    unreadable++;
                }
                continue;
            }
            rows.add(cells);
        }
        if (rows.isEmpty()) {
            throw new IOException(name + " has no row with a number for the frame, x and y.");
        }

        // A column named "id" is the track of each row in some programs and the ID of
        // the row itself in others: an ID that repeats names a track. A table with an
        // ID for each row and the ID of the row before it is a graph.
        boolean parentNamesTrack = parentCol != null
            && (parentCol.equals(columns.get("parent_track_id")) || parentCol.equals(columns.get("parenttrackid")));
        boolean graphTable = false;
        if (nodeCol != null && parentCol != null && !parentNamesTrack) {
            Set<String> ids = new HashSet<>();
            graphTable = true;
            for (String[] row : rows) {
                if (row.length <= nodeCol || !ids.add(row[nodeCol].trim())) {
                    graphTable = false;
                    break;
                }
            }
        }
        if (!graphTable && trackCol == null) {
            throw new IOException(name + " needs a column that names the track of each position (for example "
                + "track_id). Its columns are: " + String.join(", ", header) + ".");
        }

        double[] times = new double[rows.size()];
        boolean whole = true;
        for (int i = 0; i < times.length; i++) {
            times[i] = parse(rows.get(i)[frameCol], decimalComma);
            whole &= Math.abs(times[i] - Math.rint(times[i])) < 1e-6;
        }
        int[] frames;
        if (whole) {
            frames = new int[times.length];
            for (int i = 0; i < times.length; i++) {
                frames[i] = (int) Math.rint(times[i]);
            }
        } else {
            frames = framesFromTimes(times);
        }

        TrackImport result;
        if (graphTable) {
            result = new TrackImport(Format.TABLE, graphFromRows(rows, frames, nodeCol, parentCol, xCol, yCol,
                decimalComma));
        } else {
            result = new TrackImport(Format.TABLE, tracksFromRows(rows, frames, trackCol, parentCol, xCol, yCol,
                decimalComma));
        }
        if (!whole) {
            result.notes.add("The column " + header[frameCol].trim() + " holds times that are not whole numbers; "
                + "RIPPLE took the smallest step between two times as one frame.");
        }
        result.spaceUnit = unitRowX;
        if (unreadable > 0) {
            result.notes.add(count(unreadable, "row") + " without a number for the frame, x or y "
                + (unreadable == 1 ? "was" : "were") + " left out.");
        }
        if (result.graph.nodeCount() == 0) {
            throw new IOException(name + " has no position that belongs to a track.");
        }
        return result;
    }

    private static TrackGraph tracksFromRows(List<String[]> rows, int[] frames, int trackCol, Integer parentCol,
                                             int xCol, int yCol, boolean decimalComma) {
        Map<String, Long> numberOf = new LinkedHashMap<>();
        Set<Long> taken = new HashSet<>();
        // Tracks keep their own numbers where the file has numbers.
        for (String[] row : rows) {
            String key = trackKey(row, trackCol);
            if (key != null && !numberOf.containsKey(key) && key.matches("\\d{1,15}")) {
                numberOf.put(key, Long.parseLong(key));
                taken.add(Long.parseLong(key));
            }
        }
        long next = 1;
        Map<Long, TreeMap<Integer, double[]>> points = new LinkedHashMap<>();
        Map<Long, String> parentKeys = new HashMap<>();
        for (int i = 0; i < rows.size(); i++) {
            String[] row = rows.get(i);
            String key = trackKey(row, trackCol);
            if (key == null) {
                continue;  // a detection that belongs to no track
            }
            Long number = numberOf.get(key);
            if (number == null) {
                while (taken.contains(next)) {
                    next++;
                }
                number = next;
                taken.add(next);
                numberOf.put(key, number);
            }
            points.computeIfAbsent(number, k -> new TreeMap<>())
                .putIfAbsent(frames[i], new double[]{parse(row[xCol], decimalComma), parse(row[yCol], decimalComma)});
            if (parentCol != null && row.length > parentCol) {
                String parent = trackKey(row, parentCol);
                if (parent != null && !parent.equals(key)) {
                    parentKeys.putIfAbsent(number, parent);
                }
            }
        }
        Map<Long, Long> parents = new HashMap<>();
        for (Map.Entry<Long, String> e : parentKeys.entrySet()) {
            Long parent = numberOf.get(e.getValue());
            if (parent != null) {
                parents.put(e.getKey(), parent);
            }
        }
        return TrackGraph.fromTracks(points, parents);
    }

    private static TrackGraph graphFromRows(List<String[]> rows, int[] frames, int nodeCol, int parentCol, int xCol,
                                            int yCol, boolean decimalComma) {
        TrackGraph graph = new TrackGraph();
        Map<String, Long> idOf = new HashMap<>();
        for (int i = 0; i < rows.size(); i++) {
            String[] row = rows.get(i);
            long id = i + 1L;
            idOf.put(row[nodeCol].trim(), id);
            graph.addNode(id, frames[i], parse(row[xCol], decimalComma), parse(row[yCol], decimalComma));
        }
        for (String[] row : rows) {
            String parentKey = trackKey(row, parentCol);
            Long parent = parentKey == null ? null : idOf.get(parentKey);
            Long self = idOf.get(row[nodeCol].trim());
            if (parent != null && !parent.equals(self)) {
                graph.addEdge(parent, self);
            }
        }
        return graph;
    }

    /** The track a row names, or null when it names none (an empty cell, None, NaN or a negative number). */
    private static String trackKey(String[] row, int column) {
        if (row.length <= column) {
            return null;
        }
        String v = row[column].trim();
        String lower = v.toLowerCase(Locale.ROOT);
        if (v.isEmpty() || lower.equals("none") || lower.equals("nan") || lower.equals("null") || lower.equals("na")
                || v.startsWith("-")) {
            return null;
        }
        // 12.0 and 12 are the same track (pandas writes whole numbers as floats when a column has gaps).
        if (v.matches("\\d+\\.0+")) {
            v = v.substring(0, v.indexOf('.'));
        }
        return v;
    }

    private static Integer first(Map<String, Integer> columns, String[] names) {
        for (String n : names) {
            Integer col = columns.get(n);
            if (col != null) {
                return col;
            }
        }
        return null;
    }

    /** The character that separates the values of a header line: tab, semicolon, comma, or a space. */
    static char separator(String header) {
        for (char c : new char[]{'\t', ';', ','}) {
            if (header.indexOf(c) >= 0) {
                return c;
            }
        }
        return ' ';
    }

    /** Splits a line; values may be in double quotes, and a doubled quote inside them is one quote. */
    static String[] split(String line, char separator) {
        if (separator == ' ') {
            String trimmed = line.trim();
            return trimmed.isEmpty() ? new String[0] : trimmed.split("\\s+");
        }
        List<String> out = new ArrayList<>();
        StringBuilder cell = new StringBuilder();
        boolean quoted = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (quoted) {
                if (c == '"' && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    cell.append('"');
                    i++;
                } else if (c == '"') {
                    quoted = false;
                } else {
                    cell.append(c);
                }
            } else if (c == '"') {
                quoted = true;
            } else if (c == separator) {
                out.add(cell.toString());
                cell.setLength(0);
            } else {
                cell.append(c);
            }
        }
        out.add(cell.toString());
        return out.toArray(new String[0]);
    }

    private static boolean isNumber(String cell, boolean decimalComma) {
        try {
            return Double.isFinite(parse(cell, decimalComma));
        } catch (NumberFormatException e) {
            return false;
        }
    }

    private static double parse(String cell, boolean decimalComma) {
        String v = cell.trim();
        if (decimalComma && v.indexOf(',') >= 0 && v.indexOf('.') < 0) {
            v = v.replace(',', '.');
        }
        return Double.parseDouble(v);
    }

    static String stripBom(String line) {
        return line != null && !line.isEmpty() && line.charAt(0) == '﻿' ? line.substring(1) : line;
    }

    private static String count(int n, String noun) {
        return n + " " + noun + (n == 1 ? "" : "s");
    }

    // ------------------------------------------------------------------
    // Fitting the graph to a video
    // ------------------------------------------------------------------

    /**
     * Frames by which the file's frame numbers are off from RIPPLE's, which
     * count from 0: -1 for a file that counts from 1 (its first frame is 1 and
     * its last is one past the video's last), else 0.
     */
    static int frameOffset(int[] span, int videoFrames) {
        return span != null && span[0] >= 1 && span[1] == videoFrames ? -1 : 0;
    }

    /**
     * Frame numbers for times that are not whole numbers (seconds, minutes):
     * each time divided by the smallest step between two different times.
     */
    static int[] framesFromTimes(double[] times) {
        double[] sorted = times.clone();
        java.util.Arrays.sort(sorted);
        double step = Double.POSITIVE_INFINITY;
        for (int i = 1; i < sorted.length; i++) {
            double d = sorted[i] - sorted[i - 1];
            if (d > 1e-9 && d < step) {
                step = d;
            }
        }
        int[] frames = new int[times.length];
        if (!Double.isFinite(step)) {
            return frames;
        }
        for (int i = 0; i < times.length; i++) {
            frames[i] = (int) Math.round(times[i] / step);
        }
        return frames;
    }
}
