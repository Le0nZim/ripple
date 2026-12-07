package com.ripple;

import org.w3c.dom.Document;
import org.w3c.dom.Element;

import javax.xml.parsers.DocumentBuilderFactory;
import javax.xml.transform.OutputKeys;
import javax.xml.transform.Transformer;
import javax.xml.transform.TransformerFactory;
import javax.xml.transform.dom.DOMSource;
import javax.xml.transform.stream.StreamResult;
import java.awt.Point;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * Writes tracks in formats other programs read: TrackMate XML (Fiji) and NumPy
 * arrays (.npz) laid out like point-tracking benchmarks (TAP-Vid style).
 *
 * Positions are given in working-resolution pixels with the factors that scale them
 * to the original video (as RIPPLE stores them); both writers export original
 * pixels, and TrackMate additionally physical units from the {@link Calibration}.
 */
public final class TrackExport {

    private TrackExport() {
    }

    /** What the writers need to know about the video. */
    public static final class VideoInfo {
        public final String fileName;
        public final String folder;
        /** Original-resolution size. */
        public final int width;
        public final int height;
        public final int frames;

        public VideoInfo(String path, int width, int height, int frames) {
            File f = new File(path == null ? "video" : path);
            this.fileName = f.getName();
            File parent = f.getAbsoluteFile().getParentFile();
            String folder = parent == null ? "" : parent.getPath();
            this.folder = folder.endsWith(File.separator) ? folder : folder + File.separator;
            this.width = width;
            this.height = height;
            this.frames = frames;
        }
    }

    // ------------------------------------------------------------------
    // TrackMate XML
    // ------------------------------------------------------------------

    /** TrackMate XML without cell divisions; see the full method. */
    public static void writeTrackMate(File out, List<String> trackIds, Map<String, Map<Integer, Point>> tracks,
                                      Map<String, Set<Integer>> hidden, VideoInfo video,
                                      double scaleX, double scaleY, Calibration cal, double spotRadius) throws Exception {
        writeTrackMate(out, trackIds, tracks, hidden, null, video, scaleX, scaleY, cal, spotRadius);
    }

    /**
     * TrackMate XML that Fiji opens with Plugins > Tracking > Load a TrackMate file.
     * Hidden (occluded) frames are left out; TrackMate links the positions on either
     * side with an edge that skips them, as it does for its own gap closing.
     * A mother and her daughters (from {@code parents}, daughter to mother) form one
     * TrackMate track, with an edge from the mother's last position to each
     * daughter's first, which is how TrackMate stores a division.
     */
    public static void writeTrackMate(File out, List<String> trackIds, Map<String, Map<Integer, Point>> tracks,
                                      Map<String, Set<Integer>> hidden, Map<String, String> parents, VideoInfo video,
                                      double scaleX, double scaleY, Calibration cal, double spotRadius) throws Exception {
        Document doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().newDocument();
        Element root = doc.createElement("TrackMate");
        root.setAttribute("version", "7.14.0");
        doc.appendChild(root);
        Element log = doc.createElement("Log");
        log.setTextContent("Exported from RIPPLE.");
        root.appendChild(log);

        String spaceUnit = cal.hasSpace() ? ("µm".equals(cal.spaceUnit) ? "micron" : cal.spaceUnit) : "pixel";
        String timeUnit = cal.hasTime() ? cal.timeUnit : "frame";
        Element model = doc.createElement("Model");
        model.setAttribute("spatialunits", spaceUnit);
        model.setAttribute("timeunits", timeUnit);
        root.appendChild(model);
        model.appendChild(featureDeclarations(doc));

        // Spots, grouped by frame.
        TreeMap<Integer, List<Element>> spotsByFrame = new TreeMap<>();
        List<List<int[]>> trackSpots = new ArrayList<>();  // per track: {frame, spotId}
        int nextSpot = 0;
        for (String id : trackIds) {
            List<int[]> spots = new ArrayList<>();
            Map<Integer, Point> positions = tracks.get(id);
            Set<Integer> h = hidden == null ? null : hidden.get(id);
            if (positions != null) {
                for (Map.Entry<Integer, Point> e : new TreeMap<>(positions).entrySet()) {
                    if (e.getValue() == null || (h != null && h.contains(e.getKey()))) {
                        continue;
                    }
                    int frame = e.getKey();
                    Element spot = doc.createElement("Spot");
                    spot.setAttribute("ID", Integer.toString(nextSpot));
                    spot.setAttribute("name", id + " f" + frame);
                    spot.setAttribute("QUALITY", "1.0");
                    spot.setAttribute("POSITION_X", num(e.getValue().x * scaleX * cal.pixelSize));
                    spot.setAttribute("POSITION_Y", num(e.getValue().y * scaleY * cal.pixelSize));
                    spot.setAttribute("POSITION_Z", "0.0");
                    spot.setAttribute("POSITION_T", num(frame * cal.frameInterval));
                    spot.setAttribute("FRAME", Integer.toString(frame));
                    spot.setAttribute("RADIUS", num(spotRadius * cal.pixelSize));
                    spot.setAttribute("VISIBILITY", "1");
                    spotsByFrame.computeIfAbsent(frame, k -> new ArrayList<>()).add(spot);
                    spots.add(new int[]{frame, nextSpot});
                    nextSpot++;
                }
            }
            trackSpots.add(spots);
        }
        Element allSpots = doc.createElement("AllSpots");
        allSpots.setAttribute("nspots", Integer.toString(nextSpot));
        for (Map.Entry<Integer, List<Element>> e : spotsByFrame.entrySet()) {
            Element inFrame = doc.createElement("SpotsInFrame");
            inFrame.setAttribute("frame", Integer.toString(e.getKey()));
            for (Element spot : e.getValue()) {
                inFrame.appendChild(spot);
            }
            allSpots.appendChild(inFrame);
        }
        model.appendChild(allSpots);

        Element allTracks = doc.createElement("AllTracks");
        Element filtered = doc.createElement("FilteredTracks");
        int trackIndex = 0;
        for (List<Integer> family : lineages(trackIds, parents)) {
            List<int[]> edges = new ArrayList<>();  // {source spot, target spot}
            int spotCount = 0;
            int gapCount = 0;
            int first = Integer.MAX_VALUE;
            int last = Integer.MIN_VALUE;
            for (int t : family) {
                List<int[]> spots = trackSpots.get(t);
                spotCount += spots.size();
                gapCount += gaps(spots);
                for (int i = 1; i < spots.size(); i++) {
                    edges.add(new int[]{spots.get(i - 1)[1], spots.get(i)[1]});
                }
                if (!spots.isEmpty()) {
                    first = Math.min(first, spots.get(0)[0]);
                    last = Math.max(last, spots.get(spots.size() - 1)[0]);
                }
                String mother = parents == null ? null : parents.get(trackIds.get(t));
                int m = mother == null ? -1 : trackIds.indexOf(mother);
                if (m >= 0 && family.contains(m) && !trackSpots.get(m).isEmpty() && !spots.isEmpty()) {
                    List<int[]> motherSpots = trackSpots.get(m);
                    edges.add(new int[]{motherSpots.get(motherSpots.size() - 1)[1], spots.get(0)[1]});
                }
            }
            if (edges.isEmpty()) {
                continue;  // TrackMate tracks need at least one link
            }
            Element track = doc.createElement("Track");
            track.setAttribute("name", trackIds.get(family.get(0)));
            track.setAttribute("TRACK_ID", Integer.toString(trackIndex));
            track.setAttribute("TRACK_INDEX", Integer.toString(trackIndex));
            track.setAttribute("NUMBER_SPOTS", Integer.toString(spotCount));
            track.setAttribute("NUMBER_GAPS", Integer.toString(gapCount));
            track.setAttribute("TRACK_START", num(first * cal.frameInterval));
            track.setAttribute("TRACK_STOP", num(last * cal.frameInterval));
            track.setAttribute("TRACK_DURATION", num((last - first) * cal.frameInterval));
            for (int[] e : edges) {
                Element edge = doc.createElement("Edge");
                edge.setAttribute("SPOT_SOURCE_ID", Integer.toString(e[0]));
                edge.setAttribute("SPOT_TARGET_ID", Integer.toString(e[1]));
                edge.setAttribute("LINK_COST", "0.0");
                track.appendChild(edge);
            }
            allTracks.appendChild(track);
            Element trackId = doc.createElement("TrackID");
            trackId.setAttribute("TRACK_ID", Integer.toString(trackIndex));
            filtered.appendChild(trackId);
            trackIndex++;
        }
        model.appendChild(allTracks);
        model.appendChild(filtered);

        Element settings = doc.createElement("Settings");
        Element imageData = doc.createElement("ImageData");
        imageData.setAttribute("filename", video.fileName);
        imageData.setAttribute("folder", video.folder);
        imageData.setAttribute("width", Integer.toString(video.width));
        imageData.setAttribute("height", Integer.toString(video.height));
        imageData.setAttribute("nslices", "1");
        imageData.setAttribute("nframes", Integer.toString(video.frames));
        imageData.setAttribute("pixelwidth", num(cal.pixelSize));
        imageData.setAttribute("pixelheight", num(cal.pixelSize));
        imageData.setAttribute("voxeldepth", "1.0");
        imageData.setAttribute("timeinterval", num(cal.frameInterval));
        settings.appendChild(imageData);
        Element basic = doc.createElement("BasicSettings");
        basic.setAttribute("xstart", "0");
        basic.setAttribute("xend", Integer.toString(Math.max(0, video.width - 1)));
        basic.setAttribute("ystart", "0");
        basic.setAttribute("yend", Integer.toString(Math.max(0, video.height - 1)));
        basic.setAttribute("zstart", "0");
        basic.setAttribute("zend", "0");
        basic.setAttribute("tstart", "0");
        basic.setAttribute("tend", Integer.toString(Math.max(0, video.frames - 1)));
        settings.appendChild(basic);
        Element detector = doc.createElement("DetectorSettings");
        detector.setAttribute("DETECTOR_NAME", "MANUAL_DETECTOR");
        detector.setAttribute("RADIUS", num(spotRadius * cal.pixelSize));
        settings.appendChild(detector);
        Element initialFilter = doc.createElement("InitialSpotFilter");
        initialFilter.setAttribute("feature", "QUALITY");
        initialFilter.setAttribute("value", "0.0");
        initialFilter.setAttribute("isabove", "true");
        settings.appendChild(initialFilter);
        settings.appendChild(doc.createElement("SpotFilterCollection"));
        Element tracker = doc.createElement("TrackerSettings");
        tracker.setAttribute("TRACKER_NAME", "MANUAL_TRACKER");
        settings.appendChild(tracker);
        settings.appendChild(doc.createElement("TrackFilterCollection"));
        root.appendChild(settings);
        Element gui = doc.createElement("GUIState");
        gui.setAttribute("state", "ConfigureViews");
        root.appendChild(gui);

        Transformer tf = TransformerFactory.newInstance().newTransformer();
        tf.setOutputProperty(OutputKeys.INDENT, "yes");
        tf.setOutputProperty(OutputKeys.ENCODING, "UTF-8");
        tf.setOutputProperty("{http://xml.apache.org/xslt}indent-amount", "2");
        File part = SafeFiles.temporaryFor(out);
        try {
            try (OutputStream os = new FileOutputStream(part)) {
                tf.transform(new DOMSource(doc), new StreamResult(os));
            }
            SafeFiles.commit(part, out);
        } finally {
            java.nio.file.Files.deleteIfExists(part.toPath());
        }
    }

    /**
     * Track indices grouped by lineage: each group is a first ancestor followed by
     * its descendants, in the order of {@code trackIds}. Without divisions every
     * track is its own group.
     */
    static List<List<Integer>> lineages(List<String> trackIds, Map<String, String> parents) {
        java.util.LinkedHashMap<String, List<Integer>> groups = new java.util.LinkedHashMap<>();
        for (int t = 0; t < trackIds.size(); t++) {
            String root = trackIds.get(t);
            int guard = 0;
            while (parents != null && parents.containsKey(root) && trackIds.contains(parents.get(root))
                    && guard++ <= trackIds.size()) {
                root = parents.get(root);
            }
            groups.computeIfAbsent(root, k -> new ArrayList<>()).add(t);
        }
        List<List<Integer>> out = new ArrayList<>();
        for (Map.Entry<String, List<Integer>> e : groups.entrySet()) {
            List<Integer> members = e.getValue();
            int rootIndex = trackIds.indexOf(e.getKey());
            members.sort((a, b) -> a == rootIndex ? -1 : b == rootIndex ? 1 : Integer.compare(a, b));
            out.add(members);
        }
        return out;
    }

    private static int gaps(List<int[]> spots) {
        int gaps = 0;
        for (int i = 1; i < spots.size(); i++) {
            if (spots.get(i)[0] - spots.get(i - 1)[0] > 1) {
                gaps++;
            }
        }
        return gaps;
    }

    private static Element featureDeclarations(Document doc) {
        Element decl = doc.createElement("FeatureDeclarations");
        Element spot = doc.createElement("SpotFeatures");
        feature(doc, spot, "QUALITY", "Quality", "Quality", "QUALITY", false);
        feature(doc, spot, "POSITION_X", "X", "X", "POSITION", false);
        feature(doc, spot, "POSITION_Y", "Y", "Y", "POSITION", false);
        feature(doc, spot, "POSITION_Z", "Z", "Z", "POSITION", false);
        feature(doc, spot, "POSITION_T", "T", "T", "TIME", false);
        feature(doc, spot, "FRAME", "Frame", "Frame", "NONE", true);
        feature(doc, spot, "RADIUS", "Radius", "R", "LENGTH", false);
        feature(doc, spot, "VISIBILITY", "Visibility", "Visibility", "NONE", true);
        decl.appendChild(spot);
        Element edge = doc.createElement("EdgeFeatures");
        feature(doc, edge, "SPOT_SOURCE_ID", "Source spot ID", "Source ID", "NONE", true);
        feature(doc, edge, "SPOT_TARGET_ID", "Target spot ID", "Target ID", "NONE", true);
        feature(doc, edge, "LINK_COST", "Edge cost", "Cost", "COST", false);
        decl.appendChild(edge);
        Element track = doc.createElement("TrackFeatures");
        feature(doc, track, "TRACK_ID", "Track ID", "ID", "NONE", true);
        feature(doc, track, "TRACK_INDEX", "Track index", "Index", "NONE", true);
        feature(doc, track, "NUMBER_SPOTS", "Number of spots in track", "N spots", "NONE", true);
        feature(doc, track, "NUMBER_GAPS", "Number of gaps", "N gaps", "NONE", true);
        feature(doc, track, "TRACK_START", "Track start", "Track start", "TIME", false);
        feature(doc, track, "TRACK_STOP", "Track stop", "Track stop", "TIME", false);
        feature(doc, track, "TRACK_DURATION", "Track duration", "Duration", "TIME", false);
        decl.appendChild(track);
        return decl;
    }

    private static void feature(Document doc, Element parent, String key, String name, String shortName,
                                String dimension, boolean isInt) {
        Element f = doc.createElement("Feature");
        f.setAttribute("feature", key);
        f.setAttribute("name", name);
        f.setAttribute("shortname", shortName);
        f.setAttribute("dimension", dimension);
        f.setAttribute("isint", Boolean.toString(isInt));
        parent.appendChild(f);
    }

    private static String num(double v) {
        return Double.toString(v);
    }

    // ------------------------------------------------------------------
    // NumPy arrays (.npz)
    // ------------------------------------------------------------------

    /**
     * Arrays for Python: {@code tracks} (N, T, 2) float32 x, y in original pixels
     * (NaN where the track has no position), {@code occluded} (N, T) bool (true when
     * hidden or without a position), {@code track_ids} (N,) str, and the calibration
     * ({@code pixel_size}, {@code space_unit}, {@code frame_interval}, {@code time_unit})
     * plus {@code video_name}. Load with {@code numpy.load(path)}.
     */
    public static void writeNpz(File out, List<String> trackIds, Map<String, Map<Integer, Point>> tracks,
                                Map<String, Set<Integer>> hidden, int totalFrames, double scaleX, double scaleY,
                                Calibration cal, String videoName) throws IOException {
        int n = trackIds.size();
        int t = Math.max(0, totalFrames);
        float[] xy = new float[n * t * 2];
        boolean[] occluded = new boolean[n * t];
        java.util.Arrays.fill(xy, Float.NaN);
        java.util.Arrays.fill(occluded, true);
        for (int i = 0; i < n; i++) {
            Map<Integer, Point> positions = tracks.get(trackIds.get(i));
            Set<Integer> h = hidden == null ? null : hidden.get(trackIds.get(i));
            if (positions == null) {
                continue;
            }
            for (Map.Entry<Integer, Point> e : positions.entrySet()) {
                Integer f = e.getKey();
                Point p = e.getValue();
                if (f == null || p == null || f < 0 || f >= t) {
                    continue;
                }
                xy[(i * t + f) * 2] = (float) (p.x * scaleX);
                xy[(i * t + f) * 2 + 1] = (float) (p.y * scaleY);
                occluded[i * t + f] = h != null && h.contains(f);
            }
        }
        File part = SafeFiles.temporaryFor(out);
        try (ZipOutputStream zip = new ZipOutputStream(new FileOutputStream(part))) {
            putNpy(zip, "tracks", "<f4", new int[]{n, t, 2}, floats(xy));
            putNpy(zip, "occluded", "|b1", new int[]{n, t}, bools(occluded));
            putNpy(zip, "track_ids", unicodeDescr(trackIds), new int[]{n}, unicode(trackIds));
            putNpy(zip, "pixel_size", "<f8", new int[0], doubles(cal.pixelSize));
            putNpy(zip, "frame_interval", "<f8", new int[0], doubles(cal.frameInterval));
            putNpy(zip, "space_unit", unicodeDescr(List.of(cal.spaceUnit)), new int[0], unicode(List.of(cal.spaceUnit)));
            putNpy(zip, "time_unit", unicodeDescr(List.of(cal.timeUnit)), new int[0], unicode(List.of(cal.timeUnit)));
            String name = videoName == null ? "" : videoName;
            putNpy(zip, "video_name", unicodeDescr(List.of(name)), new int[0], unicode(List.of(name)));
        } catch (IOException | RuntimeException e) {
            java.nio.file.Files.deleteIfExists(part.toPath());
            throw e;
        }
        SafeFiles.commit(part, out);
    }

    /** One .npy file (format version 1.0) inside the archive. */
    static void putNpy(ZipOutputStream zip, String name, String descr, int[] shape, byte[] data) throws IOException {
        zip.putNextEntry(new ZipEntry(name + ".npy"));
        zip.write(npyHeader(descr, shape));
        zip.write(data);
        zip.closeEntry();
    }

    static byte[] npyHeader(String descr, int[] shape) {
        StringBuilder sh = new StringBuilder("(");
        for (int i = 0; i < shape.length; i++) {
            sh.append(shape[i]);
            sh.append(shape.length == 1 ? "," : (i < shape.length - 1 ? ", " : ""));
        }
        sh.append(")");
        String dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
        // Magic (6) + version (2) + length (2) + dict, padded with spaces to a multiple of 64, ending in \n.
        int unpadded = 10 + dict.length() + 1;
        int padding = (64 - unpadded % 64) % 64;
        String header = dict + " ".repeat(padding) + "\n";
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        bytes.write(0x93);
        bytes.writeBytes("NUMPY".getBytes(StandardCharsets.US_ASCII));
        bytes.write(1);
        bytes.write(0);
        int len = header.length();
        bytes.write(len & 0xff);
        bytes.write((len >> 8) & 0xff);
        bytes.writeBytes(header.getBytes(StandardCharsets.US_ASCII));
        return bytes.toByteArray();
    }

    private static byte[] floats(float[] values) {
        ByteBuffer b = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) {
            b.putFloat(v);
        }
        return b.array();
    }

    private static byte[] doubles(double... values) {
        ByteBuffer b = ByteBuffer.allocate(values.length * 8).order(ByteOrder.LITTLE_ENDIAN);
        for (double v : values) {
            b.putDouble(v);
        }
        return b.array();
    }

    private static byte[] bools(boolean[] values) {
        byte[] out = new byte[values.length];
        for (int i = 0; i < values.length; i++) {
            out[i] = (byte) (values[i] ? 1 : 0);
        }
        return out;
    }

    /** NumPy fixed-width unicode type wide enough for every string (at least 1). */
    static String unicodeDescr(List<String> values) {
        int width = 1;
        for (String s : values) {
            width = Math.max(width, s.codePointCount(0, s.length()));
        }
        return "<U" + width;
    }

    /** UTF-32LE, each string padded with zeros to the common width. */
    static byte[] unicode(List<String> values) {
        int width = Integer.parseInt(unicodeDescr(values).substring(2));
        ByteBuffer b = ByteBuffer.allocate(values.size() * width * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (String s : values) {
            int[] cps = s.codePoints().toArray();
            for (int i = 0; i < width; i++) {
                b.putInt(i < cps.length ? cps[i] : 0);
            }
        }
        return b.array();
    }

    static String describe(Calibration cal) {
        String space = cal.hasSpace() ? Calibration.trim(cal.pixelSize) + " " + cal.spaceUnit + " per pixel"
            : "distances in pixels";
        String time = cal.hasTime() ? Calibration.trim(cal.frameInterval) + " " + cal.timeUnit + " per frame"
            : "times in frames";
        return space + ", " + time;
    }
}
