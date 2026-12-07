package com.ripple;

import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.io.FileSaver;
import ij.process.ImageProcessor;
import ij.process.ShortProcessor;

import java.awt.Point;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.BooleanSupplier;

/**
 * Tracks in the Cell Tracking Challenge (CTC) format, which most trackers that
 * segment their objects can write: a text file with one line per track,
 * {@code L B E P} (label, first frame, last frame, and the label of the parent
 * or 0), next to one 16-bit label image per frame in which every pixel of an
 * object holds its track's label.
 * Results use {@code res_track.txt} with {@code mask000.tif ...}; ground truth uses
 * {@code man_track.txt} with {@code man_track000.tif ...}.
 *
 * Reading gives each track the centroid of its object on every frame. Writing gives
 * {@code man_track.txt} and one marker image per frame with a small disc at each
 * point, the format of the challenge's tracking ground truth.
 */
final class CtcFormat {

    private CtcFormat() {
    }

    /** One line of a CTC track file. */
    static final class Entry {
        final int label;
        final int begin;
        final int end;
        final int parent;

        Entry(int label, int begin, int end, int parent) {
            this.label = label;
            this.begin = begin;
            this.end = end;
            this.parent = parent;
        }
    }

    /** One imported track: centroid per frame (x, y in pixels), and its mother's label or 0. */
    static final class Track {
        final int label;
        final int parent;
        final TreeMap<Integer, double[]> centroids = new TreeMap<>();

        Track(int label, int parent) {
            this.label = label;
            this.parent = parent;
        }
    }

    /** Parses {@code L B E P} lines; blank lines and comments are skipped. */
    static List<Entry> parseTrackFile(List<String> lines) throws IOException {
        List<Entry> entries = new ArrayList<>();
        int lineNo = 0;
        for (String raw : lines) {
            lineNo++;
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            String[] parts = line.split("\\s+");
            if (parts.length < 4) {
                throw new IOException("Line " + lineNo + " has " + parts.length
                    + " values; a CTC track file has four per line (L B E P).");
            }
            try {
                int label = Integer.parseInt(parts[0]);
                int begin = Integer.parseInt(parts[1]);
                int end = Integer.parseInt(parts[2]);
                int parent = Integer.parseInt(parts[3]);
                if (label <= 0 || begin < 0 || end < begin || parent < 0) {
                    throw new IOException("Line " + lineNo + " is not a valid track: " + line);
                }
                entries.add(new Entry(label, begin, end, parent));
            } catch (NumberFormatException e) {
                throw new IOException("Line " + lineNo + " is not four whole numbers: " + line);
            }
        }
        if (entries.isEmpty()) {
            throw new IOException("The file lists no tracks.");
        }
        return entries;
    }

    /** Name stem of the label images that go with a track file. */
    static String maskPrefix(File trackFile) {
        String name = trackFile.getName().toLowerCase(Locale.ROOT);
        return name.startsWith("man_track") ? "man_track" : "mask";
    }

    /** The label image of a frame (mask007.tif, mask0007.tif, man_track007.tif ...), or null. */
    static File maskFile(File folder, String prefix, int frame) {
        for (String pattern : new String[]{"%03d", "%04d", "%d", "%05d"}) {
            for (String ext : new String[]{".tif", ".tiff"}) {
                File f = new File(folder, prefix + String.format(Locale.ROOT, pattern, frame) + ext);
                if (f.isFile()) {
                    return f;
                }
            }
        }
        return null;
    }

    /**
     * Reads a track file and the label images next to it.
     *
     * @param cancelled polled between frames; reading stops with an IOException when it returns true
     * @return tracks by label, in label order
     */
    static Map<Integer, Track> read(File trackFile, BooleanSupplier cancelled) throws IOException {
        return read(trackFile, cancelled, null);
    }

    /**
     * Same as {@link #read(File, BooleanSupplier)}, reporting (frames read, frames
     * in total) after each label image.
     */
    static Map<Integer, Track> read(File trackFile, BooleanSupplier cancelled,
                                    java.util.function.BiConsumer<Integer, Integer> progress) throws IOException {
        return readDataset(trackFile, cancelled, progress).tracks;
    }

    /** The tracks of a track file with what its label images say about the video. */
    static final class Dataset {
        final Map<Integer, Track> tracks = new LinkedHashMap<>();
        /** Size of the label images in pixels. */
        int width;
        int height;
        /** Frames between the first and the last track frame that have no label image. */
        int missingFrames;
    }

    /**
     * Reads a track file and the label images next to it.
     *
     * @param cancelled polled between frames; reading stops with an IOException when it returns true
     * @param progress  told (frames read, frames in total) after each label image, or null
     */
    static Dataset readDataset(File trackFile, BooleanSupplier cancelled,
                               java.util.function.BiConsumer<Integer, Integer> progress) throws IOException {
        List<String> lines;
        try {
            lines = Files.readAllLines(trackFile.toPath(), StandardCharsets.UTF_8);
        } catch (java.nio.charset.MalformedInputException e) {
            throw new IOException(trackFile.getName() + " is not a text file.");
        }
        if (!lines.isEmpty() && lines.get(0).startsWith("\uFEFF")) {
            lines.set(0, lines.get(0).substring(1));
        }
        List<Entry> entries = parseTrackFile(lines);
        File folder = trackFile.getAbsoluteFile().getParentFile();
        String prefix = maskPrefix(trackFile);
        int maxLabel = 0;
        int first = Integer.MAX_VALUE;
        int last = Integer.MIN_VALUE;
        Dataset dataset = new Dataset();
        Map<Integer, Track> tracks = dataset.tracks;
        for (Entry e : entries) {
            maxLabel = Math.max(maxLabel, e.label);
            first = Math.min(first, e.begin);
            last = Math.max(last, e.end);
        }
        entries.sort((a, b) -> Integer.compare(a.label, b.label));
        Map<Integer, Entry> byLabel = new TreeMap<>();
        for (Entry e : entries) {
            byLabel.put(e.label, e);
            tracks.put(e.label, new Track(e.label, e.parent));
        }
        int found = 0;
        for (int frame = first; frame <= last; frame++) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                throw new IOException("Import cancelled.");
            }
            File mask = maskFile(folder, prefix, frame);
            if (mask == null) {
                dataset.missingFrames++;
                continue;
            }
            ImagePlus image = IJ.openImage(mask.getAbsolutePath());
            if (image == null) {
                throw new IOException("Could not read " + mask.getName() + ".");
            }
            try {
                if (image.getStackSize() > 1) {
                    throw new IOException(mask.getName() + " is a stack of " + image.getStackSize()
                        + " images. RIPPLE reads 2D label images, one per frame.");
                }
                if (found == 0) {
                    dataset.width = image.getWidth();
                    dataset.height = image.getHeight();
                } else if (image.getWidth() != dataset.width || image.getHeight() != dataset.height) {
                    throw new IOException(mask.getName() + " is " + image.getWidth() + " x " + image.getHeight()
                        + " pixels, but the label images before it are " + dataset.width + " x " + dataset.height + ".");
                }
                addCentroids(image.getProcessor(), frame, maxLabel, byLabel, tracks);
            } finally {
                image.close();
            }
            found++;
            if (progress != null) {
                progress.accept(frame - first + 1, last - first + 1);
            }
        }
        if (found == 0) {
            throw new IOException("No label images were found next to " + trackFile.getName() + ". Expected "
                + prefix + "000.tif, " + prefix + "001.tif and so on in the same folder.");
        }
        return dataset;
    }

    /** Adds the centroid of every labelled cell on one frame to its track. */
    static void addCentroids(ImageProcessor ip, int frame, int maxLabel, Map<Integer, Entry> byLabel,
                             Map<Integer, Track> tracks) {
        int w = ip.getWidth();
        int h = ip.getHeight();
        long[] count = new long[maxLabel + 1];
        double[] sumX = new double[maxLabel + 1];
        double[] sumY = new double[maxLabel + 1];
        for (int y = 0; y < h; y++) {
            int row = y * w;
            for (int x = 0; x < w; x++) {
                int label = (int) ip.getf(row + x);
                if (label > 0 && label <= maxLabel) {
                    count[label]++;
                    sumX[label] += x;
                    sumY[label] += y;
                }
            }
        }
        for (int label = 1; label <= maxLabel; label++) {
            Entry e = byLabel.get(label);
            if (count[label] == 0 || e == null || frame < e.begin || frame > e.end) {
                continue;
            }
            tracks.get(label).centroids.put(frame, new double[]{sumX[label] / count[label], sumY[label] / count[label]});
        }
    }

    // ------------------------------------------------------------------
    // Writing
    // ------------------------------------------------------------------

    /** A track to write: positions in original-video pixels and the frames on which it is hidden. */
    static final class Output {
        final String id;
        final Map<Integer, Point> points;
        final java.util.Set<Integer> hidden;
        final String mother;

        Output(String id, Map<Integer, Point> points, java.util.Set<Integer> hidden, String mother) {
            this.id = id;
            this.points = points;
            this.hidden = hidden == null ? java.util.Collections.emptySet() : hidden;
            this.mother = mother;
        }
    }

    /**
     * The CTC lines for these tracks. A CTC track has no gaps, so a track whose
     * object is hidden for some frames continues under a new label whose mother
     * is the label before the gap, as the challenge's own ground truth does.
     *
     * @param segments filled with the label of every visible stretch: label to {track id, first, last}
     */
    static List<Entry> plan(List<Output> tracks, Map<Integer, Object[]> segments) {
        List<Entry> entries = new ArrayList<>();
        Map<String, Integer> lastLabel = new LinkedHashMap<>();
        Map<String, Integer> firstLabel = new LinkedHashMap<>();
        int next = 1;
        // Mothers before daughters, so a daughter can name its mother's last label.
        List<Output> ordered = new ArrayList<>(tracks);
        Map<String, String> mothers = new LinkedHashMap<>();
        for (Output o : tracks) {
            if (o.mother != null) {
                mothers.put(o.id, o.mother);
            }
        }
        Map<String, Integer> depths = new LinkedHashMap<>();
        for (Output o : tracks) {
            depths.put(o.id, depth(o, mothers, tracks.size()));
        }
        ordered.sort((a, b) -> Integer.compare(depths.get(a.id), depths.get(b.id)));
        for (Output t : ordered) {
            List<int[]> runs = visibleRuns(t);
            Integer previous = null;
            for (int[] run : runs) {
                int label = next++;
                int parent;
                if (previous != null) {
                    parent = previous;
                } else if (t.mother != null && lastLabel.containsKey(t.mother)) {
                    parent = lastLabel.get(t.mother);
                } else {
                    parent = 0;
                }
                entries.add(new Entry(label, run[0], run[1], parent));
                segments.put(label, new Object[]{t.id, run[0], run[1]});
                firstLabel.putIfAbsent(t.id, label);
                previous = label;
            }
            if (previous != null) {
                lastLabel.put(t.id, previous);
            }
        }
        entries.sort((a, b) -> Integer.compare(a.label, b.label));
        return entries;
    }

    private static int depth(Output t, Map<String, String> mothers, int tracks) {
        int d = 0;
        String m = t.mother;
        while (m != null && d <= tracks) {
            d++;
            m = mothers.get(m);
        }
        return d;
    }

    /** Stretches of consecutive frames on which the track has a visible position. */
    static List<int[]> visibleRuns(Output t) {
        List<int[]> runs = new ArrayList<>();
        int start = -1;
        int prev = -2;
        for (int frame : new TreeMap<>(t.points).keySet()) {
            if (t.points.get(frame) == null || t.hidden.contains(frame)) {
                continue;
            }
            if (frame != prev + 1) {
                if (start >= 0) {
                    runs.add(new int[]{start, prev});
                }
                start = frame;
            }
            prev = frame;
        }
        if (start >= 0) {
            runs.add(new int[]{start, prev});
        }
        return runs;
    }

    /**
     * Writes man_track.txt and man_track000.tif ... into {@code folder}: one marker
     * image per frame of the video, with a disc of the given radius (in pixels)
     * at every visible point, filled with its label.
     */
    static int write(File folder, List<Output> tracks, int width, int height, int frames, int radius,
                     BooleanSupplier cancelled) throws IOException {
        return write(folder, tracks, width, height, frames, radius, cancelled, null);
    }

    /** @param progress told the number of marker images written so far, or null */
    static int write(File folder, List<Output> tracks, int width, int height, int frames, int radius,
                     BooleanSupplier cancelled, java.util.function.IntConsumer progress) throws IOException {
        if (!folder.isDirectory() && !folder.mkdirs()) {
            throw new IOException("Could not create " + folder + ".");
        }
        Map<Integer, Object[]> segments = new LinkedHashMap<>();
        List<Entry> entries = plan(tracks, segments);
        try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(new File(folder, "man_track.txt").toPath(),
                StandardCharsets.UTF_8))) {
            for (Entry e : entries) {
                pw.println(e.label + " " + e.begin + " " + e.end + " " + e.parent);
            }
            if (pw.checkError()) {
                throw new IOException("Could not write man_track.txt.");
            }
        }
        Map<String, Output> byId = new LinkedHashMap<>();
        for (Output t : tracks) {
            byId.put(t.id, t);
        }
        int digits = frames > 1000 ? 4 : 3;
        int r2 = radius * radius;
        for (int frame = 0; frame < frames; frame++) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                throw new IOException("Export cancelled.");
            }
            if (progress != null) {
                progress.accept(frame);
            }
            short[] pixels = new short[width * height];
            for (Map.Entry<Integer, Object[]> s : segments.entrySet()) {
                Object[] seg = s.getValue();
                int first = (Integer) seg[1];
                int last = (Integer) seg[2];
                if (frame < first || frame > last) {
                    continue;
                }
                Point p = byId.get((String) seg[0]).points.get(frame);
                if (p == null) {
                    continue;
                }
                short value = (short) (int) s.getKey();
                for (int dy = -radius; dy <= radius; dy++) {
                    int y = p.y + dy;
                    if (y < 0 || y >= height) {
                        continue;
                    }
                    for (int dx = -radius; dx <= radius; dx++) {
                        int x = p.x + dx;
                        if (x >= 0 && x < width && dx * dx + dy * dy <= r2) {
                            pixels[y * width + x] = value;
                        }
                    }
                }
            }
            // Discs of close points overlap, and the later one wins. Each point keeps its
            // centre pixel, so every label of man_track.txt is in the image.
            for (Map.Entry<Integer, Object[]> s : segments.entrySet()) {
                Object[] seg = s.getValue();
                if (frame < (Integer) seg[1] || frame > (Integer) seg[2]) {
                    continue;
                }
                Point p = byId.get((String) seg[0]).points.get(frame);
                if (p != null && p.x >= 0 && p.x < width && p.y >= 0 && p.y < height) {
                    pixels[p.y * width + p.x] = (short) (int) s.getKey();
                }
            }
            ImageStack stack = new ImageStack(width, height);
            stack.addSlice(new ShortProcessor(width, height, pixels, null));
            ImagePlus img = new ImagePlus("man_track", stack);
            String name = "man_track" + String.format(Locale.ROOT, "%0" + digits + "d", frame) + ".tif";
            if (!new FileSaver(img).saveAsTiff(new File(folder, name).getAbsolutePath())) {
                throw new IOException("Could not write " + name + ".");
            }
        }
        return entries.size();
    }

    /** Reads a text file's lines (used by tests). */
    static List<String> lines(File f) throws IOException {
        List<String> out = new ArrayList<>();
        try (BufferedReader r = Files.newBufferedReader(f.toPath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = r.readLine()) != null) {
                out.add(line);
            }
        }
        return out;
    }
}
