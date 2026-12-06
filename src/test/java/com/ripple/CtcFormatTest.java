package com.ripple;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.Point;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class CtcFormatTest {

    @TempDir
    File dir;

    @Test
    void parsesTrackLinesAndRejectsBadOnes() throws IOException {
        List<CtcFormat.Entry> entries = CtcFormat.parseTrackFile(List.of("1 0 9 0", "", "2 10 19 1", "3 10 19 1"));
        assertEquals(3, entries.size());
        assertEquals(1, entries.get(1).parent);
        assertThrows(IOException.class, () -> CtcFormat.parseTrackFile(List.of("1 0 9")));
        assertThrows(IOException.class, () -> CtcFormat.parseTrackFile(List.of("1 9 2 0")));
        assertThrows(IOException.class, () -> CtcFormat.parseTrackFile(List.of("a b c d")));
        assertThrows(IOException.class, () -> CtcFormat.parseTrackFile(List.of("", "  ")));
    }

    private static Map<Integer, Point> line(int first, int last, int x0, int y) {
        Map<Integer, Point> points = new HashMap<>();
        for (int f = first; f <= last; f++) {
            points.put(f, new Point(x0 + f, y));
        }
        return points;
    }

    @Test
    void hiddenFramesStartANewLabelWhoseMotherIsTheLabelBefore() {
        List<CtcFormat.Output> tracks = new ArrayList<>();
        tracks.add(new CtcFormat.Output("Track1", line(0, 9, 10, 10), Set.of(4, 5), null));
        Map<Integer, Object[]> segments = new LinkedHashMap<>();
        List<CtcFormat.Entry> entries = CtcFormat.plan(tracks, segments);
        assertEquals(2, entries.size());
        assertEquals(0, entries.get(0).begin);
        assertEquals(3, entries.get(0).end);
        assertEquals(6, entries.get(1).begin);
        assertEquals(entries.get(0).label, entries.get(1).parent);
    }

    @Test
    void writtenGroundTruthReadsBackWithDivisions() throws IOException {
        List<CtcFormat.Output> tracks = new ArrayList<>();
        // Daughters listed before the mother: the writer must still give the mother's label to them.
        tracks.add(new CtcFormat.Output("Track2", line(5, 9, 20, 30), null, "Track1"));
        tracks.add(new CtcFormat.Output("Track3", line(5, 9, 20, 50), null, "Track1"));
        tracks.add(new CtcFormat.Output("Track1", line(0, 4, 20, 40), null, null));
        int labels = CtcFormat.write(dir, tracks, 64, 64, 10, 2, null);
        assertEquals(3, labels);
        List<String> lines = Files.readAllLines(new File(dir, "man_track.txt").toPath());
        assertEquals(3, lines.size());
        assertTrue(new File(dir, "man_track000.tif").isFile());
        assertTrue(new File(dir, "man_track009.tif").isFile());

        Map<Integer, CtcFormat.Track> read = CtcFormat.read(new File(dir, "man_track.txt"), null);
        assertEquals(3, read.size());
        CtcFormat.Track mother = null;
        int daughters = 0;
        for (CtcFormat.Track t : read.values()) {
            if (t.parent == 0) {
                mother = t;
            }
        }
        assertNotNull(mother);
        for (CtcFormat.Track t : read.values()) {
            if (t.parent == mother.label) {
                daughters++;
            }
        }
        assertEquals(2, daughters);
        assertEquals(0, (int) mother.centroids.firstKey());
        assertEquals(4, (int) mother.centroids.lastKey());
        // A full disc is centred on the point it was drawn around.
        double[] c = mother.centroids.get(2);
        assertEquals(22.0, c[0], 1e-9);
        assertEquals(40.0, c[1], 1e-9);
    }

    @Test
    void missingLabelImagesAreReported() throws IOException {
        File trackFile = new File(dir, "res_track.txt");
        Files.writeString(trackFile.toPath(), "1 0 3 0\n");
        IOException e = assertThrows(IOException.class, () -> CtcFormat.read(trackFile, null));
        assertTrue(e.getMessage().contains("mask000.tif"), e.getMessage());
    }
}
