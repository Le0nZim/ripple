package com.ripple;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.NodeList;

import javax.xml.parsers.DocumentBuilderFactory;
import java.awt.Point;
import java.io.File;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

import static org.junit.jupiter.api.Assertions.*;

class TrackExportTest {

    private static Map<String, Map<Integer, Point>> twoTracks() {
        Map<Integer, Point> a = new HashMap<>();
        for (int f = 0; f < 5; f++) {
            a.put(f, new Point(10 + f, 20));
        }
        Map<Integer, Point> b = new HashMap<>();
        b.put(1, new Point(30, 31));
        b.put(2, new Point(32, 33));
        Map<String, Map<Integer, Point>> tracks = new HashMap<>();
        tracks.put("Track1", a);
        tracks.put("Track α", b);
        return tracks;
    }

    @Test
    void aDivisionIsOneTrackMateTrackWithABranch(@TempDir Path dir) throws Exception {
        Map<String, Map<Integer, Point>> tracks = new HashMap<>();
        Map<Integer, Point> mother = new HashMap<>();
        Map<Integer, Point> d1 = new HashMap<>();
        Map<Integer, Point> d2 = new HashMap<>();
        for (int f = 0; f < 3; f++) {
            mother.put(f, new Point(10, 10 + f));
            d1.put(f + 3, new Point(5, 20 + f));
            d2.put(f + 3, new Point(15, 20 + f));
        }
        tracks.put("Track1", mother);
        tracks.put("Track2", d1);
        tracks.put("Track3", d2);
        tracks.put("Track4", Map.of(0, new Point(50, 50), 1, new Point(51, 50)));
        File out = dir.resolve("lineage.xml").toFile();
        TrackExport.writeTrackMate(out, List.of("Track1", "Track2", "Track3", "Track4"), tracks, null,
            Map.of("Track2", "Track1", "Track3", "Track1"),
            new TrackExport.VideoInfo(dir.resolve("cells.tif").toString(), 64, 64, 6), 1.0, 1.0, Calibration.NONE, 2.0);
        Document doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(out);
        NodeList trackNodes = doc.getElementsByTagName("Track");
        assertEquals(2, trackNodes.getLength(), "mother and daughters are one track; Track4 is another");
        Element family = (Element) trackNodes.item(0);
        assertEquals("Track1", family.getAttribute("name"));
        assertEquals("9", family.getAttribute("NUMBER_SPOTS"));
        // 2 + 2 + 2 links inside the three tracks, and one from the mother to each daughter
        assertEquals(8, family.getElementsByTagName("Edge").getLength());
        assertEquals(List.of(List.of(0, 1, 2), List.of(3)),
            TrackExport.lineages(List.of("Track1", "Track2", "Track3", "Track4"),
                Map.of("Track2", "Track1", "Track3", "Track1")));
        assertEquals(List.of(List.of(1, 0)), TrackExport.lineages(List.of("Track9", "Track1"),
            Map.of("Track9", "Track1")).subList(0, 1), "the mother comes first even when listed later");
    }

    @Test
    void trackMateXmlHasCalibratedSpotsAndGapClosingEdges(@TempDir Path dir) throws Exception {
        File out = dir.resolve("tracks.xml").toFile();
        Calibration cal = new Calibration(0.5, "µm", 2.0, "s");
        TrackExport.writeTrackMate(out, List.of("Track1", "Track α"), twoTracks(), Map.of("Track1", Set.of(2)),
            new TrackExport.VideoInfo(dir.resolve("cells.tif").toString(), 128, 96, 5), 2.0, 2.0, cal, 3.0);

        Document doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(out);
        Element model = (Element) doc.getElementsByTagName("Model").item(0);
        assertEquals("micron", model.getAttribute("spatialunits"));
        assertEquals("s", model.getAttribute("timeunits"));
        NodeList spots = doc.getElementsByTagName("Spot");
        assertEquals(6, spots.getLength());  // 4 visible of Track1 (frame 2 hidden) + 2 of Track alpha
        Element first = (Element) spots.item(0);
        assertEquals("10.0", first.getAttribute("POSITION_X"));   // 10 px x 2 (scale) x 0.5 um
        assertEquals("20.0", first.getAttribute("POSITION_Y"));
        assertEquals("0", first.getAttribute("FRAME"));
        assertEquals("1.5", first.getAttribute("RADIUS"));

        NodeList tracks = doc.getElementsByTagName("Track");
        assertEquals(2, tracks.getLength());
        Element t1 = (Element) tracks.item(0);
        assertEquals("Track1", t1.getAttribute("name"));
        assertEquals(3, t1.getElementsByTagName("Edge").getLength());
        assertEquals("1", t1.getAttribute("NUMBER_GAPS"));            // frame 1 -> 3 skips the hidden frame
        assertEquals("Track α", ((Element) tracks.item(1)).getAttribute("name"));
        assertEquals(2, doc.getElementsByTagName("TrackID").getLength());
        Element image = (Element) doc.getElementsByTagName("ImageData").item(0);
        assertEquals("cells.tif", image.getAttribute("filename"));
        assertEquals("5", image.getAttribute("nframes"));
        assertEquals("0.5", image.getAttribute("pixelwidth"));
    }

    @Test
    void npzLoadsAsNumpyArrays(@TempDir Path dir) throws Exception {
        File out = dir.resolve("tracks.npz").toFile();
        TrackExport.writeNpz(out, List.of("Track1", "Track α"), twoTracks(), Map.of("Track1", Set.of(2)),
            5, 2.0, 2.0, new Calibration(0.5, "um", 2.0, "s"), "cells.tif");
        try (ZipFile zip = new ZipFile(out)) {
            Npy tracks = Npy.read(zip, "tracks.npy");
            assertEquals("<f4", tracks.descr);
            assertEquals("(2, 5, 2)", tracks.shape);
            ByteBuffer data = tracks.data();
            assertEquals(20.0f, data.getFloat(0), 0);               // Track1 frame 0: x = 10 px x 2
            assertEquals(40.0f, data.getFloat(4), 0);
            assertTrue(Float.isNaN(data.getFloat((5 * 2 + 0) * 4)));  // Track alpha has no frame 0
            assertEquals(60.0f, data.getFloat((5 * 2 + 2) * 4), 0);  // Track alpha frame 1: x = 30 x 2

            Npy occluded = Npy.read(zip, "occluded.npy");
            assertEquals("|b1", occluded.descr);
            assertEquals("(2, 5)", occluded.shape);
            byte[] occ = occluded.bytes;
            assertArrayEquals(new byte[]{0, 0, 1, 0, 0, 1, 0, 0, 1, 1}, occ);

            Npy ids = Npy.read(zip, "track_ids.npy");
            assertEquals("<U7", ids.descr);
            assertEquals("(2,)", ids.shape);
            assertEquals("Track α", new String(ids.bytes, 7 * 4, 7 * 4, "UTF-32LE").replace("\0", ""));

            Npy pixel = Npy.read(zip, "pixel_size.npy");
            assertEquals("()", pixel.shape);
            assertEquals(0.5, pixel.data().getDouble(0), 0);
            Npy unit = Npy.read(zip, "space_unit.npy");
            assertEquals("µm", new String(unit.bytes, "UTF-32LE").replace("\0", ""));
        }
    }

    @Test
    void npyHeadersAreAlignedTo64Bytes() {
        for (int[] shape : new int[][]{{}, {3}, {123, 4567, 2}}) {
            byte[] header = TrackExport.npyHeader("<f4", shape);
            assertEquals(0, header.length % 64);
            assertEquals('\n', header[header.length - 1]);
        }
    }

    /** Minimal .npy reader (format 1.0) for the checks above. */
    static final class Npy {
        String descr;
        String shape;
        byte[] bytes;

        ByteBuffer data() {
            return ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        }

        static Npy read(ZipFile zip, String name) throws Exception {
            ZipEntry entry = zip.getEntry(name);
            assertNotNull(entry, name);
            try (InputStream in = zip.getInputStream(entry)) {
                byte[] all = in.readAllBytes();
                assertEquals((byte) 0x93, all[0]);
                assertEquals("NUMPY", new String(all, 1, 5, StandardCharsets.US_ASCII));
                int len = (all[8] & 0xff) | ((all[9] & 0xff) << 8);
                String header = new String(all, 10, len, StandardCharsets.US_ASCII);
                Npy npy = new Npy();
                npy.descr = header.replaceAll("(?s).*'descr': '([^']*)'.*", "$1");
                npy.shape = header.replaceAll("(?s).*'shape': (\\([^)]*\\)).*", "$1");
                assertTrue(header.contains("'fortran_order': False"));
                npy.bytes = java.util.Arrays.copyOfRange(all, 10 + len, all.length);
                return npy;
            }
        }
    }
}
