package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * GEFF folders written by the reference Python library (geff, on zarr), read
 * with RIPPLE's own reader. src/test/resources/geff/make_fixtures.py wrote
 * them and expected.json, which lists the detections and links of each.
 */
class GeffFormatTest {

    @TempDir
    static Path dir;
    static JSONObject expected;
    /** For the copies a test changes. */
    @TempDir
    Path scratch;

    @BeforeAll
    static void unpack() throws IOException {
        TestFiles.unzip("/geff/geff.zip", dir);
        expected = new JSONObject(new String(Files.readAllBytes(dir.resolve("expected.json")),
            StandardCharsets.UTF_8));
    }

    private static TrackImport read(String name) throws IOException {
        return TrackImport.read(dir.resolve(name).toFile(), () -> false, null);
    }

    private static JSONObject expectedFor(String name) {
        JSONObject want = expected.getJSONObject(name);
        return want.has("same") ? expected.getJSONObject(want.getString("same")) : want;
    }

    /** Every detection with its frame and position, and every link, as the file's writer listed them. */
    private static void assertSameGraph(String name, TrackImport in) {
        JSONObject want = expectedFor(name);
        double step = want.optDouble("frame_step", 1.0);
        Map<Long, TrackGraph.Node> got = new HashMap<>();
        for (TrackGraph.Node n : in.graph.nodes()) {
            got.put(n.id, n);
        }
        JSONArray nodes = want.getJSONArray("nodes");
        assertEquals(nodes.length(), got.size(), name + ": detections");
        for (int i = 0; i < nodes.length(); i++) {
            JSONArray row = nodes.getJSONArray(i);
            TrackGraph.Node n = got.get(row.getLong(0));
            assertNotNull(n, name + ": detection " + row.getLong(0));
            assertEquals((int) Math.round(row.getDouble(1) / step), n.frame, name + ": frame of " + n.id);
            assertEquals(row.getDouble(2), n.y, 1e-9, name + ": y of " + n.id);
            assertEquals(row.getDouble(3), n.x, 1e-9, name + ": x of " + n.id);
        }
        Set<String> links = new HashSet<>();
        for (long[] e : in.graph.edges()) {
            links.add(e[0] + ">" + e[1]);
        }
        JSONArray edges = want.getJSONArray("edges");
        assertEquals(edges.length(), in.graph.edgeCount(), name + ": links");
        for (int i = 0; i < edges.length(); i++) {
            String link = edges.getJSONArray(i).getLong(0) + ">" + edges.getJSONArray(i).getLong(1);
            assertTrue(links.contains(link), name + ": link " + link);
        }
    }

    @Test
    void readsWhatTheReferenceLibraryWroteInEveryStoredForm() throws IOException {
        int read = 0;
        for (String name : expected.keySet()) {
            if (name.endsWith(".geff")) {
                TrackImport in = read(name);
                assertEquals(TrackImport.Format.GEFF, in.format, name);
                assertSameGraph(name, in);
                read++;
            }
        }
        // Zarr 2 and 3; shards; Zstandard, Blosc, gzip, zlib, LZ4 and no compression; both byte orders.
        assertTrue(read >= 19, "GEFF folders read: " + read);
    }

    @Test
    void theDefaultOutputBecomesTracksWithDivisions() throws IOException {
        TrackImport in = read("reference_v3.geff");
        assertTrue(in.positionsArePixels());
        assertTrue(in.notes.isEmpty(), in.notes.toString());
        TrackGraph.Result tracks = in.graph.toTracks();
        assertEquals(0, tracks.linksDropped);
        assertEquals(0, tracks.mergesCut);
        assertTrue(tracks.divisions > 0, "divisions: " + tracks.divisions);
        // Four objects on the first frame, and two new tracks at every division.
        assertEquals(4 + 2 * tracks.divisions, tracks.tracks.size());
        int points = 0;
        for (TrackGraph.Track t : tracks.tracks) {
            points += t.points.size();
        }
        assertEquals(expectedFor("reference_v3.geff").getJSONArray("nodes").length(), points);
    }

    @Test
    void timesInSecondsBecomeFramesAndTheUnitOfThePositionsIsKept() throws IOException {
        TrackImport in = read("seconds_micrometers.geff");
        assertEquals("micrometer", in.spaceUnit);
        assertTrue(!in.positionsArePixels());
        assertEquals(1, in.notes.size(), in.notes.toString());
        assertTrue(in.notes.get(0).contains("is second, not frames"), in.notes.get(0));
    }

    @Test
    void outputOfTracksdataKeepsTheChosenDetectionsAndTheirTrackNumbers() throws IOException {
        TrackImport in = read("tracksdata_like.geff");
        JSONObject want = expectedFor("tracksdata_like.geff");
        String notes = String.join(" ", in.notes);
        assertTrue(notes.contains(want.getInt("left_out_nodes") + " detections and "
            + want.getInt("left_out_edges") + " links"), notes);
        assertTrue(notes.contains("leaves out z"), notes);
        JSONObject labels = want.getJSONObject("labels");
        for (TrackGraph.Node n : in.graph.nodes()) {
            assertEquals(labels.getLong(String.valueOf(n.id)), n.label, "track number of " + n.id);
        }
    }

    @Test
    void findsTheGeffFromWhatTheUserChose() throws IOException {
        File geff = dir.resolve("reference_v3.geff").toFile();
        assertEquals(geff, GeffFormat.find(geff));
        assertEquals(geff, GeffFormat.find(new File(geff, "zarr.json")));
        assertEquals(geff, GeffFormat.find(new File(geff, "nodes")));
        assertEquals(geff, GeffFormat.find(new File(new File(geff, "nodes"), "props")));
        File old = dir.resolve("reference_v2.geff").toFile();
        assertEquals(old, GeffFormat.find(new File(old, ".zattrs")));
        // A folder that holds GEFFs: the first one by name, and the user is told there are more.
        assertEquals(old, GeffFormat.find(dir.toFile()));
        TrackImport first = TrackImport.read(dir.toFile(), () -> false, null);
        assertTrue(String.join(" ", first.notes).contains("GEFF folders; RIPPLE read reference_v2.geff"),
            first.notes.toString());
        assertTrue(TrackImport.read(old, () -> false, null).notes.isEmpty());
        assertEquals(TrackImport.Format.GEFF, TrackImport.detect(new File(geff, "zarr.json")));

        Path empty = Files.createDirectory(scratch.resolve("no_tracks_here"));
        assertNull(GeffFormat.find(empty.toFile()));
        IOException e = assertThrows(IOException.class, () -> TrackImport.detect(empty.toFile()));
        assertTrue(e.getMessage().contains("GEFF folder"), e.getMessage());
        IOException zipped = assertThrows(IOException.class,
            () -> TrackImport.detect(Files.write(scratch.resolve("tracks.geff.zip"), new byte[4]).toFile()));
        assertTrue(zipped.getMessage().contains("Unzip"), zipped.getMessage());
    }

    private Path copyOf(String name, String as) throws IOException {
        Path from = dir.resolve(name);
        Path to = scratch.resolve(as);
        try (Stream<Path> files = Files.walk(from)) {
            for (Path p : (Iterable<Path>) files::iterator) {
                Path target = to.resolve(from.relativize(p).toString());
                if (Files.isDirectory(p)) {
                    Files.createDirectories(target);
                } else {
                    Files.copy(p, target);
                }
            }
        }
        return to;
    }

    @Test
    void aDamagedGeffEndsInASentenceNotInACrash() throws IOException {
        Path cut = copyOf("reference_v3.geff", "damaged_cut");
        Path chunk = cut.resolve("nodes/ids/c/0");
        Files.write(chunk, Arrays.copyOf(Files.readAllBytes(chunk), (int) Files.size(chunk) / 2));
        assertThrows(IOException.class, () -> TrackImport.read(cut.toFile(), () -> false, null));

        Path garbled = copyOf("reference_v2.geff", "damaged_garbled");
        Path values = garbled.resolve("nodes/props/x/values/0");
        byte[] bytes = Files.readAllBytes(values);
        for (int i = 16; i < bytes.length; i += 3) {
            bytes[i] ^= 0x5A;
        }
        Files.write(values, bytes);
        try {
            TrackImport.read(garbled.toFile(), () -> false, null);
        } catch (IOException e) {
            assertNotNull(e.getMessage());
        }

        Path shorter = copyOf("reference_v3.geff", "damaged_shorter");
        Path meta = shorter.resolve("nodes/props/t/values/zarr.json");
        String json = new String(Files.readAllBytes(meta), StandardCharsets.UTF_8);
        Files.write(meta, json.replaceFirst("\"shape\":\\s*\\[\\s*\\d+", "\"shape\": [3")
            .getBytes(StandardCharsets.UTF_8));
        IOException e = assertThrows(IOException.class, () -> TrackImport.read(shorter.toFile(), () -> false, null));
        assertTrue(e.getMessage().contains("3 values"), e.getMessage());

        Path noAxes = copyOf("reference_v3.geff", "damaged_no_positions");
        try (Stream<Path> files = Files.walk(noAxes.resolve("nodes/props/x"))) {
            for (Path p : (Iterable<Path>) files.sorted(java.util.Comparator.reverseOrder())::iterator) {
                Files.delete(p);
            }
        }
        IOException none = assertThrows(IOException.class,
            () -> TrackImport.read(noAxes.toFile(), () -> false, null));
        assertTrue(none.getMessage().contains("two position axes"), none.getMessage());
    }

    @Test
    void reportsEachArrayItReads() throws IOException {
        java.util.List<String> told = new java.util.ArrayList<>();
        TrackImport.read(dir.resolve("reference_v3.geff").toFile(), () -> false, (done, total) -> told.add(done + "/" + total));
        assertEquals(java.util.List.of("1/5", "2/5", "3/5", "4/5", "5/5"), told);
    }

    @Test
    void stopsWhenTheUserCancels() {
        assertThrows(IOException.class,
            () -> TrackImport.read(dir.resolve("reference_v3.geff").toFile(), () -> true, null));
    }
}
