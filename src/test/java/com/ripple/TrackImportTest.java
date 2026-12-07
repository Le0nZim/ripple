package com.ripple;

import ij.ImagePlus;
import ij.io.FileSaver;
import ij.process.ShortProcessor;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrackImportTest {

    @Test
    void tablesAndTrackMateFilesReportProgressAndCanBeCancelled() throws IOException {
        StringBuilder rows = new StringBuilder("TRACK_ID,FRAME,POSITION_X,POSITION_Y\n");
        for (int f = 0; f < 20000; f++) {
            rows.append(f % 7).append(',').append(f / 7).append(',').append(f % 97).append(".5,3.25\n");
        }
        File table = write("big.csv", rows.toString());
        List<Integer> told = new java.util.ArrayList<>();
        TrackImport in = TrackImport.read(table, () -> false, (done, total) -> {
            assertEquals(1000, (int) total);
            told.add(done);
        });
        assertEquals(20000, in.graph.nodeCount());
        assertTrue(told.size() > 5 && told.get(told.size() - 1) == 1000, told.toString());
        for (int i = 1; i < told.size(); i++) {
            assertTrue(told.get(i) > told.get(i - 1), "progress only grows");
        }
        IOException stop = assertThrows(IOException.class, () -> TrackImport.read(table, () -> true, null));
        assertTrue(stop.getMessage().contains("cancelled"), stop.getMessage());

        File xml = write("tracks.xml", "<?xml version=\"1.0\"?>",
            "<Tracks nTracks=\"1\" spaceUnits=\"pixel\" frameInterval=\"1.0\" timeUnits=\"frame\">",
            "<particle nSpots=\"2\"><detection t=\"0\" x=\"1.0\" y=\"2.0\" z=\"0.0\" />",
            "<detection t=\"1\" x=\"1.5\" y=\"2.5\" z=\"0.0\" /></particle></Tracks>");
        List<Integer> toldXml = new java.util.ArrayList<>();
        assertEquals(2, TrackImport.read(xml, () -> false, (done, total) -> toldXml.add(done)).graph.nodeCount());
        assertEquals(1000, (int) toldXml.get(toldXml.size() - 1));
        assertThrows(IOException.class, () -> TrackImport.read(xml, () -> true, null));
    }

    @Test
    void aTableInLatin1IsStillRead() throws IOException {
        Path file = dir.resolve("latin1.csv");
        Files.write(file, "TRACK_ID;FRAME;POSITION_X;POSITION_Y;LABEL\n1;0;1,5;2,5;Zelle \u00e4\n1;1;2,5;3,5;Zelle \u00e4\n"
            .getBytes(StandardCharsets.ISO_8859_1));
        assertEquals(2, TrackImport.read(file.toFile(), () -> false, null).graph.nodeCount());
    }

    @TempDir
    Path dir;

    private File write(String name, String... lines) throws IOException {
        Path file = dir.resolve(name);
        Files.write(file, String.join("\n", lines).getBytes(StandardCharsets.UTF_8));
        return file.toFile();
    }

    private static TrackGraph.Result table(String... lines) throws IOException {
        return TrackImport.readTable(Arrays.asList(lines), "table.csv").graph.toTracks();
    }

    // ------------------------------------------------------------------
    // Tables
    // ------------------------------------------------------------------

    @Test
    void aPlainTableGivesOneTrackPerTrackId() throws IOException {
        TrackGraph.Result r = table(
            "track_id,frame,x,y",
            "3,0,10.5,20.25",
            "3,1,11.5,21",
            "5,0,100,200",
            "5,1,101,201",
            "5,2,102,202");
        assertEquals(2, r.tracks.size());
        assertEquals(3L, r.tracks.get(0).label);
        assertEquals(5L, r.tracks.get(1).label);
        assertArrayEquals(new double[]{10.5, 20.25}, r.tracks.get(0).points.get(0));
        assertEquals(3, r.tracks.get(1).points.size());
    }

    @Test
    void columnsAreFoundByNameInAnyOrderAndCase() throws IOException {
        // trackpy: an unnamed index column first, then y before x.
        TrackGraph.Result r = table(
            ",y,x,mass,frame,particle",
            "0,20.0,10.0,551.2,0,0",
            "1,21.0,11.0,548.0,1,0",
            "2,80.0,70.0,300.1,0,1",
            "3,81.0,71.0,310.9,1,1");
        assertEquals(2, r.tracks.size());
        assertArrayEquals(new double[]{10, 20}, r.tracks.get(0).points.get(0));
        assertArrayEquals(new double[]{71, 81}, r.tracks.get(1).points.get(1));
    }

    @Test
    void aParentColumnGivesDivisions() throws IOException {
        // napari and Ultrack: the parent is -1 for a track without one.
        TrackGraph.Result r = table(
            "track_id\tt\ty\tx\tparent_track_id",
            "1\t0\t5\t5\t-1",
            "1\t1\t5\t6\t-1",
            "2\t2\t4\t7\t1",
            "2\t3\t3\t8\t1",
            "3\t2\t6\t7\t1",
            "3\t3\t7\t8\t1");
        assertEquals(3, r.tracks.size());
        assertEquals(1, r.divisions);
        assertEquals(0, r.tracks.get(1).parent);
        assertEquals(0, r.tracks.get(2).parent);
        assertArrayEquals(new double[]{7, 4}, r.tracks.get(1).points.get(2));
    }

    @Test
    void btrackWritesSpacesAndNamesATrackAsItsOwnParent() throws IOException {
        TrackGraph.Result r = table(
            "ID t x y z parent root state generation dummy",
            "1 0 10.0 10.0 0.0 1 1 5 0 False",
            "1 1 11.0 10.0 0.0 1 1 5 0 False",
            "2 2 12.0 9.0 0.0 1 1 5 1 False",
            "3 2 12.0 11.0 0.0 1 1 5 1 False");
        assertEquals(3, r.tracks.size());
        assertEquals(-1, r.tracks.get(0).parent);
        assertEquals(0, r.tracks.get(1).parent);
        assertEquals(0, r.tracks.get(2).parent);
    }

    @Test
    void trackMatesSpotTableIsReadWithItsExtraHeaderRows() throws IOException {
        TrackImport in = TrackImport.readTable(Arrays.asList(
            "LABEL,ID,TRACK_ID,QUALITY,POSITION_X,POSITION_Y,POSITION_Z,POSITION_T,FRAME",
            "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame",
            "Label,Spot ID,Track ID,Quality,X,Y,Z,T,Frame",
            ",,,(quality),(micron),(micron),(micron),(sec),",
            "ID2,2,0,5.1,1.30,2.60,0,0.0,0",
            "ID3,3,0,5.0,1.95,2.60,0,2.5,1",
            "ID9,9,,4.0,7.0,7.0,0,0.0,0",
            "ID4,4,1,5.2,6.50,6.50,0,0.0,0",
            "ID5,5,1,5.2,6.50,7.15,0,2.5,1"), "spots.csv");
        assertEquals("micron", in.spaceUnit);
        assertFalse(in.positionsArePixels());
        assertTrue(in.notes.isEmpty(), in.notes.toString());
        in.graph.scale(0.65, 0.65);
        TrackGraph.Result r = in.graph.toTracks();
        assertEquals(2, r.tracks.size());     // the spot without a track is left out
        assertArrayEquals(new double[]{3, 4}, r.tracks.get(0).points.get(1), 1e-9);
    }

    @Test
    void semicolonsWithDecimalCommasAreRead() throws IOException {
        TrackGraph.Result r = table(
            "track;frame;x;y",
            "1;0;10,5;20,5",
            "1;1;11,5;21,5");
        assertArrayEquals(new double[]{11.5, 21.5}, r.tracks.get(0).points.get(1));
    }

    @Test
    void aTableWithOneIdPerRowAndTheRowBeforeItIsAGraph() throws IOException {
        // Motile Tracker: "id" is the detection, "parent_id" the detection before it.
        TrackGraph.Result r = table(
            "t,y,x,id,parent_id",
            "0,5,5,10,",
            "1,5,6,11,10",
            "2,4,7,12,11",
            "2,6,7,13,11",
            "3,3,8,14,12");
        assertEquals(3, r.tracks.size());
        assertEquals(1, r.divisions);
        assertEquals(2, r.tracks.get(0).points.size());
        assertEquals(2, r.tracks.get(1).points.size());
        assertEquals(1, r.tracks.get(2).points.size());
    }

    @Test
    void timesThatAreNotWholeNumbersBecomeFrames() throws IOException {
        TrackImport in = TrackImport.readTable(Arrays.asList(
            "track_id,time,x,y",
            "1,0.0,1,1",
            "1,2.5,2,1",
            "1,5.0,3,1",
            "1,10.0,5,1"), "t.csv");
        TrackGraph.Result r = in.graph.toTracks();
        assertEquals(List.of(0, 1, 2, 4), List.copyOf(r.tracks.get(0).points.keySet()));
        assertEquals(1, in.notes.size());
    }

    @Test
    void tablesWithoutTheNeededColumnsSayWhichColumnsTheyHave() {
        IOException noTrack = assertThrows(IOException.class, () -> table("frame,x,y", "0,1,1"));
        assertTrue(noTrack.getMessage().contains("track"), noTrack.getMessage());
        IOException noX = assertThrows(IOException.class, () -> table("track_id,frame,row,col", "1,0,1,1"));
        assertTrue(noX.getMessage().contains("row, col"), noX.getMessage());
        assertThrows(IOException.class, () -> table("track_id,frame,x,y"));
        assertThrows(IOException.class, () -> table("", "  "));
    }

    @Test
    void aByteOrderMarkAndQuotedValuesAreAccepted() throws IOException {
        TrackGraph.Result r = table(
            "﻿\"track_id\",\"frame\",\"x\",\"y\"",
            "\"a, b\",0,1,2",
            "\"a, b\",1,2,3");
        assertEquals(1, r.tracks.size());
        assertEquals(2, r.tracks.get(0).points.size());
    }

    // ------------------------------------------------------------------
    // TrackMate XML
    // ------------------------------------------------------------------

    private static final String[] SESSION = {
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
        "<TrackMate version=\"7.11.1\">",
        "  <Model spatialunits=\"micron\" timeunits=\"sec\">",
        "    <AllSpots nspots=\"8\">",
        "      <SpotsInFrame frame=\"0\">",
        "        <Spot ID=\"1\" name=\"ID1\" POSITION_X=\"6.5\" POSITION_Y=\"13.0\" POSITION_Z=\"0.0\" POSITION_T=\"0.0\" FRAME=\"0\" RADIUS=\"2.0\" />",
        "        <Spot ID=\"7\" name=\"ID7\" POSITION_X=\"32.5\" POSITION_Y=\"32.5\" POSITION_Z=\"0.0\" POSITION_T=\"0.0\" FRAME=\"0\" RADIUS=\"2.0\" />",
        "        <Spot ID=\"9\" name=\"ID9\" POSITION_X=\"1.0\" POSITION_Y=\"1.0\" POSITION_Z=\"0.0\" POSITION_T=\"0.0\" FRAME=\"0\" RADIUS=\"2.0\" />",
        "      </SpotsInFrame>",
        "      <SpotsInFrame frame=\"1\">",
        "        <Spot ID=\"2\" name=\"ID2\" POSITION_X=\"7.15\" POSITION_Y=\"13.0\" POSITION_Z=\"0.0\" POSITION_T=\"30.0\" FRAME=\"1\" RADIUS=\"2.0\" />",
        "        <Spot ID=\"8\" name=\"ID8\" POSITION_X=\"33.15\" POSITION_Y=\"32.5\" POSITION_Z=\"0.0\" POSITION_T=\"30.0\" FRAME=\"1\" RADIUS=\"2.0\" />",
        "      </SpotsInFrame>",
        "      <SpotsInFrame frame=\"2\">",
        "        <Spot ID=\"3\" name=\"ID3\" POSITION_X=\"6.5\" POSITION_Y=\"11.7\" POSITION_Z=\"0.0\" POSITION_T=\"60.0\" FRAME=\"2\" RADIUS=\"2.0\" />",
        "        <Spot ID=\"4\" name=\"ID4\" POSITION_X=\"7.8\" POSITION_Y=\"14.3\" POSITION_Z=\"0.0\" POSITION_T=\"60.0\" FRAME=\"2\" RADIUS=\"2.0\" />",
        "      </SpotsInFrame>",
        "    </AllSpots>",
        "    <AllTracks>",
        "      <Track name=\"Track_0\" TRACK_ID=\"0\" NUMBER_SPOTS=\"4\">",
        "        <Edge SPOT_SOURCE_ID=\"1\" SPOT_TARGET_ID=\"2\" LINK_COST=\"1.0\" />",
        "        <Edge SPOT_SOURCE_ID=\"2\" SPOT_TARGET_ID=\"3\" LINK_COST=\"1.0\" />",
        "        <Edge SPOT_SOURCE_ID=\"2\" SPOT_TARGET_ID=\"4\" LINK_COST=\"1.0\" />",
        "      </Track>",
        "      <Track name=\"Track_1\" TRACK_ID=\"1\" NUMBER_SPOTS=\"2\">",
        "        <Edge SPOT_SOURCE_ID=\"7\" SPOT_TARGET_ID=\"8\" LINK_COST=\"1.0\" />",
        "      </Track>",
        "    </AllTracks>",
        "    <FilteredTracks>",
        "      <TrackID TRACK_ID=\"0\" />",
        "    </FilteredTracks>",
        "  </Model>",
        "  <Settings>",
        "    <ImageData filename=\"cells.tif\" folder=\"/data/\" width=\"100\" height=\"100\" nslices=\"1\" nframes=\"3\" pixelwidth=\"0.65\" pixelheight=\"0.65\" voxeldepth=\"1.0\" timeinterval=\"30.0\" />",
        "  </Settings>",
        "</TrackMate>"};

    @Test
    void aTrackMateSessionGivesItsFilteredTracksWithDivisions() throws IOException {
        TrackImport in = TrackImport.read(write("session.xml", SESSION), null, null);
        assertEquals(TrackImport.Format.TRACKMATE, in.format);
        assertEquals("micron", in.spaceUnit);
        assertEquals(0.65, in.pixelWidth, 1e-12);
        assertEquals(4, in.graph.nodeCount());        // Track_1 was filtered out, spot 9 has no track
        assertEquals(1, in.notes.size());
        in.graph.scale(in.pixelWidth, in.pixelHeight);
        TrackGraph.Result r = in.graph.toTracks();
        assertEquals(3, r.tracks.size());
        assertEquals(1, r.divisions);
        assertEquals(0L, r.tracks.get(0).label);
        assertArrayEquals(new double[]{10, 20}, r.tracks.get(0).points.get(0), 1e-9);
        assertArrayEquals(new double[]{11, 20}, r.tracks.get(0).points.get(1), 1e-9);
        assertEquals(0, r.tracks.get(1).parent);
        assertEquals(0, r.tracks.get(2).parent);
    }

    @Test
    void trackMatesSimpleTrackFileGivesOneTrackPerParticle() throws IOException {
        TrackImport in = TrackImport.read(write("tracks.xml",
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>",
            "<Tracks nTracks=\"2\" spaceUnits=\"pixel\" frameInterval=\"1.0\" timeUnits=\"frame\" from=\"TrackMate v7.14.0\">",
            "  <particle nSpots=\"3\">",
            "    <detection t=\"0\" x=\"10.0\" y=\"5.0\" z=\"0.0\" />",
            "    <detection t=\"1\" x=\"11.0\" y=\"5.0\" z=\"0.0\" />",
            "    <detection t=\"3\" x=\"13.0\" y=\"5.0\" z=\"0.0\" />",
            "  </particle>",
            "  <particle nSpots=\"2\">",
            "    <detection t=\"4\" x=\"50.0\" y=\"60.0\" z=\"0.0\" />",
            "    <detection t=\"5\" x=\"51.0\" y=\"61.0\" z=\"0.0\" />",
            "  </particle>",
            "</Tracks>"), null, null);
        assertTrue(in.positionsArePixels());
        TrackGraph.Result r = in.graph.toTracks();
        assertEquals(2, r.tracks.size());
        assertEquals(3, r.tracks.get(0).points.size());
        assertEquals(1, r.gapFrames);
        assertArrayEquals(new double[]{51, 61}, r.tracks.get(1).points.get(5));
    }

    @Test
    void otherXmlFilesAndDocumentTypesAreRefused() throws IOException {
        File other = write("other.xml", "<?xml version=\"1.0\"?>", "<root><a/></root>");
        IOException e = assertThrows(IOException.class, () -> TrackImport.read(other, null, null));
        assertTrue(e.getMessage().contains("not a TrackMate file"), e.getMessage());

        File secret = write("secret.txt", "secret");
        File entity = write("entity.xml",
            "<?xml version=\"1.0\"?>",
            "<!DOCTYPE Tracks [<!ENTITY x SYSTEM \"" + secret.toURI() + "\">]>",
            "<Tracks spaceUnits=\"&x;\"><particle><detection t=\"0\" x=\"1\" y=\"1\"/></particle></Tracks>");
        assertThrows(IOException.class, () -> TrackImport.read(entity, null, null));

        File empty = write("empty.xml", "<TrackMate version=\"7\"><Model spatialunits=\"pixel\"/></TrackMate>");
        IOException none = assertThrows(IOException.class, () -> TrackImport.read(empty, null, null));
        assertTrue(none.getMessage().contains("no tracks"), none.getMessage());
    }

    // ------------------------------------------------------------------
    // Cell Tracking Challenge and choosing the reader
    // ------------------------------------------------------------------

    private void mask(Path folder, int frame, int[][] discs) {
        short[] pixels = new short[32 * 32];
        for (int[] d : discs) {
            for (int y = d[2] - 1; y <= d[2] + 1; y++) {
                for (int x = d[1] - 1; x <= d[1] + 1; x++) {
                    pixels[y * 32 + x] = (short) d[0];
                }
            }
        }
        ImagePlus image = new ImagePlus("mask", new ShortProcessor(32, 32, pixels, null));
        assertTrue(new FileSaver(image).saveAsTiff(folder.resolve(String.format("mask%03d.tif", frame)).toString()));
    }

    @Test
    void aCtcFolderIsReadAndAnObjectHiddenForSomeFramesStaysOneTrack() throws IOException {
        Path folder = Files.createDirectory(dir.resolve("01_RES"));
        // Label 1 on frames 0-1, hidden on frame 2, back as label 2 on frames 3-4; label 3 is another object.
        Files.write(folder.resolve("res_track.txt"), List.of("1 0 1 0", "2 3 4 1", "3 0 4 0"));
        mask(folder, 0, new int[][]{{1, 5, 5}, {3, 20, 20}});
        mask(folder, 1, new int[][]{{1, 6, 5}, {3, 20, 21}});
        mask(folder, 2, new int[][]{{3, 20, 22}});
        mask(folder, 3, new int[][]{{2, 8, 5}, {3, 20, 23}});
        mask(folder, 4, new int[][]{{2, 9, 5}, {3, 20, 24}});

        assertEquals(TrackImport.Format.CTC, TrackImport.detect(folder.toFile()));
        assertEquals(TrackImport.Format.CTC, TrackImport.detect(folder.resolve("res_track.txt").toFile()));
        TrackImport in = TrackImport.read(folder.toFile(), null, null);
        assertTrue(in.positionsArePixels());
        TrackGraph.Result r = in.graph.toTracks();
        assertEquals(2, r.tracks.size());
        assertEquals(0, r.divisions);
        TrackGraph.Track hidden = r.tracks.get(0);
        assertEquals(1L, hidden.label);
        assertEquals(List.of(0, 1, 3, 4), List.copyOf(hidden.points.keySet()));
        assertArrayEquals(new double[]{9, 5}, hidden.points.get(4), 1e-9);
        assertEquals(5, r.tracks.get(1).points.size());
    }

    @Test
    void theReaderIsChosenFromTheFile() throws IOException {
        assertEquals(TrackImport.Format.TRACKMATE, TrackImport.detect(write("a.xml", "<Tracks/>")));
        assertEquals(TrackImport.Format.TABLE, TrackImport.detect(write("a.csv", "track_id,frame,x,y")));
        assertEquals(TrackImport.Format.TABLE, TrackImport.detect(write("a.txt", "ID t x y", "1 0 1 1")));
        assertEquals(TrackImport.Format.CTC, TrackImport.detect(write("tracks.txt", "1 0 5 0", "2 6 9 1")));
        IOException json = assertThrows(IOException.class, () -> TrackImport.detect(write("a.json", "{}")));
        assertTrue(json.getMessage().contains("Import Annotations"), json.getMessage());
        assertThrows(IOException.class, () -> TrackImport.detect(write("a.h5", "x")));
        assertThrows(IOException.class, () -> TrackImport.detect(write("a.png", "x")));
        assertThrows(IOException.class, () -> TrackImport.detect(dir.toFile()));
    }

    @Test
    void unitsNamedAsPixelsNeedNoPixelSize() {
        assertTrue(TrackImport.isPixelUnit(null));
        assertTrue(TrackImport.isPixelUnit(" Pixels "));
        assertTrue(TrackImport.isPixelUnit("px"));
        assertFalse(TrackImport.isPixelUnit("micron"));
        assertFalse(TrackImport.isPixelUnit("µm"));
    }
}
