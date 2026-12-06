package com.ripple;

import ij.IJ;
import ij.ImagePlus;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.Point;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class TrackMeasurementsTest {

    private static Map<Integer, Point> line(int frames, int x0, int y0, int dx, int dy) {
        Map<Integer, Point> m = new HashMap<>();
        for (int f = 0; f < frames; f++) {
            m.put(f, new Point(x0 + f * dx, y0 + f * dy));
        }
        return m;
    }

    @Test
    void measuresInCalibratedUnits() {
        // 1 working px per frame, working image at half the original size, 0.5 um pixels, 2 s frames.
        Calibration cal = new Calibration(0.5, "micron", 2.0, "sec");
        TrackMeasurements.Row row = TrackMeasurements.measure("T", line(10, 5, 5, 1, 0), Set.of(), 2.0, 2.0, cal);
        assertEquals(10, row.points);
        assertEquals(0, row.firstFrame);
        assertEquals(9, row.lastFrame);
        assertEquals(18.0, row.duration, 1e-9);
        assertEquals(9.0, row.pathLength, 1e-9);        // 9 steps x 2 px x 0.5 um
        assertEquals(9.0, row.netDisplacement, 1e-9);
        assertEquals(0.5, row.meanSpeed, 1e-9);         // 9 um in 18 s
        assertEquals(0.5, row.maxSpeed, 1e-9);
        assertEquals(1.0, row.straightness, 1e-9);
        assertEquals("µm/s", cal.speedUnit());
    }

    @Test
    void hiddenFramesAreLeftOutOfPathsAndSpeeds() {
        Map<Integer, Point> m = line(6, 0, 0, 1, 0);
        m.put(3, new Point(40, 40));  // RIPPLE's guess while the object was hidden
        TrackMeasurements.Row row = TrackMeasurements.measure("T", m, Set.of(3), 1, 1, Calibration.NONE);
        assertEquals(6, row.points);
        assertEquals(5, row.visibleFrames);
        assertEquals(5.0, row.pathLength, 1e-9);
        assertEquals(1.0, row.maxSpeed, 1e-9);           // the 2-frame step over the gap is 1 px/frame
    }

    @Test
    void emptyAndStillTracksDoNotDivideByZero() {
        TrackMeasurements.Row empty = TrackMeasurements.measure("E", Map.of(), null, 1, 1, Calibration.NONE);
        assertEquals(0, empty.points);
        assertEquals(-1, empty.firstFrame);
        assertTrue(Double.isNaN(empty.meanSpeed));
        TrackMeasurements.Row still = TrackMeasurements.measure("S", line(4, 3, 3, 0, 0), null, 1, 1, Calibration.NONE);
        assertEquals(0.0, still.pathLength, 1e-9);
        assertTrue(Double.isNaN(still.straightness));
    }

    @Test
    void findsSuddenJumps() {
        Map<Integer, Point> m = line(12, 10, 10, 1, 0);
        m.put(6, new Point(40, 10));
        List<TrackMeasurements.Issue> issues = TrackMeasurements.check(Map.of("T", m), null, 100, 100, 1, 1,
            new TrackMeasurements.Checks());
        assertEquals(2, issues.size(), issues.toString());  // the jump out and the jump back
        assertEquals(TrackMeasurements.IssueType.JUMP, issues.get(0).type);
        assertEquals(6, issues.get(0).frame);
        assertEquals(7, issues.get(1).frame);
    }

    @Test
    void smallWigglesAreNotJumps() {
        Map<Integer, Point> m = new HashMap<>();
        for (int f = 0; f < 20; f++) {
            m.put(f, new Point(50 + (f % 2), 50));  // 1 px back and forth
        }
        assertTrue(TrackMeasurements.check(Map.of("T", m), null, 100, 100, 1, 1,
            new TrackMeasurements.Checks()).isEmpty());
    }

    @Test
    void findsTracksThatTouchOncePerEpisode() {
        Map<Integer, Point> a = line(10, 10, 50, 0, 0);
        Map<Integer, Point> b = new HashMap<>();
        for (int f = 0; f < 10; f++) {
            b.put(f, new Point(f >= 4 && f <= 6 ? 11 : 30, 50));
        }
        Map<String, Map<Integer, Point>> tracks = new HashMap<>();
        tracks.put("A", a);
        tracks.put("B", b);
        List<TrackMeasurements.Issue> issues = TrackMeasurements.check(tracks, null, 100, 100, 1, 1,
            new TrackMeasurements.Checks());
        List<TrackMeasurements.Issue> touching = issues.stream()
            .filter(i -> i.type == TrackMeasurements.IssueType.CLOSE_TRACKS).toList();
        assertEquals(1, touching.size(), issues.toString());
        assertEquals(4, touching.get(0).frame);
        assertEquals(3, touching.get(0).frames);
        assertEquals("B", touching.get(0).otherTrackId);
    }

    @Test
    void hiddenFramesDoNotCountAsTouching() {
        Map<String, Map<Integer, Point>> tracks = Map.of("A", line(5, 10, 10, 0, 0), "B", line(5, 10, 11, 0, 0));
        Set<Integer> allHidden = new HashSet<>(List.of(0, 1, 2, 3, 4));
        assertTrue(TrackMeasurements.check(tracks, Map.of("B", allHidden), 100, 100, 1, 1,
            new TrackMeasurements.Checks()).isEmpty());
    }

    @Test
    void findsRunsAtTheImageEdge() {
        Map<Integer, Point> m = line(6, 0, 20, 0, 0);
        m.put(2, new Point(5, 20));
        List<TrackMeasurements.Issue> issues = TrackMeasurements.check(Map.of("T", m), null, 64, 64, 1, 1,
            new TrackMeasurements.Checks());
        assertEquals(2, issues.size(), issues.toString());
        assertEquals(0, issues.get(0).frame);
        assertEquals(2, issues.get(0).frames);
        assertEquals(3, issues.get(1).frame);
        assertEquals(3, issues.get(1).frames);
    }

    @Test
    void readsTheCalibrationImageJStoresInATiff(@TempDir Path dir) {
        ImagePlus imp = IJ.createImage("cal", "8-bit black", 16, 12, 5);
        imp.setDimensions(1, 1, 5);
        ij.measure.Calibration c = imp.getCalibration();
        c.pixelWidth = 0.65;
        c.pixelHeight = 0.65;
        c.setUnit("micron");
        c.frameInterval = 2.5;
        c.setTimeUnit("sec");
        String calibrated = dir.resolve("calibrated.tif").toString();
        assertTrue(IJ.saveAsTiff(imp, calibrated));
        Calibration read = Calibration.readFromFile(calibrated);
        assertEquals(0.65, read.pixelSize, 1e-9);
        assertEquals("µm", read.spaceUnit);
        assertEquals(2.5, read.frameInterval, 1e-9);
        assertEquals("s", read.timeUnit);

        ImagePlus plain = IJ.createImage("plain", "8-bit black", 16, 12, 3);
        String uncalibrated = dir.resolve("plain.tif").toString();
        assertTrue(IJ.saveAsTiff(plain, uncalibrated));
        assertEquals(Calibration.NONE, Calibration.readFromFile(uncalibrated));
        assertEquals(Calibration.NONE, Calibration.readFromFile(dir.resolve("missing.tif").toString()));
        assertEquals(Calibration.NONE, Calibration.readFromFile(null));
    }

    @Test
    void calibrationSurvivesJsonAndRejectsNonsense() {
        Calibration cal = new Calibration(0.2, "um", 0.1, "s");
        assertEquals(cal, Calibration.fromJson(cal.toJson()));
        assertEquals(Calibration.NONE, Calibration.fromJson(null));
        Calibration bad = new Calibration(-1, "mm", Double.NaN, "s");
        assertEquals(1.0, bad.pixelSize);
        assertEquals("px", bad.spaceUnit);
        assertEquals("frame", bad.timeUnit);
    }
}
