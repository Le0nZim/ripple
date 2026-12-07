package com.ripple;

import org.junit.jupiter.api.Test;

import java.awt.Point;
import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class TrackingParametersTest {

    @Test
    void correctionMethodLabelsAndIdsRoundTrip() {
        for (String label : TrackingParameters.CORRECTION_METHOD_LABELS) {
            assertEquals(label, TrackingParameters.correctionMethodLabel(
                TrackingParameters.correctionMethodId(label)));
        }
        assertEquals("Blob-Assisted", TrackingParameters.correctionMethodLabel("blob_assisted"));
        assertEquals("Full-Blend (legacy)", TrackingParameters.correctionMethodLabel("full_blend"));
        assertEquals("full_blend", TrackingParameters.correctionMethodId("Full-Blend (legacy)"));
        assertEquals("Full-Blend", TrackingParameters.correctionMethodName("full_blend"));
        assertEquals("RIPTIDE", TrackingParameters.correctionMethodName("riptide"));
        assertEquals("riptide", TrackingParameters.correctionMethodId("RIPTIDE"));
        assertEquals("RIPTIDE", TrackingParameters.correctionMethodLabel("riptide"));
        assertEquals("riptide", TrackingParameters.correctionMethodId(null));
        assertEquals(3, TrackingParameters.CORRECTION_METHOD_LABELS.length);
        assertEquals("RIPTIDE", TrackingParameters.CORRECTION_METHOD_LABELS[0], "the default style is listed first");
        // Removed styles and unknown values show and run as RIPTIDE.
        assertEquals("RIPTIDE", TrackingParameters.correctionMethodLabel("corridor_dp"));
        assertEquals("RIPTIDE", TrackingParameters.correctionMethodLabel("no-such-method"));
        assertEquals("riptide", TrackingParameters.normalizeCorrectionMethod(" corridor_dp "));
        assertEquals("full_blend", TrackingParameters.normalizeCorrectionMethod("full_blend"));
        assertEquals("riptide", TrackingParameters.normalizeCorrectionMethod(null));
    }

    @Test
    void savedStylesMoveToRiptideOnce() {
        java.util.Properties keptDefault = new java.util.Properties();
        keptDefault.setProperty("correction.method", "full_blend");
        assertTrue(TrackingParameters.migrateCorrectionMethod(keptDefault));
        assertEquals("riptide", keptDefault.getProperty("correction.method"));
        assertFalse(TrackingParameters.migrateCorrectionMethod(keptDefault), "the move happens once");

        // After the move, a user who picks Full-Blend again keeps it.
        keptDefault.setProperty("correction.method", "full_blend");
        assertFalse(TrackingParameters.migrateCorrectionMethod(keptDefault));
        assertEquals("full_blend", keptDefault.getProperty("correction.method"));

        java.util.Properties removed = new java.util.Properties();
        removed.setProperty("correction.method", "corridor_dp");
        assertTrue(TrackingParameters.migrateCorrectionMethod(removed));
        assertEquals("riptide", removed.getProperty("correction.method"));

        java.util.Properties blob = new java.util.Properties();
        blob.setProperty("correction.method", "blob_assisted");
        assertTrue(TrackingParameters.migrateCorrectionMethod(blob));
        assertEquals("blob_assisted", blob.getProperty("correction.method"), "a deliberate choice is kept");

        java.util.Properties fresh = new java.util.Properties();
        assertTrue(TrackingParameters.migrateCorrectionMethod(fresh));
        assertEquals("riptide", fresh.getProperty("correction.method"));
    }

    @Test
    void anInstalledCopyMovesTheUsersOwnSettingsNotTheShippedOnes() {
        java.util.Properties shipped = new java.util.Properties();
        shipped.setProperty("correction.method", "riptide");
        shipped.setProperty(TrackingParameters.KEY_CORRECTION_METHOD_DEFAULT_OF, TrackingParameters.RIPTIDE_DEFAULT_RELEASE);
        shipped.setProperty("flow.method", "dis");

        // Settings saved by 1.2.1: Full-Blend was the default, and there is no mark.
        java.util.Properties old = new java.util.Properties();
        old.setProperty("correction.method", "full_blend");
        java.util.Properties merged = TrackingParameters.overShippedSettings(shipped, old);
        assertEquals("dis", merged.getProperty("flow.method"), "shipped settings fill what the user's file lacks");
        assertTrue(TrackingParameters.migrateCorrectionMethod(merged), "the shipped mark must not hide the user's old file");
        assertEquals("riptide", merged.getProperty("correction.method"));

        // Settings saved by 1.3.0 from an installer carry the 1.3.0 mark with the old style.
        java.util.Properties stale = new java.util.Properties();
        stale.setProperty("correction.method", "full_blend");
        stale.setProperty(TrackingParameters.KEY_CORRECTION_METHOD_DEFAULT_OF, "1.3.0");
        merged = TrackingParameters.overShippedSettings(shipped, stale);
        assertTrue(TrackingParameters.migrateCorrectionMethod(merged));
        assertEquals("riptide", merged.getProperty("correction.method"));

        // A style chosen after the move is kept, and a first start has nothing to move.
        java.util.Properties chosen = new java.util.Properties();
        chosen.setProperty("correction.method", "full_blend");
        chosen.setProperty(TrackingParameters.KEY_CORRECTION_METHOD_DEFAULT_OF, TrackingParameters.RIPTIDE_DEFAULT_RELEASE);
        merged = TrackingParameters.overShippedSettings(shipped, chosen);
        assertFalse(TrackingParameters.migrateCorrectionMethod(merged));
        assertEquals("full_blend", merged.getProperty("correction.method"));
        assertFalse(TrackingParameters.migrateCorrectionMethod(TrackingParameters.overShippedSettings(shipped, null)));
    }

    @Test
    void readsSuggestedFrameFromServerReply() {
        assertEquals(42, TrackingParameters.suggestedFrame(
            new org.json.JSONObject("{\"status\":\"ok\",\"suggested_frame\":42}")));
        assertNull(TrackingParameters.suggestedFrame(new org.json.JSONObject("{\"status\":\"ok\"}")));
        assertNull(TrackingParameters.suggestedFrame(new org.json.JSONObject("{\"suggested_frame\":-1}")));
        assertNull(TrackingParameters.suggestedFrame(null));
    }

    @Test
    void readsSuggestedFrameFromWrapperOutput() {
        // What run_persistent_tracking prints: log lines, then the server's JSON reply.
        String output = "[INFO] Sending track_anchors\n"
            + "{\n  \"status\": \"ok\",\n  \"elapsed_time\": \"0.178s\",\n"
            + "  \"correction_method\": \"riptide\",\n  \"suggested_frame\": 37\n}\n";
        assertEquals(37, TrackingParameters.parseSuggestedFrame(output));
        assertEquals(5, TrackingParameters.parseSuggestedFrame(
            "{\"suggested_frame\": 2}\n{\"suggested_frame\":5}"), "last reply wins");
        assertNull(TrackingParameters.parseSuggestedFrame("{\n  \"status\": \"ok\"\n}"));
        assertNull(TrackingParameters.parseSuggestedFrame(null));
    }

    @Test
    void blobSearchRadiusAcceptsValuesBelowFive() {
        assertEquals(2, TrackingParameters.validateBlobSearchRadiusPixels("2", 15));
        assertEquals(1, TrackingParameters.validateBlobSearchRadiusPixels("1", 15));
        assertEquals(4, TrackingParameters.validateBlobSearchRadiusPixels("4.4", 15));
    }

    @Test
    void blobSearchRadiusRejectsNonPositiveValues() {
        assertEquals(15, TrackingParameters.validateBlobSearchRadiusPixels("0", 15));
        assertEquals(15, TrackingParameters.validateBlobSearchRadiusPixels("-3", 15));
        assertEquals(15, TrackingParameters.validateBlobSearchRadiusPixels("nan", 15));
    }

    @Test
    void localWindowAllowsValuesAboveFiftyOne() {
        assertEquals(101, TrackingParameters.normalizeLocalWindow(101, 500));
        assertEquals(10001, TrackingParameters.normalizeLocalWindow(20000, 0));
    }

    @Test
    void localWindowEnforcesOddSize() {
        assertEquals(11, TrackingParameters.normalizeLocalWindow(10, 500));
        assertEquals(3, TrackingParameters.normalizeLocalWindow(2, 500));
    }

    @Test
    void localWindowClipsToVideoFrameCount() {
        assertEquals(99, TrackingParameters.normalizeLocalWindow(101, 100));
        assertEquals(99, TrackingParameters.getLocalWindowMaximum(100));
    }

    @Test
    void computeLocalCorrectionRangeIsCenteredAndClipped() {
        TrackingParameters.LocalCorrectionRange range =
            TrackingParameters.computeLocalCorrectionRange(50, 11, 100);

        assertEquals(45, range.startFrame);
        assertEquals(55, range.endFrame);
        assertEquals(11, range.windowFrames);
        assertEquals(50, range.correctionFrame);
    }

    @Test
    void mergeLocalCorrectionChangesOnlyWindowFrames() {
        Map<Integer, Point> original = new HashMap<>();
        for (int frame = 0; frame < 20; frame++) {
            original.put(frame, new Point(frame, frame * 10));
        }

        Map<Integer, Point> optimized = new HashMap<>();
        for (int frame = 0; frame < 20; frame++) {
            optimized.put(frame, new Point(999, 999));
        }

        TrackingParameters.LocalCorrectionRange range =
            TrackingParameters.computeLocalCorrectionRange(10, 5, 20);

        Map<Integer, Point> merged = TrackingParameters.mergeLocalCorrection(
            original, optimized, range);

        for (int frame = 0; frame < 20; frame++) {
            Point expected = (frame >= range.startFrame && frame <= range.endFrame)
                ? new Point(999, 999)
                : new Point(frame, frame * 10);
            assertEquals(expected, merged.get(frame), "frame " + frame);
        }
    }

    @Test
    void mergeLocalCorrectionLeavesOtherTracksUntouchedByCallerContract() {
        Map<Integer, Point> trackA = new HashMap<>();
        Map<Integer, Point> trackB = new HashMap<>();
        trackA.put(0, new Point(1, 1));
        trackB.put(0, new Point(5, 5));

        Map<Integer, Point> optimized = new HashMap<>();
        optimized.put(0, new Point(9, 9));

        TrackingParameters.LocalCorrectionRange range =
            new TrackingParameters.LocalCorrectionRange(0, 0, 1, 0);

        Map<Integer, Point> mergedA = TrackingParameters.mergeLocalCorrection(
            trackA, optimized, range);

        assertEquals(new Point(9, 9), mergedA.get(0));
        assertEquals(new Point(5, 5), trackB.get(0));
    }

    @Test
    void shouldUseLocalCorrectionRequiresExistingTrackAndFrame() {
        Map<Integer, Point> track = new HashMap<>();
        track.put(0, new Point(1, 1));
        track.put(1, new Point(2, 2));

        assertTrue(TrackingParameters.shouldUseLocalCorrection(true, track, 1));
        assertFalse(TrackingParameters.shouldUseLocalCorrection(true, track, -1));
        assertFalse(TrackingParameters.shouldUseLocalCorrection(false, track, 1));
        assertFalse(TrackingParameters.shouldUseLocalCorrection(true, null, 1));
    }

    @Test
    void configurationRoundTripPreservesSmallSearchRadiusAndLargeLocalWindow() {
        java.util.Properties config = new java.util.Properties();
        config.setProperty("dis.blob.search.radius", "2");
        config.setProperty("correction.local.window", "101");
        config.setProperty("correction.local.mode", "true");

        assertEquals(2, TrackingParameters.validateBlobSearchRadiusPixels(
            config.getProperty("dis.blob.search.radius"), 15));
        assertEquals(101, TrackingParameters.normalizeLocalWindow(
            config.getProperty("correction.local.window"), 500, 11));
        assertTrue(Boolean.parseBoolean(config.getProperty("correction.local.mode")));
    }

    @Test
    void syntheticLocalCorrectionRegression() {
        Map<Integer, Point> track1 = new HashMap<>();
        Map<Integer, Point> track2 = new HashMap<>();
        for (int frame = 0; frame < 30; frame++) {
            track1.put(frame, new Point(100 + frame, 200));
            track2.put(frame, new Point(50, 50));
        }

        Map<Integer, Point> beforeTrack1 = TrackingParameters.deepCopyPoints(track1);
        Map<Integer, Point> beforeTrack2 = TrackingParameters.deepCopyPoints(track2);

        Map<Integer, Point> optimized = new HashMap<>();
        for (int frame = 0; frame < 30; frame++) {
            optimized.put(frame, new Point(999, 999));
        }

        TrackingParameters.LocalCorrectionRange range =
            TrackingParameters.computeLocalCorrectionRange(15, 9, 30);
        Map<Integer, Point> afterTrack1 = TrackingParameters.mergeLocalCorrection(
            track1, optimized, range);

        for (int frame = 0; frame < 30; frame++) {
            if (frame < range.startFrame || frame > range.endFrame) {
                assertEquals(beforeTrack1.get(frame), afterTrack1.get(frame));
            } else {
                assertEquals(new Point(999, 999), afterTrack1.get(frame));
            }
        }
        assertEquals(beforeTrack2, track2);
    }
}
