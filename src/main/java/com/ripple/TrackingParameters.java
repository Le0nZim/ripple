package com.ripple;

import org.json.JSONObject;

import java.awt.Point;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Shared validation and local-correction helpers for tracking parameters.
 * Used by the UI, configuration persistence, and backend request assembly.
 */
public final class TrackingParameters {

    public static final double MIN_BLOB_SEARCH_RADIUS = 1.0;
    public static final double MAX_BLOB_SEARCH_RADIUS = 500.0;
    public static final double DEFAULT_BLOB_SEARCH_RADIUS = 15.0;

    public static final int MIN_LOCAL_WINDOW = 3;
    public static final int MAX_LOCAL_WINDOW = 10_001;
    public static final int DEFAULT_LOCAL_WINDOW = 11;

    /** Correction style labels shown in the UI, in the same order as their IDs. The default is first. */
    public static final String[] CORRECTION_METHOD_LABELS = {
        "RIPTIDE", "Full-Blend (legacy)", "Blob-Assisted"};
    private static final String[] CORRECTION_METHOD_IDS = {
        Constants.CORRECTION_METHOD_RIPTIDE, Constants.CORRECTION_METHOD_FULL_BLEND,
        Constants.CORRECTION_METHOD_BLOB_ASSISTED};

    /**
     * Config key that records the release whose default correction style the
     * user's settings were last moved to (see {@link #migrateCorrectionMethod}).
     */
    public static final String KEY_CORRECTION_METHOD_DEFAULT_OF = "correction.method.default.of";
    /**
     * Release whose default style (RIPTIDE) saved settings are moved to. RIPTIDE
     * became the default in 1.3.0, but copies installed with an installer read
     * this mark from the settings shipped with the program and kept Full-Blend,
     * so 1.4.0 moves saved settings once more.
     */
    public static final String RIPTIDE_DEFAULT_RELEASE = "1.4.0";

    private TrackingParameters() {
    }

    /**
     * The style a stored setting runs with: a style RIPPLE still has, or the
     * default (RIPTIDE) for a missing value or a style that was removed.
     */
    public static String normalizeCorrectionMethod(String methodId) {
        String id = methodId == null ? "" : methodId.trim();
        for (String known : CORRECTION_METHOD_IDS) {
            if (known.equals(id)) {
                return known;
            }
        }
        return Constants.DEFAULT_CORRECTION_METHOD;
    }

    /** UI label for a stored correction method ID; unknown or removed IDs show as the default. */
    public static String correctionMethodLabel(String methodId) {
        String id = normalizeCorrectionMethod(methodId);
        for (int i = 0; i < CORRECTION_METHOD_IDS.length; i++) {
            if (CORRECTION_METHOD_IDS[i].equals(id)) {
                return CORRECTION_METHOD_LABELS[i];
            }
        }
        return CORRECTION_METHOD_LABELS[0];
    }

    /** Short name of a style for status messages ("Full-Blend" without the legacy note). */
    public static String correctionMethodName(String methodId) {
        String label = correctionMethodLabel(methodId);
        int note = label.indexOf(" (");
        return note > 0 ? label.substring(0, note) : label;
    }

    /** Correction method ID for a UI label; unknown labels fall back to the default. */
    public static String correctionMethodId(String label) {
        for (int i = 0; i < CORRECTION_METHOD_LABELS.length; i++) {
            if (CORRECTION_METHOD_LABELS[i].equals(label)) {
                return CORRECTION_METHOD_IDS[i];
            }
        }
        return Constants.DEFAULT_CORRECTION_METHOD;
    }

    /**
     * Moves saved settings to RIPTIDE once, when RIPPLE first runs as 1.3.0 or later.
     * Until then Full-Blend was the default, so a saved "full_blend" almost always
     * means the user kept the default; styles that RIPPLE no longer has move too.
     * A style chosen after the move (including
     * Full-Blend) is kept, and so is Blob-Assisted, which was never a default.
     *
     * @return true when the settings changed and should be saved
     */
    public static boolean migrateCorrectionMethod(java.util.Properties config) {
        if (config == null || RIPTIDE_DEFAULT_RELEASE.equals(config.getProperty(KEY_CORRECTION_METHOD_DEFAULT_OF))) {
            return false;
        }
        String stored = config.getProperty("correction.method");
        if (stored == null || !Constants.CORRECTION_METHOD_BLOB_ASSISTED.equals(stored.trim())) {
            config.setProperty("correction.method", Constants.DEFAULT_CORRECTION_METHOD);
        }
        config.setProperty(KEY_CORRECTION_METHOD_DEFAULT_OF, RIPTIDE_DEFAULT_RELEASE);
        return true;
    }

    /**
     * The settings of an installed copy: the user's own file over the settings
     * shipped with the program. Whether the correction style was already moved
     * to the current default is read from the user's file only; the shipped
     * settings always carry the mark of their own release.
     */
    public static java.util.Properties overShippedSettings(java.util.Properties shipped, java.util.Properties user) {
        java.util.Properties merged = new java.util.Properties();
        if (shipped != null) {
            merged.putAll(shipped);
        }
        if (user != null) {
            merged.remove(KEY_CORRECTION_METHOD_DEFAULT_OF);
            merged.putAll(user);
        }
        return merged;
    }

    private static final Pattern SUGGESTED_FRAME = Pattern.compile("\"suggested_frame\"\\s*:\\s*(\\d+)");

    /**
     * The "check this frame next" suggestion (0-indexed global frame) that
     * RIPTIDE returns, from a tracking-server response, or null when the
     * response has none.
     */
    public static Integer suggestedFrame(JSONObject response) {
        if (response == null || !response.has("suggested_frame")) {
            return null;
        }
        int frame = response.optInt("suggested_frame", -1);
        return frame >= 0 ? frame : null;
    }

    /**
     * Same as {@link #suggestedFrame(JSONObject)} for the text the tracking
     * wrapper script prints (the server's JSON reply, possibly after log lines).
     * The last occurrence wins because the reply is printed last.
     */
    public static Integer parseSuggestedFrame(String wrapperOutput) {
        if (wrapperOutput == null) {
            return null;
        }
        Matcher m = SUGGESTED_FRAME.matcher(wrapperOutput);
        Integer found = null;
        while (m.find()) {
            try {
                found = Integer.parseInt(m.group(1));
            } catch (NumberFormatException e) {
                found = null;
            }
        }
        return found;
    }

    /**
     * Validates blob search radius in pixels. Must be finite and positive.
     * Values below 5 are allowed; the backend uses integer pixel windows.
     */
    public static double validateBlobSearchRadius(String rawValue, double defaultValue) {
        if (rawValue == null || rawValue.trim().isEmpty()) {
            return clampBlobSearchRadius(defaultValue);
        }
        try {
            double value = Double.parseDouble(rawValue.trim());
            if (!Double.isFinite(value) || value <= 0) {
                return clampBlobSearchRadius(defaultValue);
            }
            return clampBlobSearchRadius(value);
        } catch (NumberFormatException ex) {
            return clampBlobSearchRadius(defaultValue);
        }
    }

    public static int validateBlobSearchRadiusPixels(String rawValue, int defaultValue) {
        return (int) Math.round(validateBlobSearchRadius(rawValue, defaultValue));
    }

    public static double clampBlobSearchRadius(double value) {
        return Math.max(MIN_BLOB_SEARCH_RADIUS, Math.min(MAX_BLOB_SEARCH_RADIUS, value));
    }

    /**
     * Normalizes the local correction window to an odd frame count within bounds.
     *
     * @param requestedWindow user-selected window size in frames
     * @param videoFrameCount total frames in the loaded video, or {@code <= 0} for unknown
     */
    public static int normalizeLocalWindow(int requestedWindow, int videoFrameCount) {
        int maxWindow = getLocalWindowMaximum(videoFrameCount);
        int window = Math.max(MIN_LOCAL_WINDOW, Math.min(maxWindow, requestedWindow));
        if (window % 2 == 0) {
            window++;
        }
        if (window > maxWindow) {
            window = maxWindow;
            if (window % 2 == 0) {
                window = Math.max(MIN_LOCAL_WINDOW, window - 1);
            }
        }
        return window;
    }

    public static int normalizeLocalWindow(String rawValue, int videoFrameCount, int defaultValue) {
        int parsed;
        try {
            parsed = Integer.parseInt(rawValue.trim());
        } catch (NumberFormatException | NullPointerException ex) {
            parsed = defaultValue;
        }
        return normalizeLocalWindow(parsed, videoFrameCount);
    }

    public static int getLocalWindowMaximum(int videoFrameCount) {
        if (videoFrameCount <= 0) {
            return MAX_LOCAL_WINDOW;
        }
        int capped = Math.min(MAX_LOCAL_WINDOW, videoFrameCount);
        if (capped % 2 == 0) {
            capped = Math.max(MIN_LOCAL_WINDOW, capped - 1);
        }
        return Math.max(MIN_LOCAL_WINDOW, capped);
    }

    /**
     * Computes the centered local correction frame range, clipped to valid trajectory bounds.
     */
    public static LocalCorrectionRange computeLocalCorrectionRange(
            int correctionFrame,
            int windowFrames,
            int totalFrames) {

        int window = normalizeLocalWindow(windowFrames, totalFrames);
        int halfWindow = window / 2;

        int maxFrame = Math.max(0, totalFrames - 1);
        int start = Math.max(0, correctionFrame - halfWindow);
        int end = Math.min(maxFrame, correctionFrame + halfWindow);

        return new LocalCorrectionRange(start, end, window, correctionFrame);
    }

    /**
     * Returns true when local correction should run instead of global re-optimization.
     */
    public static boolean shouldUseLocalCorrection(
            boolean localModeEnabled,
            Map<Integer, Point> existingTrack,
            int correctionFrame) {

        return localModeEnabled
                && correctionFrame >= 0
                && existingTrack != null
                && existingTrack.size() > 1;
    }

    /**
     * Merges optimized points into the original track for a local frame range only.
     * Frames outside the range and all other tracks remain unchanged by the caller.
     */
    public static Map<Integer, Point> mergeLocalCorrection(
            Map<Integer, Point> originalTrack,
            Map<Integer, Point> optimizedPoints,
            LocalCorrectionRange range) {

        Map<Integer, Point> merged = deepCopyPoints(originalTrack);
        if (optimizedPoints == null || range == null) {
            return merged;
        }
        for (int frame = range.startFrame; frame <= range.endFrame; frame++) {
            Point optimized = optimizedPoints.get(frame);
            if (optimized != null) {
                merged.put(frame, new Point(optimized));
            }
        }
        return merged;
    }

    public static Map<Integer, Point> deepCopyPoints(Map<Integer, Point> source) {
        Map<Integer, Point> copy = new HashMap<>();
        if (source == null) {
            return copy;
        }
        for (Map.Entry<Integer, Point> entry : source.entrySet()) {
            Point point = entry.getValue();
            if (point != null) {
                copy.put(entry.getKey(), new Point(point));
            }
        }
        return copy;
    }

    public static String formatLocalCorrectionRange(LocalCorrectionRange range) {
        if (range == null) {
            return "none";
        }
        return String.format(
                "frames %d-%d (window=%d, center=%d)",
                range.startFrame + 1,
                range.endFrame + 1,
                range.windowFrames,
                range.correctionFrame + 1);
    }

    public static final class LocalCorrectionRange {
        public final int startFrame;
        public final int endFrame;
        public final int windowFrames;
        public final int correctionFrame;

        public LocalCorrectionRange(int startFrame, int endFrame, int windowFrames, int correctionFrame) {
            this.startFrame = startFrame;
            this.endFrame = endFrame;
            this.windowFrames = windowFrames;
            this.correctionFrame = correctionFrame;
        }
    }
}
