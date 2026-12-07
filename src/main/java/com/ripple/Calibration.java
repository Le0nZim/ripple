package com.ripple;

import ij.IJ;
import ij.ImagePlus;
import org.json.JSONObject;

import java.io.File;
import java.util.Locale;

/**
 * Physical scale of a video: the size of one pixel of the original video and the
 * time between frames. Track measurements use it to report micrometres and
 * seconds instead of pixels and frames.
 */
public final class Calibration {

    /** No calibration: pixels and frames. */
    public static final Calibration NONE = new Calibration(1.0, "px", 1.0, "frame");

    /** Size of one original-resolution pixel, in {@link #spaceUnit}. */
    public final double pixelSize;
    public final String spaceUnit;
    /** Time between consecutive frames, in {@link #timeUnit}. */
    public final double frameInterval;
    public final String timeUnit;

    public Calibration(double pixelSize, String spaceUnit, double frameInterval, String timeUnit) {
        // A size "in pixels" or an interval "in frames" is no calibration: 1 px per pixel, 1 frame per frame.
        boolean pixelOk = pixelSize > 0 && Double.isFinite(pixelSize) && !isPixelUnit(spaceUnit);
        boolean timeOk = frameInterval > 0 && Double.isFinite(frameInterval) && !isFrameUnit(timeUnit);
        this.pixelSize = pixelOk ? pixelSize : 1.0;
        this.spaceUnit = pixelOk ? cleanUnit(spaceUnit, "px") : "px";
        this.frameInterval = timeOk ? frameInterval : 1.0;
        this.timeUnit = timeOk ? cleanUnit(timeUnit, "frame") : "frame";
    }

    private static boolean isPixelUnit(String unit) {
        String u = unit == null ? "" : unit.trim().toLowerCase(Locale.ROOT);
        return u.isEmpty() || u.equals("px") || u.equals("pixel") || u.equals("pixels") || u.equals("pix");
    }

    private static boolean isFrameUnit(String unit) {
        String u = unit == null ? "" : unit.trim().toLowerCase(Locale.ROOT);
        return u.isEmpty() || u.equals("frame") || u.equals("frames");
    }

    public boolean hasSpace() {
        return !"px".equals(spaceUnit);
    }

    public boolean hasTime() {
        return !"frame".equals(timeUnit);
    }

    /** Speed unit, for example "µm/s" or "px/frame". */
    public String speedUnit() {
        return spaceUnit + "/" + timeUnit;
    }

    public JSONObject toJson() {
        return new JSONObject()
            .put("pixel_size", pixelSize)
            .put("space_unit", spaceUnit)
            .put("frame_interval", frameInterval)
            .put("time_unit", timeUnit);
    }

    /** Reads the "calibration" object of a saved annotation file; missing or invalid parts fall back to pixels and frames. */
    public static Calibration fromJson(JSONObject json) {
        if (json == null) {
            return NONE;
        }
        return new Calibration(json.optDouble("pixel_size", 1.0), json.optString("space_unit", "px"),
            json.optDouble("frame_interval", 1.0), json.optString("time_unit", "frame"));
    }

    /**
     * The calibration stored in a TIFF written by ImageJ or Fiji (pixel size and
     * frame interval), read from the file header without loading the pixels.
     * Returns {@link #NONE} for other files or when the TIFF has no calibration.
     */
    public static Calibration readFromFile(String path) {
        if (path == null) {
            return NONE;
        }
        String lower = path.toLowerCase(Locale.ROOT);
        if (!(lower.endsWith(".tif") || lower.endsWith(".tiff")) || !new File(path).isFile()) {
            return NONE;
        }
        ImagePlus header = null;
        try {
            header = IJ.openVirtual(path);
            if (header == null) {
                return NONE;
            }
            ij.measure.Calibration cal = header.getCalibration();
            String unit = cal.getUnit();
            // RIPPLE measures with one pixel size: a file whose pixels are not square
            // (a resliced stack, for example) is measured in pixels instead of wrongly.
            boolean square = Math.abs(cal.pixelWidth - cal.pixelHeight) <= 1e-3 * Math.abs(cal.pixelWidth);
            boolean spatial = cal.scaled() && square && unit != null && !unit.isBlank()
                && !"pixel".equalsIgnoreCase(unit) && !"pixels".equalsIgnoreCase(unit);
            double interval = cal.frameInterval;
            String timeUnit = cal.getTimeUnit();
            boolean timed = interval > 0 && timeUnit != null && !timeUnit.isBlank();
            // TIFF stores the resolution as a fraction (0.65 reads back as 0.6500002).
            return new Calibration(spatial ? round6(cal.pixelWidth) : 1.0, spatial ? normalizeUnit(unit) : "px",
                timed ? round6(interval) : 1.0, timed ? normalizeUnit(timeUnit) : "frame");
        } catch (Exception | LinkageError e) {
            return NONE;
        } finally {
            if (header != null) {
                header.close();
            }
        }
    }

    /** Rounds to 6 significant digits. */
    static double round6(double v) {
        return Double.parseDouble(String.format(Locale.ROOT, "%.6g", v));
    }

    /** "micron" and "um" become "µm", "sec" becomes "s"; other units are kept. */
    static String normalizeUnit(String unit) {
        String u = unit.trim();
        switch (u.toLowerCase(Locale.ROOT)) {
            case "micron": case "microns": case "um": case "µm": case "μm": return "µm";
            case "sec": case "second": case "seconds": return "s";
            case "msec": case "millisecond": case "milliseconds": return "ms";
            case "minute": case "minutes": return "min";
            default: return u;
        }
    }

    private static String cleanUnit(String unit, String fallback) {
        return unit == null || unit.isBlank() ? fallback : normalizeUnit(unit);
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Calibration)) {
            return false;
        }
        Calibration c = (Calibration) o;
        return c.pixelSize == pixelSize && c.frameInterval == frameInterval
            && c.spaceUnit.equals(spaceUnit) && c.timeUnit.equals(timeUnit);
    }

    @Override
    public int hashCode() {
        return java.util.Objects.hash(pixelSize, spaceUnit, frameInterval, timeUnit);
    }

    @Override
    public String toString() {
        return String.format(Locale.ROOT, "%s %s/pixel, %s %s/frame",
            trim(pixelSize), spaceUnit, trim(frameInterval), timeUnit);
    }

    static String trim(double v) {
        String s = String.format(Locale.ROOT, "%.6g", v);
        if (s.contains("e") || s.contains("E")) {
            return s;
        }
        if (s.contains(".")) {
            s = s.replaceAll("0+$", "").replaceAll("\\.$", "");
        }
        return s;
    }
}
