package com.ripple;

import java.util.Locale;

/**
 * Formats the numbers in a column of RIPPLE's tables (track statistics, annotation activity,
 * quality check) with one number of decimals for the whole column, so the values line up and
 * compare at a glance. Exports keep full precision; this is only for display.
 */
final class TableFormat {

    private static final int MAX_DECIMALS = 3;

    private TableFormat() {
    }

    /**
     * The number of decimals for a column: enough for four significant digits of its largest
     * value, at most three, and no more than the values need (a column of whole numbers gets none).
     */
    static int decimals(Iterable<?> values) {
        double largest = 0;
        int needed = 0;
        for (Object o : values) {
            if (!(o instanceof Number)) {
                continue;
            }
            double v = ((Number) o).doubleValue();
            if (Double.isNaN(v) || Double.isInfinite(v)) {
                continue;
            }
            largest = Math.max(largest, Math.abs(v));
            needed = Math.max(needed, decimalsNeeded(v));
        }
        int digitsBeforePoint = largest < 1 ? 0 : (int) Math.floor(Math.log10(largest)) + 1;
        int forFourDigits = Math.max(0, 4 - digitsBeforePoint);
        return Math.min(Math.min(forFourDigits, needed), MAX_DECIMALS);
    }

    /** A value with the given number of decimals; "–" when there is none. */
    static String format(double v, int decimals) {
        if (Double.isNaN(v) || Double.isInfinite(v)) {
            return "–";
        }
        double a = Math.abs(v);
        if (a != 0 && (a < 0.001 || a >= 1e7)) {
            return String.format(Locale.ROOT, "%.3g", v);
        }
        if (a != 0 && a < 0.5 * Math.pow(10, -decimals)) {
            // The column's decimals would show this value as 0: show two digits of it.
            int digits = (int) Math.ceil(-Math.log10(a)) + 1;
            return String.format(Locale.ROOT, "%." + Math.min(digits, 4) + "f", v);
        }
        return String.format(Locale.ROOT, "%." + decimals + "f", v);
    }

    /** Decimals (up to three) that show the value exactly, ignoring floating-point noise. */
    private static int decimalsNeeded(double v) {
        for (int d = 0; d < MAX_DECIMALS; d++) {
            double scaled = v * Math.pow(10, d);
            if (Math.abs(scaled - Math.rint(scaled)) < 1e-9 * Math.max(1, Math.abs(scaled))) {
                return d;
            }
        }
        return MAX_DECIMALS;
    }
}
