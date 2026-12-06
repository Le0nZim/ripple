package com.ripple;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

class TableFormatTest {

    private static List<String> column(Double... values) {
        int d = TableFormat.decimals(Arrays.asList(values));
        return Arrays.stream(values).map(v -> TableFormat.format(v, d)).toList();
    }

    @Test
    void oneNumberOfDecimalsPerColumn() {
        // Path lengths in micrometres: the largest has three digits before the point, so one decimal.
        assertEquals(List.of("116.1", "87.5", "39.2"), column(116.0997, 87.529, 39.17));
        // Speeds below 10: three decimals for every row, trailing zeros kept so the column lines up.
        assertEquals(List.of("1.470", "1.108"), column(1.47, 1.1083));
        assertEquals(List.of("0.515", "0.639"), column(0.5149, 0.6391));
    }

    @Test
    void noMoreDecimalsThanTheValuesHave() {
        assertEquals(List.of("79", "80"), column(79.0, 80.0));
        assertEquals(List.of("4.2", "0.5", "2.5"), column(4.2, 0.5, 2.5));
        assertEquals(List.of("19.25", "3.10"), column(19.246, 3.1));
    }

    @Test
    void missingTinyAndHugeValues() {
        assertEquals(List.of("–", "2.50", "10.25"), column(Double.NaN, 2.5, 10.25));
        assertEquals("1.23e-05", TableFormat.format(0.0000123, 3));
        assertEquals("1.23e+08", TableFormat.format(123_000_000.0, 0));
        assertEquals(0, TableFormat.decimals(List.of("text", 3.0)));
    }
}
