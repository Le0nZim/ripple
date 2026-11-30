package com.ripple;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/**
 * Loads the help pages from {@code src/main/resources/help/} and turns their
 * simple text format into HTML for the Help window.
 *
 * <p>Text format (kept plain so anyone can edit the pages):
 * <ul>
 *   <li>First line: page title. Lines in CAPITALS: section headings.</li>
 *   <li>{@code - item} bullets and {@code 1. item} numbered steps; lines
 *       indented by two spaces continue the item above.</li>
 *   <li>{@code Key  Description} (two or more spaces between): a two-column
 *       table, e.g. shortcuts or terms; indented lines continue the
 *       description.</li>
 *   <li>{@code TIP:} / {@code NOTE:} paragraphs: highlighted boxes.</li>
 *   <li>Other indented lines (file names, commands): code.</li>
 *   <li>Everything else: paragraphs, separated by blank lines.</li>
 * </ul>
 */
public class HelpContentLoader {

    private static final String HELP_RESOURCE_PATH = "/help/";

    /** Tab name to resource file, in the order shown. */
    private static final Map<String, String> HELP_TABS = new LinkedHashMap<>();

    static {
        HELP_TABS.put("Getting Started", "getting_started.txt");
        HELP_TABS.put("Tracks & Corrections", "tracks.txt");
        HELP_TABS.put("Navigation & Review", "navigation.txt");
        HELP_TABS.put("Optical Flow", "optical_flow.txt");
        HELP_TABS.put("Detection", "detection.txt");
        HELP_TABS.put("Long Videos", "long_videos.txt");
        HELP_TABS.put("SAT", "sat.txt");
        HELP_TABS.put("GPU vs CPU", "gpu_features.txt");
        HELP_TABS.put("Saving & Export", "import_export.txt");
        HELP_TABS.put("Install & Update", "install_update.txt");
        HELP_TABS.put("Troubleshooting", "troubleshooting.txt");
        HELP_TABS.put("Shortcuts", "shortcuts.txt");
    }

    private static final Pattern TABLE_ROW = Pattern.compile("^(\\S(?:.*?\\S)?) {2,}(\\S.*)$");
    private static final Pattern NUMBERED = Pattern.compile("^(\\d+)\\.\\s+(.*)$");
    private static final Pattern CALLOUT = Pattern.compile("^(TIP|NOTE):\\s*(.*)$");

    /** All tabs, in display order: tab name to raw page text. */
    public static Map<String, String> loadAllHelpContent() {
        Map<String, String> content = new LinkedHashMap<>();
        for (Map.Entry<String, String> entry : HELP_TABS.entrySet()) {
            content.put(entry.getKey(), loadHelpFile(entry.getValue()));
        }
        return content;
    }

    /** One page from resources, or a short fallback when it is missing. */
    public static String loadHelpFile(String filename) {
        String resourcePath = HELP_RESOURCE_PATH + filename;
        try (InputStream is = HelpContentLoader.class.getResourceAsStream(resourcePath)) {
            if (is == null) {
                System.err.println("[HelpContentLoader] Resource not found: " + resourcePath);
                return getDefaultContent(filename);
            }
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(is, StandardCharsets.UTF_8))) {
                return reader.lines().collect(Collectors.joining("\n"));
            }
        } catch (IOException e) {
            System.err.println("[HelpContentLoader] Error reading " + resourcePath + ": " + e.getMessage());
            return getDefaultContent(filename);
        }
    }

    /** Number of case-insensitive occurrences of {@code query} in a page (0 for a blank query). */
    public static int countMatches(String text, String query) {
        if (text == null || query == null || query.isBlank()) {
            return 0;
        }
        String haystack = text.toLowerCase(Locale.ROOT).replaceAll("\\s+", " ");
        String needle = query.trim().toLowerCase(Locale.ROOT).replaceAll("\\s+", " ");
        int count = 0;
        for (int i = haystack.indexOf(needle); i >= 0; i = haystack.indexOf(needle, i + needle.length())) {
            count++;
        }
        return count;
    }

    // ------------------------------------------------------------------
    // Text format to HTML
    // ------------------------------------------------------------------

    private enum Block { NONE, PARAGRAPH, CALLOUT, BULLETS, NUMBERS, TABLE, CODE }

    /** Convert a help page to the inner HTML of a {@code <body>}. */
    public static String toHtmlBody(String text) {
        StringBuilder html = new StringBuilder();
        if (text == null) {
            return "";
        }
        String[] lines = text.replace("\r", "").split("\n", -1);
        Block block = Block.NONE;
        boolean titleDone = false;
        StringBuilder item = null;      // current paragraph / list item / description
        String rowKey = null;           // current table row key
        String calloutKind = null;

        for (String raw : lines) {
            String line = stripTrailing(raw);
            boolean indented = line.startsWith("  ");
            String trimmed = line.trim();

            if (trimmed.isEmpty()) {
                closeBlock(html, block, item, rowKey, calloutKind);
                block = Block.NONE;
                item = null;
                rowKey = null;
                continue;
            }

            if (!titleDone && !indented) {
                html.append("<h1>").append(escape(trimmed)).append("</h1>\n");
                titleDone = true;
                continue;
            }

            // Continuation of a list item or table description.
            if (indented && item != null
                    && (block == Block.BULLETS || block == Block.NUMBERS || block == Block.TABLE
                        || block == Block.CALLOUT || block == Block.PARAGRAPH)
                    && block != Block.CODE) {
                if (block == Block.PARAGRAPH) {
                    // An indented line after a paragraph is code, not prose.
                    closeBlock(html, block, item, rowKey, calloutKind);
                    block = Block.NONE;
                    item = null;
                } else {
                    item.append(' ').append(trimmed);
                    continue;
                }
            }

            if (indented) {
                if (block != Block.CODE) {
                    closeBlock(html, block, item, rowKey, calloutKind);
                    html.append("<pre>");
                    block = Block.CODE;
                    item = null;
                } else {
                    html.append('\n');
                }
                html.append(escape(line.substring(2)));
                continue;
            }

            if (isHeading(trimmed)) {
                closeBlock(html, block, item, rowKey, calloutKind);
                html.append("<h2>").append(escape(trimmed)).append("</h2>\n");
                block = Block.NONE;
                item = null;
                continue;
            }

            Matcher callout = CALLOUT.matcher(trimmed);
            if (callout.matches()) {
                closeBlock(html, block, item, rowKey, calloutKind);
                block = Block.CALLOUT;
                calloutKind = callout.group(1).toLowerCase(Locale.ROOT);
                item = new StringBuilder(callout.group(2));
                continue;
            }

            if (trimmed.startsWith("- ")) {
                if (block != Block.BULLETS) {
                    closeBlock(html, block, item, rowKey, calloutKind);
                    html.append("<ul>\n");
                    block = Block.BULLETS;
                } else {
                    flushItem(html, item);
                }
                item = new StringBuilder(trimmed.substring(2));
                continue;
            }

            Matcher numbered = NUMBERED.matcher(trimmed);
            if (numbered.matches()) {
                if (block != Block.NUMBERS) {
                    closeBlock(html, block, item, rowKey, calloutKind);
                    html.append("<ol>\n");
                    block = Block.NUMBERS;
                } else {
                    flushItem(html, item);
                }
                item = new StringBuilder(numbered.group(2));
                continue;
            }

            Matcher row = TABLE_ROW.matcher(trimmed);
            if (row.matches() && block != Block.PARAGRAPH && block != Block.CALLOUT) {
                if (block != Block.TABLE) {
                    closeBlock(html, block, item, rowKey, calloutKind);
                    html.append("<table>\n");
                    block = Block.TABLE;
                } else {
                    flushRow(html, rowKey, item);
                }
                rowKey = row.group(1);
                item = new StringBuilder(row.group(2));
                continue;
            }

            // Plain text: start or continue a paragraph (or a callout).
            if (block == Block.PARAGRAPH || block == Block.CALLOUT) {
                item.append(' ').append(trimmed);
            } else {
                closeBlock(html, block, item, rowKey, calloutKind);
                block = Block.PARAGRAPH;
                item = new StringBuilder(trimmed);
            }
        }
        closeBlock(html, block, item, rowKey, calloutKind);
        return html.toString();
    }

    private static boolean isHeading(String trimmed) {
        if (trimmed.length() > 70) {
            return false;
        }
        int letters = 0;
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if (Character.isLowerCase(c)) {
                return false;
            }
            if (Character.isLetter(c)) {
                letters++;
            }
        }
        return letters >= 3 && !trimmed.startsWith("- ") && !CALLOUT.matcher(trimmed).matches();
    }

    private static void flushItem(StringBuilder html, StringBuilder item) {
        if (item != null) {
            html.append("<li>").append(escape(item.toString())).append("</li>\n");
        }
    }

    private static void flushRow(StringBuilder html, String key, StringBuilder description) {
        if (key != null) {
            html.append("<tr><td class=\"key\">").append(escape(key)).append("</td><td>")
                .append(escape(description == null ? "" : description.toString())).append("</td></tr>\n");
        }
    }

    private static void closeBlock(StringBuilder html, Block block, StringBuilder item,
                                   String rowKey, String calloutKind) {
        switch (block) {
            case PARAGRAPH -> html.append("<p>").append(escape(item.toString())).append("</p>\n");
            case CALLOUT -> html.append("<div class=\"").append(calloutKind).append("\"><b>")
                .append("tip".equals(calloutKind) ? "Tip: " : "Note: ").append("</b>")
                .append(escape(item.toString())).append("</div>\n");
            case BULLETS -> {
                flushItem(html, item);
                html.append("</ul>\n");
            }
            case NUMBERS -> {
                flushItem(html, item);
                html.append("</ol>\n");
            }
            case TABLE -> {
                flushRow(html, rowKey, item);
                html.append("</table>\n");
            }
            case CODE -> html.append("</pre>\n");
            default -> {
            }
        }
    }

    private static String stripTrailing(String s) {
        int end = s.length();
        while (end > 0 && Character.isWhitespace(s.charAt(end - 1))) {
            end--;
        }
        return s.substring(0, end);
    }

    static String escape(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }

    /** Plain-text fallback used by older callers. */
    public static String formatForDisplay(String text) {
        return text == null ? "" : text;
    }

    private static String getDefaultContent(String filename) {
        String title = filename.replace(".txt", "").replace("_", " ").toUpperCase(Locale.ROOT);
        return title + "\n\nThis help page is missing. Reinstall RIPPLE or see "
            + "https://github.com/Le0nZim/ripple";
    }
}
