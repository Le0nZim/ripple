package com.ripple;

import java.io.IOException;
import java.io.StringReader;
import java.io.StringWriter;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Properties;

/**
 * Three-way merge of {@code config.properties} for the in-app updater.
 *
 * <p>RIPPLE rewrites {@code config.properties} while it runs (recent videos,
 * chooser folders, tracking settings), but the file also ships defaults in the
 * repository. An update must keep the user's settings and still deliver new or
 * changed defaults. For each key:
 * <ul>
 *   <li>the user's value equals the value shipped with the old version
 *       ({@code base}) → the user never changed it, so the new default wins;</li>
 *   <li>otherwise (the user changed it, or the key exists only locally, or the
 *       old shipped file is unknown) → the user's value wins.</li>
 * </ul>
 * Keys that the user never changed and that the new version removed are dropped.
 */
final class UserConfigMerger {

    static final String HEADER = "RIPPLE configuration (merged by the in-app updater)";

    private UserConfigMerger() {
    }

    /**
     * @param baseText     config shipped with the version being replaced, or null if unknown
     * @param userText     the user's current config file
     * @param upstreamText config shipped with the new version
     * @return merged config file text
     */
    static String merge(String baseText, String userText, String upstreamText) throws IOException {
        Properties base = baseText == null ? null : parse(baseText);
        Properties user = parse(userText);
        Properties merged = parse(upstreamText);

        for (String key : user.stringPropertyNames()) {
            String userValue = user.getProperty(key);
            boolean untouchedDefault = base != null
                && base.containsKey(key)
                && Objects.equals(userValue, base.getProperty(key));
            if (!untouchedDefault) {
                merged.setProperty(key, userValue);
            }
        }
        return store(merged);
    }

    static Properties parse(String text) throws IOException {
        Properties props = new Properties();
        if (text != null && !text.isEmpty()) {
            props.load(new StringReader(text));
        }
        return props;
    }

    /** Store with keys sorted so the file stays readable and diffs stay small. */
    static String store(Properties props) throws IOException {
        // Through a byte stream, Properties escapes characters outside Latin-1 (a
        // folder named in Greek or Chinese) as Unicode escapes, the way the app saves them.
        // A Writer would keep them, and the file could then not be written.
        java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
        props.store(bytes, HEADER);
        List<String> header = new ArrayList<>();
        List<String> entries = new ArrayList<>();
        for (String line : bytes.toString(java.nio.charset.StandardCharsets.ISO_8859_1).split("\\R")) {
            if (line.startsWith("#")) {
                header.add(line);
            } else if (!line.isEmpty()) {
                entries.add(line);
            }
        }
        entries.sort(null);
        StringBuilder sb = new StringBuilder();
        for (String line : header) {
            sb.append(line).append(System.lineSeparator());
        }
        for (String line : entries) {
            sb.append(line).append(System.lineSeparator());
        }
        return sb.toString();
    }
}
