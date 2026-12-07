package com.ripple;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/** Reads the test files kept as zip archives in src/test/resources. */
final class TestFiles {

    private TestFiles() {
    }

    /** The files of a zip archive among the test resources, by name. */
    static Map<String, byte[]> entries(String resource) throws IOException {
        Map<String, byte[]> out = new LinkedHashMap<>();
        try (InputStream in = TestFiles.class.getResourceAsStream(resource)) {
            if (in == null) {
                throw new IOException("missing test resource " + resource);
            }
            ZipInputStream zip = new ZipInputStream(in);
            for (ZipEntry e = zip.getNextEntry(); e != null; e = zip.getNextEntry()) {
                if (!e.isDirectory()) {
                    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                    zip.transferTo(bytes);
                    out.put(e.getName(), bytes.toByteArray());
                }
            }
        }
        return out;
    }

    /** Unpacks a zip archive among the test resources into a folder. */
    static void unzip(String resource, Path folder) throws IOException {
        for (Map.Entry<String, byte[]> e : entries(resource).entrySet()) {
            Path file = folder.resolve(e.getKey()).normalize();
            if (!file.startsWith(folder)) {
                throw new IOException("entry outside the folder: " + e.getKey());
            }
            Files.createDirectories(file.getParent());
            Files.write(file, e.getValue());
        }
    }

    /** Lines of manifest.txt in an archive of compressed samples: name, length and SHA-256 of the plain data. */
    static String[] manifest(Map<String, byte[]> entries) {
        return new String(entries.get("manifest.txt"), StandardCharsets.UTF_8).trim().split("\n");
    }

    static String sha256(byte[] data) throws IOException {
        try {
            StringBuilder hex = new StringBuilder();
            for (byte b : MessageDigest.getInstance("SHA-256").digest(data)) {
                hex.append(String.format("%02x", b));
            }
            return hex.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IOException(e);
        }
    }
}
