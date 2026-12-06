package com.ripple;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.TreeMap;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Update path for installs that are not git clones (GitHub "Download ZIP"),
 * using an in-memory fake of GitHub. Never touches the network.
 */
class SourceArchiveUpdaterTest {

    private static final String OLD_SHA = "1111111111111111111111111111111111111111";
    private static final String NEW_SHA = "2222222222222222222222222222222222222222";

    @TempDir
    Path temp;

    // ------------------------------------------------------------------
    // Check
    // ------------------------------------------------------------------

    @Test
    void zipInstallWithoutVersionInfoOffersLatest() throws Exception {
        Path install = createInstall("unknown", null);
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, result.status, result.message);
        assertEquals(SoftwareUpdater.Source.ARCHIVE, result.source);
        assertEquals(-1, result.behindCount);
        assertEquals(NEW_SHA, result.targetSha);
        assertTrue(result.message.contains("2222222"), result.message);
        assertTrue(result.message.contains("Release v2"), result.message);
    }

    @Test
    void zipInstallOnLatestVersionIsUpToDate() throws Exception {
        Path install = createInstall("current", NEW_SHA);
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertEquals(SoftwareUpdater.Status.UP_TO_DATE, result.status, result.message);
        assertEquals(SoftwareUpdater.Source.ARCHIVE, result.source);
    }

    @Test
    void zipInstallBehindReportsCommitCount() throws Exception {
        Path install = createInstall("behind", OLD_SHA);
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));
        remote.comparison = new SourceArchiveUpdater.Comparison("ahead", 3,
            List.of("2222222 Third", "bbbbbbb Second", "aaaaaaa First"));

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, result.status, result.message);
        assertEquals(3, result.behindCount);
        assertEquals(NEW_SHA, result.targetSha);
        assertTrue(result.message.contains("3 new commits"), result.message);
        assertTrue(result.message.indexOf("Third") < result.message.indexOf("First"), result.message);
    }

    @Test
    void zipInstallWithCommitUnknownToGitHubOffersLatest() throws Exception {
        Path install = createInstall("fork", OLD_SHA);
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));
        remote.comparison = null;  // GitHub answers 404

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, result.status, result.message);
        assertEquals(-1, result.behindCount);
    }

    @Test
    void networkFailureIsReportedAsError() throws Exception {
        Path install = createInstall("offline", null);
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));
        remote.offline = true;

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertEquals(SoftwareUpdater.Status.ERROR, result.status, result.message);
        assertTrue(result.message.contains("network"), result.message);
    }

    @Test
    void packagedInstallIsNotOverwritten() throws Exception {
        Path packaged = temp.resolve("opt-ripple");
        Files.createDirectories(packaged.resolve("lib"));
        Files.writeString(packaged.resolve("lib/ripple.jar"), "jar");
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            packaged.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertEquals(SoftwareUpdater.Status.NOT_A_CLONE, result.status, result.message);
        assertEquals(0, remote.downloads);
    }

    // ------------------------------------------------------------------
    // Apply
    // ------------------------------------------------------------------

    @Test
    void applyArchiveUpdateReplacesSourcesAndKeepsUserData() throws Exception {
        Path install = createInstall("apply", null);
        // User data that must survive.
        Files.writeString(install.resolve("my-video.tif"), "video");
        Files.createDirectories(install.resolve("tools/jdk/bin"));
        Files.writeString(install.resolve("tools/jdk/bin/java.exe"), "jdk");
        Files.writeString(install.resolve("config.properties"),
            "flow.method=dis_fast\nrecent.videos=/data/v.tif\n");
        // A Java source the new version deleted (would break the build if kept).
        Files.writeString(install.resolve("src/main/java/com/ripple/Removed.java"), "class Removed {}");

        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));
        SoftwareUpdater.CheckResult check = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);
        SoftwareUpdater.PreparedUpdate prepared =
            SoftwareUpdater.prepareUpdate(install.toFile(), check, remote);
        SoftwareUpdater.applyPreparedUpdate(install.toFile(), prepared);

        assertEquals("v2", Files.readString(install.resolve("src/main/java/com/ripple/App.java")));
        assertEquals("new", Files.readString(install.resolve("src/main/java/com/ripple/Added.java")));
        assertFalse(Files.exists(install.resolve("src/main/java/com/ripple/Removed.java")));
        assertEquals("video", Files.readString(install.resolve("my-video.tif")));
        assertEquals("jdk", Files.readString(install.resolve("tools/jdk/bin/java.exe")));

        Properties config = UserConfigMerger.parse(Files.readString(install.resolve("config.properties")));
        assertEquals("dis_fast", config.getProperty("flow.method"), "user setting kept");
        assertEquals("/data/v.tif", config.getProperty("recent.videos"));
        assertEquals("on", config.getProperty("new.feature"), "new default added");

        assertEquals(NEW_SHA, SourceArchiveUpdater.readInstalledVersion(install));
        assertFalse(Files.exists(install.resolve("tools/update/staging")));
        assertFalse(Files.exists(install.resolve("tools/update/ripple-" + NEW_SHA + ".zip")));
        assertTrue(Files.exists(install.resolve(SourceArchiveUpdater.CONFIG_BASE_FILE)));

        // The next check sees the new version.
        SoftwareUpdater.CheckResult again = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);
        assertEquals(SoftwareUpdater.Status.UP_TO_DATE, again.status, again.message);
    }

    @Test
    void secondArchiveUpdateUsesStoredBaseForThreeWayMerge() throws Exception {
        Path install = createInstall("two-step", null);
        FakeRemote remote = new FakeRemote(NEW_SHA, archiveFiles("v2"));
        SoftwareUpdater.CheckResult check = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);
        SoftwareUpdater.applyPreparedUpdate(install.toFile(),
            SoftwareUpdater.prepareUpdate(install.toFile(), check, remote));

        // v3 changes the default flow method; the user never touched it.
        String thirdSha = "3333333333333333333333333333333333333333";
        Map<String, String> v3 = archiveFiles("v3");
        v3.put("config.properties", "flow.method=dis_fast\nnew.feature=on\n");
        FakeRemote remote3 = new FakeRemote(thirdSha, v3);
        remote3.comparison = new SourceArchiveUpdater.Comparison("ahead", 1, List.of("3333333 v3"));
        SoftwareUpdater.CheckResult check3 = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote3);
        assertEquals(1, check3.behindCount, check3.message);
        SoftwareUpdater.applyPreparedUpdate(install.toFile(),
            SoftwareUpdater.prepareUpdate(install.toFile(), check3, remote3));

        Properties config = UserConfigMerger.parse(Files.readString(install.resolve("config.properties")));
        assertEquals("dis_fast", config.getProperty("flow.method"));
    }

    @Test
    void extractRejectsPathsOutsideStaging() throws Exception {
        Path zip = temp.resolve("evil.zip");
        try (ZipOutputStream out = new ZipOutputStream(Files.newOutputStream(zip))) {
            out.putNextEntry(new ZipEntry("ripple-x/../../escaped.txt"));
            out.write("x".getBytes(StandardCharsets.UTF_8));
            out.closeEntry();
        }
        assertThrows(IOException.class,
            () -> SourceArchiveUpdater.extract(zip, temp.resolve("staging")));
        assertFalse(Files.exists(temp.resolve("escaped.txt")));
    }

    @Test
    void archiveWithoutRippleSourcesIsRejectedBeforeInstall() throws Exception {
        Path install = createInstall("bad-archive", null);
        Map<String, String> files = new TreeMap<>();
        files.put("README.md", "not ripple");
        FakeRemote remote = new FakeRemote(NEW_SHA, files);
        SoftwareUpdater.CheckResult check = SoftwareUpdater.performCheck(
            install.toFile(), Constants.GITHUB_REPO_URL, "main", remote);

        assertThrows(IOException.class,
            () -> SoftwareUpdater.prepareUpdate(install.toFile(), check, remote));
        assertEquals("v1", Files.readString(install.resolve("src/main/java/com/ripple/App.java")));
    }

    // ------------------------------------------------------------------
    // Parsing helpers
    // ------------------------------------------------------------------

    @Test
    void versionFileWithPlaceholdersIsUnknown() throws Exception {
        Path install = createInstall("placeholder", null);
        Files.writeString(install.resolve(SourceArchiveUpdater.VERSION_FILE),
            "commit=$Format:%H$\ndate=$Format:%cI$\n");
        assertEquals("", SourceArchiveUpdater.readInstalledVersion(install));
    }

    @Test
    void readsGitHeadWithoutGit() throws Exception {
        Path repo = temp.resolve("dotgit");
        Files.createDirectories(repo.resolve(".git/refs/heads"));
        Files.writeString(repo.resolve(".git/HEAD"), "ref: refs/heads/main\n");
        Files.writeString(repo.resolve(".git/packed-refs"),
            "# pack-refs with: peeled fully-peeled sorted\n" + OLD_SHA + " refs/heads/main\n");
        assertEquals(OLD_SHA, SourceArchiveUpdater.readGitHeadSha(repo));

        Files.writeString(repo.resolve(".git/refs/heads/main"), NEW_SHA + "\n");
        assertEquals(NEW_SHA, SourceArchiveUpdater.readGitHeadSha(repo));
    }

    @Test
    void parsesGitHubUrls() {
        assertArrayEquals(new String[] {"Le0nZim", "ripple"},
            SourceArchiveUpdater.parseGitHubSlug("https://github.com/Le0nZim/ripple.git"));
        assertArrayEquals(new String[] {"Le0nZim", "ripple"},
            SourceArchiveUpdater.parseGitHubSlug("https://github.com/Le0nZim/ripple"));
        assertArrayEquals(new String[] {"o", "r.js"},
            SourceArchiveUpdater.parseGitHubSlug("git@github.com:o/r.js.git"));
        assertNull(SourceArchiveUpdater.parseGitHubSlug("/tmp/remote.git"));
        assertNull(SourceArchiveUpdater.parseGitHubSlug(null));
    }

    @Test
    void parsesGitHubApiResponses() {
        SourceArchiveUpdater.RemoteCommit latest = SourceArchiveUpdater.parseLatestCommit(
            "{\"sha\":\"" + NEW_SHA + "\",\"commit\":{\"message\":\"Fix Windows setup\\n\\nDetails\","
                + "\"committer\":{\"date\":\"2026-11-30T12:00:00Z\"}}}");
        assertEquals(NEW_SHA, latest.sha);
        assertEquals("Fix Windows setup", latest.subject);
        assertEquals("2026-11-30T12:00:00Z", latest.date);

        SourceArchiveUpdater.Comparison cmp = SourceArchiveUpdater.parseComparison(
            "{\"status\":\"ahead\",\"ahead_by\":2,\"commits\":["
                + "{\"sha\":\"aaaaaaaaaa\",\"commit\":{\"message\":\"Older\"}},"
                + "{\"sha\":\"bbbbbbbbbb\",\"commit\":{\"message\":\"Newer\\nbody\"}}]}");
        assertEquals("ahead", cmp.status);
        assertEquals(2, cmp.aheadBy);
        assertEquals(List.of("bbbbbbb Newer", "aaaaaaa Older"), cmp.subjects);
    }

    @Test
    void configMergeWithoutBaseKeepsUserValues() throws Exception {
        String merged = UserConfigMerger.merge(null, "a=1\nrecent=x\n", "a=2\nb=3\n");
        Properties p = UserConfigMerger.parse(merged);
        assertEquals("1", p.getProperty("a"));
        assertEquals("3", p.getProperty("b"));
        assertEquals("x", p.getProperty("recent"));
    }

    @Test
    void configMergeKeepsWindowsPathsAndSortsKeys() throws Exception {
        Properties user = new Properties();
        user.setProperty("video.dir", "C:\\Users\\ari\\Videos (lab)");
        java.io.StringWriter w = new java.io.StringWriter();
        user.store(w, null);
        String merged = UserConfigMerger.merge(null, w.toString(), "z=1\nb=2\n");
        Properties p = UserConfigMerger.parse(merged);
        assertEquals("C:\\Users\\ari\\Videos (lab)", p.getProperty("video.dir"));
        List<String> keys = new ArrayList<>();
        for (String line : merged.split("\\R")) {
            if (!line.startsWith("#") && !line.isBlank()) {
                keys.add(line.substring(0, line.indexOf('=')));
            }
        }
        assertEquals(List.of("b", "video.dir", "z"), keys);
    }

    // ------------------------------------------------------------------
    // Fixtures
    // ------------------------------------------------------------------

    /** A minimal RIPPLE source tree at version v1, optionally stamped with a commit. */
    private Path createInstall(String name, String installedSha) throws IOException {
        Path root = temp.resolve(name);
        for (Map.Entry<String, String> e : archiveFiles("v1").entrySet()) {
            Path p = root.resolve(e.getKey());
            Files.createDirectories(p.getParent());
            Files.writeString(p, e.getValue());
        }
        Files.delete(root.resolve("src/main/java/com/ripple/Added.java"));
        if (installedSha != null) {
            SourceArchiveUpdater.writeVersionFile(root, installedSha, "2026-01-01T00:00:00Z");
        }
        return root;
    }

    private static Map<String, String> archiveFiles(String version) {
        Map<String, String> files = new TreeMap<>();
        files.put("pom.xml", "<project/>");
        files.put("quickstart.sh", "#!/bin/bash\n");
        files.put("quickstart.bat", "@echo off\r\n");
        files.put("scripts/apply_update.sh", "#!/bin/bash\n");
        files.put("src/main/java/com/ripple/App.java", version);
        files.put("src/main/java/com/ripple/Added.java", "new");
        files.put("config.properties", "flow.method=dis\nnew.feature=on\n");
        files.put(SourceArchiveUpdater.VERSION_FILE, "commit=$Format:%H$\ndate=$Format:%cI$\n");
        return files;
    }

    private static final class FakeRemote implements SourceArchiveUpdater.Remote {
        final String headSha;
        final Map<String, String> files;
        SourceArchiveUpdater.Comparison comparison;
        boolean offline;
        int downloads;

        FakeRemote(String headSha, Map<String, String> files) {
            this.headSha = headSha;
            this.files = files;
        }

        @Override
        public SourceArchiveUpdater.RemoteCommit latest(String branch) throws IOException {
            if (offline) {
                throw new IOException("connection refused");
            }
            return new SourceArchiveUpdater.RemoteCommit(headSha, "2026-11-30T12:00:00Z",
                "Release " + files.getOrDefault("src/main/java/com/ripple/App.java", "?"));
        }

        @Override
        public SourceArchiveUpdater.Comparison compare(String baseSha, String head) {
            return comparison;
        }

        @Override
        public void download(String sha, Path destination) throws IOException {
            downloads++;
            Files.createDirectories(destination.getParent());
            String top = "ripple-" + sha + "/";
            try (OutputStream os = Files.newOutputStream(destination);
                 ZipOutputStream out = new ZipOutputStream(os)) {
                out.putNextEntry(new ZipEntry(top));
                out.closeEntry();
                for (Map.Entry<String, String> e : files.entrySet()) {
                    out.putNextEntry(new ZipEntry(top + e.getKey()));
                    out.write(e.getValue().getBytes(StandardCharsets.UTF_8));
                    out.closeEntry();
                }
            }
        }
    }
}
