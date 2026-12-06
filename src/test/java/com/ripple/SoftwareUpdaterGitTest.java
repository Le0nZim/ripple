package com.ripple;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledOnOs;
import org.junit.jupiter.api.condition.OS;
import org.junit.jupiter.api.io.TempDir;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end git fixtures for the Update check, the git apply step and apply_update.sh.
 * Uses local bare remotes only — never the live GitHub repository.
 */
class SoftwareUpdaterGitTest {

    @TempDir
    Path temp;

    @Test
    void performCheckReportsDirtyTrackedFileAndIgnoresUntrackedVideo() throws Exception {
        RepoPair pair = createPair("dirty");
        Files.writeString(pair.clone.resolve("README.md"), "local edit\n");
        Files.writeString(pair.clone.resolve("experiment.tif"), "video-bytes");

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");

        assertEquals(SoftwareUpdater.Status.DIRTY, result.status, result.message);
        assertTrue(result.message.contains("README.md"), result.message);
        assertFalse(result.message.contains("experiment.tif"), result.message);
    }

    @Test
    void performCheckReportsUpToDateWhenCloneMatchesRemote() throws Exception {
        RepoPair pair = createPair("current");

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");

        assertEquals(SoftwareUpdater.Status.UP_TO_DATE, result.status, result.message);
        assertEquals(0, result.behindCount);
        assertFalse(result.currentSha.isBlank());
    }

    @Test
    void performCheckReportsAvailableWhenRemoteIsAhead() throws Exception {
        RepoPair pair = createPair("behind");
        commitOnRemote(pair, "second.txt", "new file from upstream\n", "Add second file");

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");

        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, result.status, result.message);
        assertEquals(1, result.behindCount);
        assertTrue(result.message.contains("1 new commit"), result.message);
        assertTrue(result.message.toLowerCase().contains("second")
            || result.recentLog.toLowerCase().contains("second"), result.message);
    }

    @Test
    void performCheckReportsManyRemoteCommits() throws Exception {
        RepoPair pair = createPair("many");
        for (int i = 1; i <= 12; i++) {
            commitOnRemote(pair, "f" + i + ".txt", "content " + i + "\n", "Commit number " + i);
        }

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");

        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, result.status, result.message);
        assertEquals(12, result.behindCount);
        assertTrue(result.message.contains("12 new commits"), result.message);
        assertTrue(result.message.contains("Commit number 12")
            || result.recentLog.contains("Commit number 12"), result.message);
        assertFalse(result.message.matches("(?s).*Commit number 1([^0-9].*)?"),
            "oldest of 12 commits should be truncated from the 10-line preview: " + result.message);
    }

    @Test
    void performCheckReportsDivergedHistory() throws Exception {
        RepoPair pair = createPair("diverged");
        commitOnRemote(pair, "upstream-only.txt", "from remote\n", "Remote commit");
        Files.writeString(pair.clone.resolve("local-only.txt"), "from clone\n");
        git(pair.clone, "add", "local-only.txt");
        git(pair.clone, "-c", "user.email=test@ripple.local", "-c", "user.name=Test",
            "commit", "-m", "Local commit");

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");

        assertEquals(SoftwareUpdater.Status.NOT_FAST_FORWARD, result.status, result.message);
    }

    @Test
    void performCheckFailsFetchWhenRemoteMissing() throws Exception {
        RepoPair pair = createPair("bad-remote");
        Path missing = temp.resolve("no-such-remote.git");

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), missing.toString(), "main");

        assertEquals(SoftwareUpdater.Status.ERROR, result.status, result.message);
        assertTrue(result.message.toLowerCase().contains("github")
            || result.message.toLowerCase().contains("fetch")
            || result.message.toLowerCase().contains("could not"), result.message);
    }

    @Test
    void performCheckIgnoresConfigRewrittenByRipple() throws Exception {
        RepoPair pair = createPair("config-dirty");
        commitOnRemote(pair, "feature.txt", "ship it\n", "Ship feature");
        Files.writeString(pair.clone.resolve("config.properties"),
            "flow.method=dis\nrecent.videos=/data/a.tif\n");

        SoftwareUpdater.CheckResult result = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");

        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, result.status, result.message);
        assertEquals(SoftwareUpdater.Source.GIT, result.source);
        assertEquals(40, result.targetSha.length(), result.targetSha);
    }

    @Test
    void applyGitUpdateFastForwardsAndLeavesUntrackedAlone() throws Exception {
        RepoPair pair = createPair("apply-ff");
        commitOnRemote(pair, "feature.txt", "ship it\n", "Ship feature");
        Files.writeString(pair.clone.resolve("user-video.tif"), "keep-me");

        SoftwareUpdater.CheckResult check = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");
        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, check.status, check.message);
        SoftwareUpdater.applyGitUpdate(pair.clone.toFile(), check.targetSha);

        assertEquals("ship it\n", Files.readString(pair.clone.resolve("feature.txt")));
        assertEquals("keep-me", Files.readString(pair.clone.resolve("user-video.tif")));
        assertEquals(check.targetSha, git(pair.clone, "rev-parse", "HEAD").output.trim());
    }

    @Test
    void applyGitUpdateKeepsUserSettingsAndTakesNewDefaults() throws Exception {
        RepoPair pair = createPair("apply-config");
        // Remote changes the default of "a", adds "c", and removes "old".
        commitOnRemote(pair, "config.properties", "a=10\nb=2\nc=3\n", "New defaults");
        // User changed "b" and RIPPLE added a session key.
        Files.writeString(pair.clone.resolve("config.properties"),
            "a=1\nb=5\nold=x\nrecent.videos=/data/v.tif\n");

        SoftwareUpdater.CheckResult check = SoftwareUpdater.performCheck(
            pair.clone.toFile(), pair.remote.toString(), "main");
        assertEquals(SoftwareUpdater.Status.UPDATE_AVAILABLE, check.status, check.message);
        SoftwareUpdater.applyGitUpdate(pair.clone.toFile(), check.targetSha);

        Properties merged = UserConfigMerger.parse(
            Files.readString(pair.clone.resolve("config.properties")));
        assertEquals("10", merged.getProperty("a"), "unchanged default follows upstream");
        assertEquals("5", merged.getProperty("b"), "user change is kept");
        assertEquals("3", merged.getProperty("c"), "new default is added");
        assertNull(merged.getProperty("old"), "removed default the user never changed is dropped");
        assertEquals("/data/v.tif", merged.getProperty("recent.videos"), "session key is kept");
        assertEquals(check.targetSha, git(pair.clone, "rev-parse", "HEAD").output.trim());
    }

    @Test
    void applyGitUpdateFailsOnDivergedHistoryAndRestoresConfig() throws Exception {
        RepoPair pair = createPair("apply-diverge");
        commitOnRemote(pair, "upstream-only.txt", "from remote\n", "Remote commit");
        String remoteSha = git(pair.clone, "ls-remote", pair.remote.toString(), "main")
            .output.split("\\s+")[0];
        git(pair.clone, "fetch", pair.remote.toString(), "main");
        Files.writeString(pair.clone.resolve("local-only.txt"), "from clone\n");
        git(pair.clone, "add", "local-only.txt");
        git(pair.clone, "-c", "user.email=test@ripple.local", "-c", "user.name=Test",
            "commit", "-m", "Local commit");
        Files.writeString(pair.clone.resolve("config.properties"), "a=99\n");

        assertThrows(IOException.class,
            () -> SoftwareUpdater.applyGitUpdate(pair.clone.toFile(), remoteSha));
        assertEquals("a=99\n", Files.readString(pair.clone.resolve("config.properties")));
        assertTrue(Files.exists(pair.clone.resolve("local-only.txt")));
        assertFalse(Files.exists(pair.clone.resolve("upstream-only.txt")));
    }

    @Test
    @EnabledOnOs({OS.LINUX, OS.MAC})
    void applyScriptWaitsForDeadPidThenProceeds() throws Exception {
        Path install = createScriptInstall("apply-pid");
        Process sleeper = new ProcessBuilder("sleep", "30").start();
        long pid = sleeper.pid();
        sleeper.destroyForcibly();
        sleeper.waitFor(5, TimeUnit.SECONDS);

        CommandResult ran = runApply(install, Long.toString(pid), "cpu");
        assertEquals(0, ran.exitCode, ran.output);
        assertTrue(ran.output.contains("RIPPLE exited"), ran.output);
    }

    @Test
    @EnabledOnOs({OS.LINUX, OS.MAC})
    void applyScriptTimesOutIfProcessNeverExits() throws Exception {
        Path install = createScriptInstall("apply-timeout");
        Process sleeper = new ProcessBuilder("sleep", "30").start();
        try {
            CommandResult ran = runApply(install, Long.toString(sleeper.pid()), "cpu",
                "RIPPLE_UPDATE_WAIT_SECONDS=1");
            assertNotEquals(0, ran.exitCode, ran.output);
            assertTrue(ran.output.toLowerCase().contains("timed out"), ran.output);
        } finally {
            sleeper.destroyForcibly();
        }
    }

    @Test
    @EnabledOnOs({OS.LINUX, OS.MAC})
    void applyScriptIgnoresTheModeArgumentOfOlderVersions() throws Exception {
        // RIPPLE versions with a GPU mode pass "cpu" or "gpu"; the app now passes nothing.
        for (String mode : List.of("gpu", "cpu", "not-a-mode", "")) {
            Path install = createScriptInstall("apply-mode-" + (mode.isEmpty() ? "none" : mode));
            CommandResult ran = runApply(install, "", mode);
            assertEquals(0, ran.exitCode, ran.output);
            assertFalse(ran.output.contains("Mode:"), ran.output);
        }
    }

    @Test
    @EnabledOnOs({OS.LINUX, OS.MAC})
    void applyScriptNeedsNoGit() throws Exception {
        // A ZIP install: no .git folder. The script must not require git.
        Path install = createScriptInstall("apply-zip");
        CommandResult ran = runApply(install, "", "");
        assertEquals(0, ran.exitCode, ran.output);
        assertTrue(ran.output.contains("Skipping relaunch"), ran.output);
    }

    private RepoPair createPair(String name) throws Exception {
        Path remote = temp.resolve(name + "-remote.git");
        Path clone = temp.resolve(name + "-clone");
        git(temp, "init", "--bare", "--initial-branch=main", remote.toString());

        Path seed = temp.resolve(name + "-seed");
        git(temp, "init", "--initial-branch=main", seed.toString());
        Files.writeString(seed.resolve("README.md"), "seed\n");
        Files.writeString(seed.resolve("config.properties"), "a=1\nb=2\nold=x\n");
        git(seed, "add", "README.md", "config.properties");
        git(seed, "-c", "user.email=test@ripple.local", "-c", "user.name=Test",
            "commit", "-m", "Initial commit");
        git(seed, "remote", "add", "origin", remote.toString());
        git(seed, "push", "-u", "origin", "main");

        // Keep LF line endings whatever the machine's git config says (Git for
        // Windows usually sets core.autocrlf=true), so file contents compare exactly.
        git(temp, "clone", "-c", "core.autocrlf=false", remote.toString(), clone.toString());
        return new RepoPair(remote, clone);
    }

    private Path createScriptInstall(String name) throws Exception {
        Path install = temp.resolve(name);
        Path scripts = install.resolve("scripts");
        Files.createDirectories(scripts);
        Files.copy(locateApplyScript(), scripts.resolve("apply_update.sh"),
            StandardCopyOption.REPLACE_EXISTING);
        return install;
    }

    private Path locateApplyScript() {
        Path fromModule = Path.of("scripts/apply_update.sh").toAbsolutePath();
        if (Files.exists(fromModule)) {
            return fromModule;
        }
        Path fromWorkspace = Path.of("ripple_fixes/scripts/apply_update.sh").toAbsolutePath();
        if (Files.exists(fromWorkspace)) {
            return fromWorkspace;
        }
        throw new IllegalStateException("Cannot find apply_update.sh");
    }

    private void commitOnRemote(RepoPair pair, String filename, String content, String message)
            throws Exception {
        Path work = temp.resolve(pair.clone.getFileName() + "-upstream-work");
        if (Files.exists(work)) {
            deleteRecursive(work);
        }
        git(temp, "clone", pair.remote.toString(), work.toString());
        Files.writeString(work.resolve(filename), content);
        git(work, "add", filename);
        git(work, "-c", "user.email=test@ripple.local", "-c", "user.name=Test",
            "commit", "-m", message);
        git(work, "push", "origin", "HEAD:main");
    }

    private CommandResult runApply(Path install, String pid, String mode, String... extraEnv)
            throws Exception {
        List<String> command = List.of(
            "bash", install.resolve("scripts/apply_update.sh").toString(), pid, mode);
        ProcessBuilder pb = new ProcessBuilder(command);
        pb.directory(install.toFile());
        pb.redirectErrorStream(true);
        pb.environment().put("RIPPLE_UPDATE_SKIP_QUICKSTART", "1");
        pb.environment().put("RIPPLE_UPDATE_SKIP_RELAUNCH", "1");
        pb.environment().put("RIPPLE_UPDATE_WAIT_SECONDS", "8");
        for (String entry : extraEnv) {
            int eq = entry.indexOf('=');
            pb.environment().put(entry.substring(0, eq), entry.substring(eq + 1));
        }
        return waitFor(pb, 30);
    }

    private static CommandResult git(Path workDir, String... args) throws Exception {
        List<String> command = new ArrayList<>();
        command.add("git");
        command.addAll(List.of(args));
        ProcessBuilder pb = new ProcessBuilder(command);
        pb.directory(workDir.toFile());
        pb.redirectErrorStream(true);
        pb.environment().put("GIT_AUTHOR_NAME", "Test");
        pb.environment().put("GIT_AUTHOR_EMAIL", "test@ripple.local");
        pb.environment().put("GIT_COMMITTER_NAME", "Test");
        pb.environment().put("GIT_COMMITTER_EMAIL", "test@ripple.local");
        CommandResult result = waitFor(pb, 20);
        if (result.exitCode != 0) {
            throw new IllegalStateException("git " + String.join(" ", args)
                + " failed (" + result.exitCode + "): " + result.output);
        }
        return result;
    }

    private static CommandResult waitFor(ProcessBuilder pb, int timeoutSec) throws Exception {
        Process process = pb.start();
        String output;
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
            output = reader.lines().collect(Collectors.joining("\n"));
        }
        if (!process.waitFor(timeoutSec, TimeUnit.SECONDS)) {
            process.destroyForcibly();
            throw new IllegalStateException("Timed out: " + pb.command() + "\n" + output);
        }
        return new CommandResult(process.exitValue(), output);
    }

    private static void deleteRecursive(Path root) throws IOException {
        if (!Files.exists(root)) {
            return;
        }
        try (java.util.stream.Stream<Path> paths = Files.walk(root)) {
            paths.sorted((a, b) -> b.compareTo(a))
                .forEach(path -> {
                    try {
                        // git makes its object files read-only, and Windows will not
                        // delete a read-only file.
                        path.toFile().setWritable(true);
                        Files.deleteIfExists(path);
                    } catch (IOException e) {
                        throw new RuntimeException(e);
                    }
                });
        }
    }

    private static final class RepoPair {
        final Path remote;
        final Path clone;

        RepoPair(Path remote, Path clone) {
            this.remote = remote;
            this.clone = clone;
        }
    }

    private static final class CommandResult {
        final int exitCode;
        final String output;

        CommandResult(int exitCode, String output) {
            this.exitCode = exitCode;
            this.output = output == null ? "" : output;
        }
    }
}
