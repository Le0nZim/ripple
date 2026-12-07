package com.ripple;

import javax.swing.BorderFactory;
import javax.swing.JDialog;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JProgressBar;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import javax.swing.WindowConstants;
import java.awt.BorderLayout;
import java.awt.Component;
import java.awt.Dialog;
import java.awt.Dimension;
import java.awt.Window;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

/**
 * Checks the official GitHub repository for software changes and updates the
 * install in place when the user confirms.
 *
 * <p>Two kinds of install are supported:
 * <ul>
 *   <li>{@link Source#GIT}: a git clone with git on the PATH. The update is a
 *       fast-forward merge.</li>
 *   <li>{@link Source#ARCHIVE}: a source folder from GitHub's "Download ZIP"
 *       (or a clone on a computer without git). The update downloads the
 *       newest source ZIP from GitHub and copies it over the install.</li>
 * </ul>
 * In both cases the app replaces the source files itself, then starts
 * {@code scripts/apply_update.(sh|bat)}, which waits for RIPPLE to exit,
 * rebuilds with quickstart and reopens RIPPLE.
 *
 * <p>{@code config.properties} is tracked in git but RIPPLE rewrites it at
 * runtime, so it never blocks an update; {@link UserConfigMerger} keeps the
 * user's settings across updates.
 */
public final class SoftwareUpdater {

    private static final int GIT_TIMEOUT_SECONDS = 90;
    private static final int LOG_LINE_LIMIT = 10;
    private static final String APPLY_SCRIPT_UNIX = "scripts/apply_update.sh";
    private static final String APPLY_SCRIPT_WINDOWS = "scripts/apply_update.bat";
    private static final String UPDATE_LOG_PATH = "tools/ripple-update.log";

    static final String CONFIG_PATH = "config.properties";
    /** Tracked files that RIPPLE rewrites itself. Changes to them never block an update. */
    static final Set<String> USER_DATA_PATHS = Set.of(CONFIG_PATH, SourceArchiveUpdater.VERSION_FILE);

    public enum Status {
        UP_TO_DATE,
        UPDATE_AVAILABLE,
        DIRTY,
        /** The install cannot be updated in place (packaged app, unknown folder). */
        NOT_A_CLONE,
        NOT_FAST_FORWARD,
        ERROR
    }

    /** How the update is delivered. */
    public enum Source {
        GIT,
        ARCHIVE
    }

    public static final class CheckResult {
        public final Status status;
        public final String message;
        /** Commits the install is behind GitHub; -1 when unknown (ZIP without version info). */
        public final int behindCount;
        public final String currentSha;
        public final String recentLog;
        public final Source source;
        /** Full SHA of the commit to install (set when an update is available). */
        public final String targetSha;
        /** Commit date of {@link #targetSha} (ISO-8601, ZIP installs only). */
        public final String targetDate;

        CheckResult(Status status, String message, int behindCount, String currentSha, String recentLog) {
            this(status, message, behindCount, currentSha, recentLog, Source.GIT, "", "");
        }

        CheckResult(Status status, String message, int behindCount, String currentSha, String recentLog,
                    Source source, String targetSha, String targetDate) {
            this.status = status;
            this.message = message;
            this.behindCount = behindCount;
            this.currentSha = currentSha == null ? "" : currentSha;
            this.recentLog = recentLog == null ? "" : recentLog;
            this.source = source == null ? Source.GIT : source;
            this.targetSha = targetSha == null ? "" : targetSha;
            this.targetDate = targetDate == null ? "" : targetDate;
        }

        CheckResult withTarget(Source newSource, String sha, String date) {
            return new CheckResult(status, message, behindCount, currentSha, recentLog, newSource, sha, date);
        }

        CheckResult withSource(Source newSource) {
            return new CheckResult(status, message, behindCount, currentSha, recentLog,
                newSource, targetSha, targetDate);
        }

        static CheckResult upToDate(String sha) {
            String suffix = (sha == null || sha.isBlank()) ? "" : " (commit " + sha + ")";
            return new CheckResult(
                Status.UP_TO_DATE,
                "You are already on the latest version from GitHub" + suffix + ".",
                0, sha, "");
        }

        static CheckResult available(int behindCount, String sha, String recentLog) {
            return new CheckResult(
                Status.UPDATE_AVAILABLE,
                formatUpdateMessage(behindCount, parseLogLines(recentLog, LOG_LINE_LIMIT)),
                behindCount, sha, recentLog);
        }

        static CheckResult dirty(String changedFiles) {
            String details = (changedFiles == null || changedFiles.isBlank())
                ? ""
                : "\n\nChanged files:\n" + changedFiles;
            return new CheckResult(
                Status.DIRTY,
                "RIPPLE has local source changes, so the update was cancelled "
                    + "to avoid overwriting them." + details,
                0, "", "");
        }

        static CheckResult notAClone() {
            return new CheckResult(
                Status.NOT_A_CLONE,
                "This copy of RIPPLE was installed as a packaged app, so it cannot update "
                    + "itself.\n\n"
                    + "Download the latest version from GitHub instead:\n"
                    + "  " + Constants.GITHUB_REPO_URL.replaceAll("\\.git$", "") + "\n\n"
                    + "Then run quickstart (quickstart.bat on Windows, quickstart.sh on macOS/Linux).",
                0, "", "");
        }

        /** ZIP install whose version is unknown (downloaded before version stamping existed). */
        static CheckResult archiveUnknownVersion(SourceArchiveUpdater.RemoteCommit latest) {
            StringBuilder sb = new StringBuilder();
            sb.append("RIPPLE cannot tell which version this copy is, because it was downloaded ")
                .append("as a ZIP file without version information.\n\n")
                .append("Latest version on GitHub: ").append(abbrev(latest.sha));
            if (!latest.date.isBlank()) {
                sb.append(" (").append(latest.date, 0, Math.min(10, latest.date.length())).append(')');
            }
            if (!latest.subject.isBlank()) {
                sb.append("\n  ").append(latest.subject);
            }
            sb.append("\n\nInstalling it replaces RIPPLE's program files. Your videos, annotations ")
                .append("and settings are kept.");
            return new CheckResult(Status.UPDATE_AVAILABLE, sb.toString(), -1, "", "",
                Source.ARCHIVE, latest.sha, latest.date);
        }

        static CheckResult notFastForward() {
            return new CheckResult(
                Status.NOT_FAST_FORWARD,
                "Your local repository has diverged from GitHub, so a safe "
                    + "fast-forward update is not possible.\n\n"
                    + "Re-clone the repository, or resolve the git history manually.",
                0, "", "");
        }

        static CheckResult error(String message) {
            return new CheckResult(
                Status.ERROR,
                message == null || message.isBlank()
                    ? "Could not check for updates."
                    : message,
                0, "", "");
        }
    }

    private SoftwareUpdater() {
    }

    /**
     * Check GitHub for updates and prompt the user. If they confirm, run
     * {@code prepareShutdown}, spawn the apply script, and exit the JVM.
     *
     * @param parent          dialog parent
     * @param prepareShutdown cleanup to run after the user confirms apply
     * @param onFinished      called if the user does not apply (cancel / up to date / error)
     */
    public static void checkForUpdates(Component parent, Runnable prepareShutdown, Runnable onFinished) {
        Window owner = parent == null ? null : SwingUtilities.getWindowAncestor(parent);
        if (owner == null && parent instanceof Window) {
            owner = (Window) parent;
        }
        JDialog progress = createProgressDialog(owner, "Checking GitHub for updates...");

        SwingWorker<CheckResult, Void> worker = new SwingWorker<>() {
            @Override
            protected CheckResult doInBackground() {
                return performCheck(resolveRepoRoot());
            }

            @Override
            protected void done() {
                progress.dispose();
                CheckResult result;
                try {
                    result = get();
                } catch (Exception e) {
                    result = CheckResult.error(rootCauseMessage(e));
                }
                handleResult(parent, result, prepareShutdown, onFinished);
            }
        };
        worker.execute();
        progress.setLocationRelativeTo(parent);
        progress.setVisible(true);
    }

    static CheckResult performCheck(File repoRoot) {
        return performCheck(repoRoot, Constants.GITHUB_REPO_URL, Constants.GITHUB_DEFAULT_BRANCH);
    }

    static CheckResult performCheck(File repoRoot, String repoUrl, String branch) {
        String remoteUrl = (repoUrl == null || repoUrl.isBlank()) ? Constants.GITHUB_REPO_URL : repoUrl;
        return performCheck(repoRoot, remoteUrl, branch, SourceArchiveUpdater.forGitHub(remoteUrl));
    }

    /**
     * @param archiveRemote source of ZIP archives for installs that are not git
     *                      clones (or have no git); null disables that path
     */
    static CheckResult performCheck(File repoRoot, String repoUrl, String branch,
                                    SourceArchiveUpdater.Remote archiveRemote) {
        if (repoRoot == null || !repoRoot.isDirectory()) {
            return CheckResult.error("Could not find the RIPPLE install directory.");
        }
        String remote = (repoUrl == null || repoUrl.isBlank())
            ? Constants.GITHUB_REPO_URL : repoUrl;
        String ref = (branch == null || branch.isBlank())
            ? Constants.GITHUB_DEFAULT_BRANCH : branch;

        if (isGitCheckout(repoRoot) && isGitOnPath()) {
            return performGitCheck(repoRoot, remote, ref);
        }
        if (!SourceArchiveUpdater.looksLikeSourceTree(repoRoot.toPath())) {
            return CheckResult.notAClone();
        }
        if (archiveRemote == null) {
            return CheckResult.error(
                "Git was not found on your PATH, and the update source is not on GitHub.");
        }
        return performArchiveCheck(repoRoot, ref, archiveRemote);
    }

    private static CheckResult performGitCheck(File repoRoot, String remote, String ref) {
        try {
            CommandResult status = runGit(repoRoot, 15,
                "status", "--porcelain", "--untracked-files=no");
            if (status.exitCode != 0) {
                return CheckResult.error(firstNonBlank(status.output,
                    "Could not read the local git status."));
            }
            if (isDirtyWorkingTree(status.output)) {
                return CheckResult.dirty(summarizeDirtyFiles(status.output));
            }

            CommandResult fetch = runGit(repoRoot, GIT_TIMEOUT_SECONDS,
                "fetch", remote, ref);
            if (fetch.exitCode != 0) {
                return CheckResult.error(
                    "Could not reach GitHub. Check your network connection.\n\n"
                        + firstNonBlank(fetch.output, "git fetch failed."));
            }

            String currentSha = shortSha(runGit(repoRoot, 15, "rev-parse", "--short", "HEAD").output);
            String targetSha = shortSha(runGit(repoRoot, 15, "rev-parse", "FETCH_HEAD").output);
            CommandResult behindResult = runGit(repoRoot, 15,
                "rev-list", "--count", "HEAD..FETCH_HEAD");
            CommandResult logResult = runGit(repoRoot, 15,
                "log", "--oneline", "-" + LOG_LINE_LIMIT, "HEAD..FETCH_HEAD");
            boolean ancestor = isAncestor(repoRoot);

            return fromGitState(status.output, behindResult.output, logResult.output,
                ancestor, currentSha).withTarget(Source.GIT, targetSha, "");
        } catch (IOException e) {
            return CheckResult.error(e.getMessage());
        }
    }

    static CheckResult performArchiveCheck(File repoRoot, String branch,
                                           SourceArchiveUpdater.Remote archiveRemote) {
        SourceArchiveUpdater.RemoteCommit latest;
        try {
            latest = archiveRemote.latest(branch);
        } catch (IOException e) {
            return CheckResult.error("Could not reach GitHub. Check your network connection.\n\n"
                + firstNonBlank(e.getMessage(), "The request failed."));
        }
        if (!SourceArchiveUpdater.isFullSha(latest.sha)) {
            return CheckResult.error("GitHub did not report the latest RIPPLE version.");
        }

        String installed = SourceArchiveUpdater.readInstalledVersion(repoRoot.toPath());
        if (installed.isEmpty()) {
            return CheckResult.archiveUnknownVersion(latest);
        }
        if (installed.equalsIgnoreCase(latest.sha)) {
            return CheckResult.upToDate(abbrev(installed)).withSource(Source.ARCHIVE);
        }

        SourceArchiveUpdater.Comparison comparison;
        try {
            comparison = archiveRemote.compare(installed, latest.sha);
        } catch (IOException e) {
            return CheckResult.error("Could not compare versions with GitHub.\n\n"
                + firstNonBlank(e.getMessage(), "The request failed."));
        }
        if (comparison == null) {
            return CheckResult.archiveUnknownVersion(latest);
        }
        if ("identical".equals(comparison.status) || "behind".equals(comparison.status)
                || comparison.aheadBy <= 0) {
            return CheckResult.upToDate(abbrev(installed)).withSource(Source.ARCHIVE);
        }
        String log = String.join("\n", comparison.subjects);
        return CheckResult.available(comparison.aheadBy, abbrev(installed), log)
            .withTarget(Source.ARCHIVE, latest.sha, latest.date);
    }

    /**
     * Build a check result from already-captured git output. Used by unit tests
     * so they do not need a live GitHub connection.
     */
    static CheckResult fromGitState(String porcelain, String behindCountText, String logText,
                                    boolean headIsAncestorOfRemote, String currentSha) {
        if (isDirtyWorkingTree(porcelain)) {
            return CheckResult.dirty(summarizeDirtyFiles(porcelain));
        }
        int behind = parseBehindCount(behindCountText);
        if (behind < 0) {
            return CheckResult.error("Could not determine how far this install is behind GitHub.");
        }
        if (behind == 0) {
            return CheckResult.upToDate(currentSha);
        }
        if (!headIsAncestorOfRemote) {
            return CheckResult.notFastForward();
        }
        return CheckResult.available(behind, currentSha, logText);
    }

    /**
     * True when porcelain status contains tracked-file changes.
     * Untracked ({@code ??}) and ignored ({@code !!}) entries do not count, so
     * user videos and annotation files in the repo folder do not block updates.
     */
    static boolean isDirtyWorkingTree(String porcelain) {
        if (porcelain == null || porcelain.isBlank()) {
            return false;
        }
        for (String line : porcelain.split("\\R")) {
            if (line.isBlank()) {
                continue;
            }
            if (line.startsWith("??") || line.startsWith("!!")) {
                continue;
            }
            if (isUserDataPath(porcelainPath(line))) {
                continue;
            }
            return true;
        }
        return false;
    }

    /** Path from a {@code git status --porcelain} line ("XY path" or "XY old -> new"). */
    static String porcelainPath(String line) {
        String path = line.length() >= 3 ? line.substring(3).trim() : line.trim();
        int arrow = path.indexOf(" -> ");
        if (arrow >= 0) {
            path = path.substring(arrow + 4).trim();
        }
        if (path.length() >= 2 && path.startsWith("\"") && path.endsWith("\"")) {
            path = path.substring(1, path.length() - 1);
        }
        return path.replace('\\', '/');
    }

    static boolean isUserDataPath(String path) {
        return path != null && USER_DATA_PATHS.contains(path);
    }

    static int parseBehindCount(String text) {
        if (text == null) {
            return -1;
        }
        String first = text.trim();
        if (first.isEmpty()) {
            return -1;
        }
        int newline = indexOfNewline(first);
        if (newline >= 0) {
            first = first.substring(0, newline).trim();
        }
        try {
            int count = Integer.parseInt(first);
            return count < 0 ? -1 : count;
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    static List<String> parseLogLines(String logText, int maxLines) {
        List<String> lines = new ArrayList<>();
        if (logText == null || logText.isBlank() || maxLines <= 0) {
            return lines;
        }
        for (String line : logText.split("\\R")) {
            if (line.isBlank()) {
                continue;
            }
            lines.add(line);
            if (lines.size() >= maxLines) {
                break;
            }
        }
        return lines;
    }

    static String formatUpdateMessage(int behindCount, List<String> logLines) {
        StringBuilder sb = new StringBuilder();
        sb.append("A newer version is available on GitHub.\n\n");
        sb.append(behindCount).append(" new commit");
        if (behindCount != 1) {
            sb.append('s');
        }
        sb.append(":\n");
        if (logLines != null && behindCount > logLines.size() && !logLines.isEmpty()) {
            sb.append("  (newest ").append(logLines.size()).append(" shown)\n");
        }
        if (logLines != null) {
            for (String line : logLines) {
                sb.append("  ").append(line).append('\n');
            }
        }
        return sb.toString().stripTrailing();
    }

    static String summarizeDirtyFiles(String porcelain) {
        List<String> files = new ArrayList<>();
        if (porcelain == null) {
            return "";
        }
        for (String line : porcelain.split("\\R")) {
            if (line.isBlank() || line.startsWith("??") || line.startsWith("!!")) {
                continue;
            }
            if (isUserDataPath(porcelainPath(line))) {
                continue;
            }
            String path = line.length() >= 3 ? line.substring(3).trim() : line.trim();
            if (!path.isEmpty()) {
                files.add(path);
            }
            if (files.size() >= 8) {
                files.add("...");
                break;
            }
        }
        return String.join("\n", files);
    }

    static boolean isWindows() {
        String os = System.getProperty("os.name", "");
        return os.toLowerCase(Locale.ROOT).startsWith("win");
    }

    /**
     * The RIPPLE folder: found from the running JAR (target/ripple.jar), so the
     * update works no matter which folder RIPPLE was started from. Falls back to
     * the working directory.
     */
    static File resolveRepoRoot() {
        try {
            URL location = SoftwareUpdater.class.getProtectionDomain().getCodeSource().getLocation();
            File candidate = new File(location.toURI()).getAbsoluteFile();
            if (candidate.isFile()) {
                candidate = candidate.getParentFile();
            }
            for (int i = 0; i < 3 && candidate != null; i++) {
                if (SourceArchiveUpdater.looksLikeSourceTree(candidate.toPath())) {
                    return candidate;
                }
                candidate = candidate.getParentFile();
            }
        } catch (Exception ignored) {
            // fall back to the working directory
        }
        return new File(System.getProperty("user.dir")).getAbsoluteFile();
    }

    // ------------------------------------------------------------------
    // Applying an update
    // ------------------------------------------------------------------

    /** Work done before RIPPLE shuts down (download + extract for ZIP installs). */
    static final class PreparedUpdate {
        final Source source;
        final String targetSha;
        final String targetDate;
        final Path sourceRoot;

        PreparedUpdate(Source source, String targetSha, String targetDate, Path sourceRoot) {
            this.source = source;
            this.targetSha = targetSha;
            this.targetDate = targetDate;
            this.sourceRoot = sourceRoot;
        }
    }

    static PreparedUpdate prepareUpdate(File repoRoot, CheckResult result,
                                        SourceArchiveUpdater.Remote archiveRemote) throws IOException {
        if (!SourceArchiveUpdater.isFullSha(result.targetSha)) {
            throw new IOException("The update check did not report which version to install.");
        }
        if (result.source == Source.GIT) {
            return new PreparedUpdate(Source.GIT, result.targetSha, "", null);
        }
        if (archiveRemote == null) {
            throw new IOException("No download source is configured for this install.");
        }
        Path root = repoRoot.toPath();
        Path updateDir = root.resolve(SourceArchiveUpdater.UPDATE_DIR);
        Path zip = updateDir.resolve("ripple-" + result.targetSha + ".zip");
        archiveRemote.download(result.targetSha, zip);
        Path sourceRoot = SourceArchiveUpdater.extract(zip, updateDir.resolve("staging"));
        SourceArchiveUpdater.validateSourceTree(sourceRoot);
        return new PreparedUpdate(Source.ARCHIVE, result.targetSha, result.targetDate, sourceRoot);
    }

    /** Replace the source files. Runs after RIPPLE has saved its state and stopped its server. */
    static void applyPreparedUpdate(File repoRoot, PreparedUpdate prepared) throws IOException {
        if (prepared.source == Source.GIT) {
            applyGitUpdate(repoRoot, prepared.targetSha);
            return;
        }
        Path root = repoRoot.toPath();
        SourceArchiveUpdater.install(prepared.sourceRoot, root, prepared.targetSha, prepared.targetDate);
        try {
            SourceArchiveUpdater.deleteRecursively(root.resolve(SourceArchiveUpdater.UPDATE_DIR)
                .resolve("staging"));
            Files.deleteIfExists(root.resolve(SourceArchiveUpdater.UPDATE_DIR)
                .resolve("ripple-" + prepared.targetSha + ".zip"));
        } catch (IOException ignored) {
            // leftover scratch files are harmless
        }
    }

    /**
     * Fast-forward a git clone to {@code targetSha}. Files that RIPPLE rewrites
     * itself (config.properties) are set aside so they cannot block the merge,
     * then merged back so the user keeps their settings.
     */
    static void applyGitUpdate(File repoRoot, String targetSha) throws IOException {
        Map<String, String> savedUserText = new LinkedHashMap<>();
        Map<String, String> baseText = new LinkedHashMap<>();
        for (String path : USER_DATA_PATHS) {
            CommandResult status = runGit(repoRoot, 15, "status", "--porcelain", "--", path);
            if (status.exitCode != 0 || status.output.isBlank()) {
                continue;  // untracked-and-absent or unchanged
            }
            File file = new File(repoRoot, path);
            String current = file.isFile()
                ? Files.readString(file.toPath(), StandardCharsets.ISO_8859_1) : null;
            CommandResult base = runGit(repoRoot, 15, "show", "HEAD:" + path);
            CommandResult restore = runGit(repoRoot, 15, "checkout", "HEAD", "--", path);
            if (restore.exitCode != 0) {
                throw new IOException("Could not set aside " + path + ": " + restore.output);
            }
            if (current != null) {
                savedUserText.put(path, current);
                baseText.put(path, base.exitCode == 0 ? base.output : null);
            }
        }

        // Whatever stops the update from here on (git fails or hangs, the settings
        // cannot be merged), the user's own files are put back.
        boolean complete = false;
        try {
            CommandResult merge = runGit(repoRoot, GIT_TIMEOUT_SECONDS, "merge", "--ff-only", targetSha);
            if (merge.exitCode != 0) {
                throw new IOException("Git could not fast-forward to the new version:\n"
                    + firstNonBlank(merge.output, "git merge --ff-only failed."));
            }

            String userConfig = savedUserText.get(CONFIG_PATH);
            if (userConfig != null) {
                Path configPath = new File(repoRoot, CONFIG_PATH).toPath();
                String upstream = Files.isRegularFile(configPath)
                    ? Files.readString(configPath, StandardCharsets.ISO_8859_1) : "";
                String merged = UserConfigMerger.merge(baseText.get(CONFIG_PATH), userConfig, upstream);
                Files.writeString(configPath, merged, StandardCharsets.ISO_8859_1);
            }
            complete = true;
        } finally {
            if (!complete) {
                for (Map.Entry<String, String> saved : savedUserText.entrySet()) {
                    try {
                        Files.writeString(new File(repoRoot, saved.getKey()).toPath(), saved.getValue(),
                            StandardCharsets.ISO_8859_1);
                    } catch (IOException | RuntimeException ignored) {
                        // The first failure is the one to report.
                    }
                }
            }
        }
    }

    /**
     * Start the second stage: wait for this JVM to exit, rebuild, reopen.
     * Arguments: PID and install mode. Keep this interface stable, because the
     * running (older) RIPPLE starts the newly installed copy of the script.
     */
    static void spawnApplyScript(File repoRoot) throws IOException {
        boolean windows = isWindows();
        File script = new File(repoRoot, windows ? APPLY_SCRIPT_WINDOWS : APPLY_SCRIPT_UNIX);
        if (!script.isFile()) {
            throw new IOException("Update script not found: " + script.getAbsolutePath());
        }
        long pid = ProcessHandle.current().pid();
        File logFile = new File(repoRoot, UPDATE_LOG_PATH);
        File logDir = logFile.getParentFile();
        if (logDir != null) {
            logDir.mkdirs();
        }

        ProcessBuilder pb;
        if (windows) {
            // The script is named relative to the RIPPLE folder, which is the working
            // directory below: a folder such as C:\R&D\ripple would split the command at "&".
            pb = new ProcessBuilder(
                "cmd.exe", "/c", "start", "RIPPLE Update",
                APPLY_SCRIPT_WINDOWS.replace('/', '\\'), Long.toString(pid));
        } else {
            pb = new ProcessBuilder(
                "bash", "-c",
                "nohup bash \"$0\" \"$1\" >> \"$2\" 2>&1 < /dev/null &",
                script.getAbsolutePath(), Long.toString(pid), logFile.getAbsolutePath());
        }
        pb.directory(repoRoot);
        pb.start();
        try {
            Thread.sleep(400);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static void handleResult(Component parent, CheckResult result,
                                     Runnable prepareShutdown, Runnable onFinished) {
        if (result == null) {
            finish(onFinished);
            return;
        }
        switch (result.status) {
            case UP_TO_DATE -> {
                JOptionPane.showMessageDialog(parent, result.message,
                    "RIPPLE Update", JOptionPane.INFORMATION_MESSAGE);
                finish(onFinished);
            }
            case UPDATE_AVAILABLE -> promptApply(parent, result, prepareShutdown, onFinished);
            case DIRTY, NOT_A_CLONE, NOT_FAST_FORWARD -> {
                JOptionPane.showMessageDialog(parent, wrapMessage(result.message),
                    "RIPPLE Update", JOptionPane.WARNING_MESSAGE);
                finish(onFinished);
            }
            case ERROR -> {
                JOptionPane.showMessageDialog(parent, wrapMessage(result.message),
                    "RIPPLE Update", JOptionPane.ERROR_MESSAGE);
                finish(onFinished);
            }
        }
    }

    private static void promptApply(Component parent, CheckResult result,
                                    Runnable prepareShutdown, Runnable onFinished) {
        String confirmText = result.message
            + "\n\nUpdate now? RIPPLE will close, install the update, rebuild, and reopen.";
        int choice = JOptionPane.showConfirmDialog(
            parent, wrapMessage(confirmText), "Update Available",
            JOptionPane.YES_NO_OPTION, JOptionPane.QUESTION_MESSAGE);
        if (choice != JOptionPane.YES_OPTION) {
            finish(onFinished);
            return;
        }

        int warn = JOptionPane.showConfirmDialog(
            parent,
            "RIPPLE will close to apply the update.\n\nAny unsaved annotations will be lost.",
            "Confirm Update",
            JOptionPane.YES_NO_OPTION, JOptionPane.WARNING_MESSAGE);
        if (warn != JOptionPane.YES_OPTION) {
            finish(onFinished);
            return;
        }

        Window owner = parent == null ? null : SwingUtilities.getWindowAncestor(parent);
        if (owner == null && parent instanceof Window) {
            owner = (Window) parent;
        }
        File repoRoot = resolveRepoRoot();
        SourceArchiveUpdater.Remote remote = SourceArchiveUpdater.forGitHub(Constants.GITHUB_REPO_URL);

        // Step 1: download while RIPPLE is still open, so a failure leaves it usable.
        PreparedUpdate prepared;
        try {
            prepared = runWithProgress(owner,
                result.source == Source.ARCHIVE ? "Downloading RIPPLE from GitHub..." : "Preparing update...",
                () -> prepareUpdate(repoRoot, result, remote));
        } catch (Exception e) {
            JOptionPane.showMessageDialog(parent,
                wrapMessage("Could not download the update. RIPPLE was not changed.\n\n"
                    + rootCauseMessage(e)),
                "RIPPLE Update", JOptionPane.ERROR_MESSAGE);
            finish(onFinished);
            return;
        }

        // Step 2: let RIPPLE save its settings and stop the tracking server.
        if (prepareShutdown != null) {
            try {
                prepareShutdown.run();
            } catch (RuntimeException e) {
                System.err.println("Update: shutdown step failed: " + e.getMessage());
            }
        }

        // Step 3: replace the source files, then hand over to the rebuild script.
        try {
            runWithProgress(null, "Installing update...", () -> {
                applyPreparedUpdate(repoRoot, prepared);
                return null;
            });
            JOptionPane.showMessageDialog(null, wrapMessage(rebuildNotice()),
                "RIPPLE Update", JOptionPane.INFORMATION_MESSAGE);
            spawnApplyScript(repoRoot);
        } catch (Exception e) {
            JOptionPane.showMessageDialog(null,
                wrapMessage("The update could not be completed:\n\n" + rootCauseMessage(e)
                    + "\n\nRIPPLE will now close. Run quickstart again "
                    + "(quickstart.bat on Windows, quickstart.sh on macOS/Linux) to rebuild, "
                    + "or download RIPPLE again from GitHub."),
                "RIPPLE Update", JOptionPane.ERROR_MESSAGE);
            System.exit(1);
        }
        System.exit(0);
    }

    private static String rebuildNotice() {
        String base = "The new version is installed. RIPPLE will now close, rebuild, and reopen "
            + "by itself. The rebuild usually takes 1 to 5 minutes.";
        if (isWindows()) {
            return base + "\n\nA console window shows the progress. Leave it open until RIPPLE reopens. "
                + "If RIPPLE does not reopen, run quickstart.bat in the RIPPLE folder.";
        }
        return base + "\n\nProgress is written to " + UPDATE_LOG_PATH
            + " in the RIPPLE folder. If RIPPLE does not reopen, run quickstart.sh there.";
    }

    private static void finish(Runnable onFinished) {
        if (onFinished != null) {
            onFinished.run();
        }
    }

    private interface BackgroundTask<T> {
        T run() throws Exception;
    }

    /**
     * Run {@code task} off the event thread behind a modal progress dialog and
     * return its result. Must be called on the event dispatch thread.
     */
    private static <T> T runWithProgress(Window owner, String label, BackgroundTask<T> task)
            throws Exception {
        JDialog dialog = createProgressDialog(owner, label);
        SwingWorker<T, Void> worker = new SwingWorker<>() {
            @Override
            protected T doInBackground() throws Exception {
                return task.run();
            }

            @Override
            protected void done() {
                dialog.dispose();
            }
        };
        worker.execute();
        dialog.setLocationRelativeTo(owner);
        dialog.setVisible(true);  // blocks until done() disposes the dialog
        try {
            return worker.get();
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof Exception) {
                throw (Exception) cause;
            }
            throw e;
        }
    }

    private static JDialog createProgressDialog(Window owner, String label) {
        JDialog dialog = new JDialog(owner, "RIPPLE Update", Dialog.ModalityType.APPLICATION_MODAL);
        dialog.setDefaultCloseOperation(WindowConstants.DO_NOTHING_ON_CLOSE);

        JPanel panel = new JPanel(new BorderLayout(10, 10));
        panel.setBorder(BorderFactory.createEmptyBorder(16, 20, 16, 20));
        panel.add(new JLabel(label), BorderLayout.NORTH);
        JProgressBar bar = new JProgressBar();
        bar.setIndeterminate(true);
        panel.add(bar, BorderLayout.CENTER);

        dialog.setContentPane(panel);
        dialog.setSize(380, 120);
        dialog.setResizable(false);
        return dialog;
    }

    private static JScrollPane wrapMessage(String text) {
        JTextArea area = new JTextArea(text);
        area.setEditable(false);
        area.setLineWrap(true);
        area.setWrapStyleWord(true);
        area.setOpaque(false);
        area.setBorder(BorderFactory.createEmptyBorder(4, 4, 4, 4));
        JScrollPane scroll = new JScrollPane(area);
        scroll.setPreferredSize(new Dimension(480, 260));
        scroll.setBorder(null);
        return scroll;
    }

    private static boolean isGitOnPath() {
        try {
            CommandResult result = runCommand(null, 10, "git", "--version");
            return result.exitCode == 0;
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * True only when RIPPLE's own folder holds the repository (.git is a folder
     * in a clone, a file in a worktree). A ZIP copy that happens to sit inside
     * some other git repository must not be updated with git.
     */
    private static boolean isGitCheckout(File repoRoot) {
        return new File(repoRoot, ".git").exists();
    }

    private static boolean isAncestor(File repoRoot) {
        try {
            CommandResult result = runGit(repoRoot, 15,
                "merge-base", "--is-ancestor", "HEAD", "FETCH_HEAD");
            return result.exitCode == 0;
        } catch (IOException e) {
            return false;
        }
    }

    static String abbrev(String sha) {
        if (sha == null) {
            return "";
        }
        String trimmed = sha.trim();
        return trimmed.length() > 7 ? trimmed.substring(0, 7) : trimmed;
    }

    private static String shortSha(String output) {
        if (output == null) {
            return "";
        }
        String sha = output.trim();
        int newline = indexOfNewline(sha);
        if (newline >= 0) {
            sha = sha.substring(0, newline).trim();
        }
        return sha;
    }

    private static CommandResult runGit(File repoRoot, int timeoutSec, String... args)
            throws IOException {
        String[] command = new String[args.length + 1];
        command[0] = "git";
        System.arraycopy(args, 0, command, 1, args.length);
        return runCommand(repoRoot, timeoutSec, command);
    }

    private static CommandResult runCommand(File workDir, int timeoutSec, String... command)
            throws IOException {
        ProcessBuilder pb = new ProcessBuilder(command);
        if (workDir != null) {
            pb.directory(workDir);
        }
        pb.redirectErrorStream(true);
        Process process;
        try {
            process = pb.start();
        } catch (IOException e) {
            throw new IOException("Could not run " + command[0] + ": " + e.getMessage(), e);
        }

        // Read the output on another thread: reading to the end first would wait
        // forever for a command that hangs (a stalled git fetch), and the timeout
        // below would never fire.
        StringBuilder collected = new StringBuilder();
        Thread reader = new Thread(() -> {
            try (BufferedReader in = new BufferedReader(
                    new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
                String text = in.lines().collect(Collectors.joining("\n"));
                synchronized (collected) {
                    collected.append(text);
                }
            } catch (IOException | java.io.UncheckedIOException ignored) {
                // Stream closed when the process was stopped.
            }
        }, "ripple-update-output");
        reader.setDaemon(true);
        reader.start();

        boolean finished;
        try {
            finished = process.waitFor(timeoutSec, TimeUnit.SECONDS);
            if (finished) {
                reader.join(5_000);
            }
        } catch (InterruptedException e) {
            process.destroyForcibly();
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while running " + command[0], e);
        }
        if (!finished) {
            process.destroyForcibly();
            throw new IOException("Timed out running: " + String.join(" ", command));
        }
        synchronized (collected) {
            return new CommandResult(process.exitValue(), collected.toString());
        }
    }

    private static String firstNonBlank(String text, String fallback) {
        if (text == null || text.isBlank()) {
            return fallback;
        }
        return text.trim();
    }

    private static String rootCauseMessage(Throwable e) {
        Throwable cursor = e;
        while (cursor.getCause() != null && cursor.getCause() != cursor) {
            cursor = cursor.getCause();
        }
        String message = cursor.getMessage();
        return message == null || message.isBlank() ? e.toString() : message;
    }

    private static int indexOfNewline(String text) {
        int n = text.indexOf('\n');
        int r = text.indexOf('\r');
        if (n < 0) {
            return r;
        }
        if (r < 0) {
            return n;
        }
        return Math.min(n, r);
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
