package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.io.InputStream;
import java.net.ProxySelector;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.PosixFilePermission;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.Enumeration;
import java.util.List;
import java.util.Properties;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Updates a RIPPLE source folder that is not a usable git clone (for example a
 * folder made from GitHub's "Download ZIP", or a clone on a computer without
 * git) by downloading the source archive of the newest commit from GitHub and
 * copying it over the install.
 *
 * <p>The installed version is read from {@link #VERSION_FILE}. GitHub fills in
 * that file when it builds a ZIP ({@code export-subst} in .gitattributes), and
 * this updater rewrites it after every install.
 */
final class SourceArchiveUpdater {

    /** Tracked file that records the commit of a ZIP install. */
    static final String VERSION_FILE = "scripts/lib/ripple-version.properties";
    /** Scratch space for downloads and extraction (inside the git-ignored tools/ folder). */
    static final String UPDATE_DIR = "tools/update";
    /** Copy of the config.properties shipped with the installed version (merge base). */
    static final String CONFIG_BASE_FILE = UPDATE_DIR + "/config.base.properties";

    private static final Pattern SHA_PATTERN = Pattern.compile("[0-9a-fA-F]{40}");
    private static final Pattern GITHUB_SLUG = Pattern.compile(
        "(?:https?://github\\.com/|git@github\\.com:|ssh://git@github\\.com/)"
            + "([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\\.git)?/?$");
    private static final String LFS_POINTER_PREFIX = "version https://git-lfs.github.com/spec/v1";

    private SourceArchiveUpdater() {
    }

    /** Newest commit on the remote branch. */
    static final class RemoteCommit {
        final String sha;
        final String date;
        final String subject;

        RemoteCommit(String sha, String date, String subject) {
            this.sha = sha == null ? "" : sha;
            this.date = date == null ? "" : date;
            this.subject = subject == null ? "" : subject;
        }
    }

    /** How the remote head relates to the installed commit. */
    static final class Comparison {
        /** GitHub compare status: ahead, behind, identical or diverged. */
        final String status;
        /** Commits in head that the installed version lacks. */
        final int aheadBy;
        /** Commit subjects, newest first. */
        final List<String> subjects;

        Comparison(String status, int aheadBy, List<String> subjects) {
            this.status = status == null ? "" : status;
            this.aheadBy = aheadBy;
            this.subjects = subjects == null ? List.of() : subjects;
        }
    }

    /** Where source archives come from. GitHub in the app; a fake in tests. */
    interface Remote {
        RemoteCommit latest(String branch) throws IOException;

        /** @return the comparison, or null if the remote does not know {@code baseSha} */
        Comparison compare(String baseSha, String headSha) throws IOException;

        void download(String sha, Path destination) throws IOException;
    }

    // ------------------------------------------------------------------
    // Version bookkeeping
    // ------------------------------------------------------------------

    static boolean isFullSha(String value) {
        return value != null && SHA_PATTERN.matcher(value.trim()).matches();
    }

    /**
     * Commit of the installed source, or "" when unknown: first the version file
     * (filled in by GitHub ZIPs and by this updater), then a .git folder's HEAD.
     */
    static String readInstalledVersion(Path repoRoot) {
        Path versionFile = repoRoot.resolve(VERSION_FILE);
        if (Files.isRegularFile(versionFile)) {
            try {
                Properties props = UserConfigMerger.parse(
                    Files.readString(versionFile, StandardCharsets.UTF_8));
                String commit = props.getProperty("commit", "").trim();
                if (isFullSha(commit)) {
                    return commit.toLowerCase(java.util.Locale.ROOT);
                }
            } catch (IOException ignored) {
                // fall through to .git
            }
        }
        return readGitHeadSha(repoRoot);
    }

    /** Read HEAD from a .git folder without running git. "" if unavailable. */
    static String readGitHeadSha(Path repoRoot) {
        Path gitDir = repoRoot.resolve(".git");
        if (!Files.isDirectory(gitDir)) {
            return "";
        }
        try {
            String head = Files.readString(gitDir.resolve("HEAD"), StandardCharsets.UTF_8).trim();
            if (isFullSha(head)) {
                return head.toLowerCase(java.util.Locale.ROOT);
            }
            if (!head.startsWith("ref:")) {
                return "";
            }
            String ref = head.substring(4).trim();
            Path refFile = gitDir.resolve(ref);
            if (Files.isRegularFile(refFile)) {
                String sha = Files.readString(refFile, StandardCharsets.UTF_8).trim();
                return isFullSha(sha) ? sha.toLowerCase(java.util.Locale.ROOT) : "";
            }
            Path packed = gitDir.resolve("packed-refs");
            if (Files.isRegularFile(packed)) {
                for (String line : Files.readAllLines(packed, StandardCharsets.UTF_8)) {
                    String[] parts = line.trim().split("\\s+");
                    if (parts.length == 2 && parts[1].equals(ref) && isFullSha(parts[0])) {
                        return parts[0].toLowerCase(java.util.Locale.ROOT);
                    }
                }
            }
        } catch (IOException ignored) {
            // unknown
        }
        return "";
    }

    static void writeVersionFile(Path repoRoot, String sha, String date) throws IOException {
        Path versionFile = repoRoot.resolve(VERSION_FILE);
        Files.createDirectories(versionFile.getParent());
        String text = "# RIPPLE source version. Written by the in-app updater; GitHub fills it in\n"
            + "# for ZIP downloads (export-subst in .gitattributes). Git clones ignore it.\n"
            + "commit=" + sha + "\n"
            + "date=" + (date == null ? "" : date) + "\n";
        Files.writeString(versionFile, text, StandardCharsets.UTF_8);
    }

    /**
     * True when the folder is a RIPPLE source tree that the updater may overwrite.
     * Packaged installs (AppImage, .deb, jpackage) fail this check.
     */
    static boolean looksLikeSourceTree(Path root) {
        return Files.isRegularFile(root.resolve("pom.xml"))
            && (Files.isRegularFile(root.resolve("quickstart.sh"))
                || Files.isRegularFile(root.resolve("quickstart.bat")))
            && Files.isDirectory(root.resolve("src/main/java"));
    }

    // ------------------------------------------------------------------
    // Extract and install
    // ------------------------------------------------------------------

    /**
     * Extract {@code zip} into {@code staging} (emptied first) and return the
     * folder that holds the source tree (GitHub wraps it in one top-level folder).
     */
    static Path extract(Path zip, Path staging) throws IOException {
        deleteRecursively(staging);
        Files.createDirectories(staging);
        Path stagingRoot = staging.toAbsolutePath().normalize();
        try (ZipFile zipFile = new ZipFile(zip.toFile())) {
            Enumeration<? extends ZipEntry> entries = zipFile.entries();
            while (entries.hasMoreElements()) {
                ZipEntry entry = entries.nextElement();
                Path target = stagingRoot.resolve(entry.getName()).normalize();
                if (!target.startsWith(stagingRoot) || target.equals(stagingRoot)) {
                    if (target.equals(stagingRoot) && entry.isDirectory()) {
                        continue;
                    }
                    throw new IOException("Unsafe path in update archive: " + entry.getName());
                }
                if (entry.isDirectory()) {
                    Files.createDirectories(target);
                    continue;
                }
                Files.createDirectories(target.getParent());
                try (InputStream in = zipFile.getInputStream(entry)) {
                    Files.copy(in, target, StandardCopyOption.REPLACE_EXISTING);
                }
            }
        }
        try (Stream<Path> children = Files.list(stagingRoot)) {
            List<Path> top = children.toList();
            if (top.size() == 1 && Files.isDirectory(top.get(0))) {
                return top.get(0);
            }
        }
        return stagingRoot;
    }

    static void validateSourceTree(Path sourceRoot) throws IOException {
        if (!looksLikeSourceTree(sourceRoot)) {
            throw new IOException("The downloaded archive does not look like RIPPLE source "
                + "(missing pom.xml, quickstart script or src/main/java).");
        }
    }

    /**
     * Copy a validated source tree over the install. Keeps the user's settings in
     * config.properties, leaves every file that is not part of RIPPLE alone, and
     * deletes Java sources that the new version removed (they would break the build).
     */
    static void install(Path sourceRoot, Path repoRoot, String sha, String date) throws IOException {
        validateSourceTree(sourceRoot);
        Path configPath = repoRoot.resolve(SoftwareUpdater.CONFIG_PATH);
        String userConfig = Files.isRegularFile(configPath)
            ? Files.readString(configPath, StandardCharsets.ISO_8859_1) : null;
        Path basePath = repoRoot.resolve(CONFIG_BASE_FILE);
        String baseConfig = Files.isRegularFile(basePath)
            ? Files.readString(basePath, StandardCharsets.ISO_8859_1) : null;

        // The merged settings are worked out before any file is replaced: if that
        // fails, the installation is untouched. The settings and the version file are
        // written last, so an update that stops half-way keeps the user's settings
        // and still counts as the old version.
        Path upstreamConfigPath = sourceRoot.resolve(SoftwareUpdater.CONFIG_PATH);
        String upstreamConfig = Files.isRegularFile(upstreamConfigPath)
            ? Files.readString(upstreamConfigPath, StandardCharsets.ISO_8859_1) : null;
        String mergedConfig = upstreamConfig != null && userConfig != null
            ? UserConfigMerger.merge(baseConfig, userConfig, upstreamConfig) : null;

        List<Path> files;
        try (Stream<Path> walk = Files.walk(sourceRoot)) {
            files = walk.filter(Files::isRegularFile).toList();
        }
        for (Path file : files) {
            Path rel = sourceRoot.relativize(file);
            if (rel.getNameCount() > 0 && rel.getName(0).toString().equals(".git")) {
                continue;
            }
            String relative = rel.toString().replace('\\', '/');
            if (relative.equals(VERSION_FILE) || (mergedConfig != null && relative.equals(SoftwareUpdater.CONFIG_PATH))) {
                continue;
            }
            Path dest = repoRoot.resolve(rel.toString());
            if (Files.exists(dest) && isLfsPointer(file)) {
                continue;  // never replace a real model/video file with an LFS pointer
            }
            Files.createDirectories(dest.getParent());
            Files.copy(file, dest, StandardCopyOption.REPLACE_EXISTING);
            if (rel.toString().endsWith(".sh")) {
                makeExecutable(dest);
            }
        }

        removeDeletedJavaSources(sourceRoot, repoRoot);

        if (upstreamConfig != null) {
            if (mergedConfig != null) {
                Files.writeString(configPath, mergedConfig, StandardCharsets.ISO_8859_1);
            }
            Files.createDirectories(basePath.getParent());
            Files.writeString(basePath, upstreamConfig, StandardCharsets.ISO_8859_1);
        }

        writeVersionFile(repoRoot, sha, date);
    }

    /**
     * The answer of a request, or an IOException when it does not arrive whole
     * within the limit. The request's own timeout only covers the time until
     * the first bytes, so a connection that dies in the middle would wait for ever.
     */
    static <T> T within(java.util.concurrent.CompletableFuture<T> pending, long seconds, String what) throws IOException {
        try {
            return pending.get(seconds, java.util.concurrent.TimeUnit.SECONDS);
        } catch (java.util.concurrent.TimeoutException e) {
            pending.cancel(true);
            throw new IOException(what + " did not finish within " + (seconds >= 120 ? seconds / 60 + " minutes" : seconds + " seconds")
                + ". Check the internet connection and try again.");
        } catch (InterruptedException e) {
            pending.cancel(true);
            Thread.currentThread().interrupt();
            throw new IOException(what + " was interrupted", e);
        } catch (java.util.concurrent.ExecutionException e) {
            Throwable cause = e.getCause() != null ? e.getCause() : e;
            throw cause instanceof IOException ? (IOException) cause : new IOException(cause.getMessage(), cause);
        }
    }

    private static void removeDeletedJavaSources(Path sourceRoot, Path repoRoot) throws IOException {
        Path localSrc = repoRoot.resolve("src");
        if (!Files.isDirectory(localSrc) || !Files.isDirectory(sourceRoot.resolve("src"))) {
            return;
        }
        List<Path> stale = new ArrayList<>();
        try (Stream<Path> walk = Files.walk(localSrc)) {
            walk.filter(p -> Files.isRegularFile(p) && p.toString().endsWith(".java"))
                .forEach(p -> {
                    Path rel = repoRoot.relativize(p);
                    if (!Files.exists(sourceRoot.resolve(rel.toString()))) {
                        stale.add(p);
                    }
                });
        }
        for (Path p : stale) {
            Files.deleteIfExists(p);
        }
    }

    private static boolean isLfsPointer(Path file) {
        try {
            if (Files.size(file) > 1024) {
                return false;
            }
            String head = Files.readString(file, StandardCharsets.ISO_8859_1);
            return head.startsWith(LFS_POINTER_PREFIX);
        } catch (IOException e) {
            return false;
        }
    }

    private static void makeExecutable(Path file) {
        if (!FileSystems.getDefault().supportedFileAttributeViews().contains("posix")) {
            return;
        }
        try {
            Set<PosixFilePermission> perms = Files.getPosixFilePermissions(file);
            perms.add(PosixFilePermission.OWNER_EXECUTE);
            perms.add(PosixFilePermission.GROUP_EXECUTE);
            perms.add(PosixFilePermission.OTHERS_EXECUTE);
            Files.setPosixFilePermissions(file, perms);
        } catch (IOException | UnsupportedOperationException ignored) {
            // scripts are started with "bash script.sh", so this is cosmetic
        }
    }

    static void deleteRecursively(Path root) throws IOException {
        if (root == null || !Files.exists(root)) {
            return;
        }
        List<Path> paths;
        try (Stream<Path> walk = Files.walk(root)) {
            paths = walk.sorted(Comparator.reverseOrder()).toList();
        }
        for (Path p : paths) {
            Files.deleteIfExists(p);
        }
    }

    // ------------------------------------------------------------------
    // GitHub
    // ------------------------------------------------------------------

    /** @return {owner, repo} or null when the URL is not a github.com repository */
    static String[] parseGitHubSlug(String repoUrl) {
        if (repoUrl == null) {
            return null;
        }
        Matcher m = GITHUB_SLUG.matcher(repoUrl.trim());
        if (!m.matches()) {
            return null;
        }
        return new String[] {m.group(1), m.group(2)};
    }

    static RemoteCommit parseLatestCommit(String json) {
        JSONObject root = new JSONObject(json);
        JSONObject commit = root.optJSONObject("commit");
        String message = commit == null ? "" : commit.optString("message", "");
        String date = "";
        if (commit != null) {
            JSONObject committer = commit.optJSONObject("committer");
            if (committer != null) {
                date = committer.optString("date", "");
            }
        }
        return new RemoteCommit(root.optString("sha", ""), date, firstLine(message));
    }

    static Comparison parseComparison(String json) {
        JSONObject root = new JSONObject(json);
        List<String> subjects = new ArrayList<>();
        JSONArray commits = root.optJSONArray("commits");
        if (commits != null) {
            for (int i = 0; i < commits.length(); i++) {
                JSONObject entry = commits.optJSONObject(i);
                if (entry == null) {
                    continue;
                }
                String sha = entry.optString("sha", "");
                JSONObject commit = entry.optJSONObject("commit");
                String message = commit == null ? "" : firstLine(commit.optString("message", ""));
                String shortSha = sha.length() >= 7 ? sha.substring(0, 7) : sha;
                subjects.add((shortSha + " " + message).trim());
            }
        }
        Collections.reverse(subjects);  // GitHub lists oldest first; show newest first like git log
        return new Comparison(root.optString("status", ""), root.optInt("ahead_by", subjects.size()), subjects);
    }

    private static String firstLine(String text) {
        if (text == null) {
            return "";
        }
        int nl = text.indexOf('\n');
        return (nl >= 0 ? text.substring(0, nl) : text).trim();
    }

    static Remote forGitHub(String repoUrl) {
        String[] slug = parseGitHubSlug(repoUrl);
        if (slug == null) {
            return null;
        }
        return new GitHubRemote(slug[0], slug[1]);
    }

    private static final class GitHubRemote implements Remote {
        private final String owner;
        private final String repo;
        private final HttpClient client;

        GitHubRemote(String owner, String repo) {
            this.owner = owner;
            this.repo = repo;
            this.client = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(20))
                .proxy(ProxySelector.getDefault())
                .build();
        }

        @Override
        public RemoteCommit latest(String branch) throws IOException {
            String url = "https://api.github.com/repos/" + owner + "/" + repo + "/commits/" + branch;
            HttpResponse<String> response = get(url);
            requireOk(response, "read the latest RIPPLE version");
            return parseLatestCommit(response.body());
        }

        @Override
        public Comparison compare(String baseSha, String headSha) throws IOException {
            String url = "https://api.github.com/repos/" + owner + "/" + repo
                + "/compare/" + baseSha + "..." + headSha;
            HttpResponse<String> response = get(url);
            if (response.statusCode() == 404) {
                return null;
            }
            requireOk(response, "compare versions");
            return parseComparison(response.body());
        }

        @Override
        public void download(String sha, Path destination) throws IOException {
            Files.createDirectories(destination.getParent());
            URI uri = URI.create("https://codeload.github.com/" + owner + "/" + repo + "/zip/" + sha);
            HttpRequest request = HttpRequest.newBuilder(uri)
                .header("User-Agent", "RIPPLE-updater")
                .timeout(Duration.ofMinutes(15))
                .GET()
                .build();
            HttpResponse<Path> response = within(
                client.sendAsync(request, HttpResponse.BodyHandlers.ofFile(destination)), 15 * 60, "The download");
            if (response.statusCode() != 200) {
                Files.deleteIfExists(destination);
                throw new IOException("GitHub returned HTTP " + response.statusCode()
                    + " while downloading the update.");
            }
        }

        private HttpResponse<String> get(String url) throws IOException {
            HttpRequest request = HttpRequest.newBuilder(URI.create(url))
                .header("Accept", "application/vnd.github+json")
                .header("User-Agent", "RIPPLE-updater")
                .timeout(Duration.ofSeconds(60))
                .GET()
                .build();
            return within(client.sendAsync(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)),
                60, "GitHub's answer");
        }

        private static void requireOk(HttpResponse<String> response, String what) throws IOException {
            int code = response.statusCode();
            if (code == 200) {
                return;
            }
            if (code == 403 || code == 429) {
                throw new IOException("GitHub's download limit was reached. Try again in about an hour.");
            }
            throw new IOException("GitHub returned HTTP " + code + " when trying to " + what + ".");
        }
    }
}
