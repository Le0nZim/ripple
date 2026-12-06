package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

/**
 * Updates for RIPPLE installed with an installer: such a copy cannot rebuild itself
 * from source, so Update compares its version with the newest GitHub release and
 * points to the download page.
 */
final class ReleaseChecker {

    static final String REPOSITORY = "Le0nZim/ripple";
    static final String DOWNLOAD_PAGE = "https://le0nzim.github.io/ripple/";

    /** A published release: its version (without the leading v) and its page. */
    static final class Release {
        final String version;
        final String page;

        Release(String version, String page) {
            this.version = version;
            this.page = page;
        }
    }

    private ReleaseChecker() {
    }

    /**
     * The newest installer release (the highest vX.Y.Z tag that is neither a draft nor a
     * pre-release; other releases, such as demo videos, are skipped), or null if none.
     */
    static Release latest() throws IOException {
        HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10))
            .followRedirects(HttpClient.Redirect.NORMAL).build();
        HttpRequest request = HttpRequest.newBuilder(
                URI.create("https://api.github.com/repos/" + REPOSITORY + "/releases?per_page=50"))
            .header("Accept", "application/vnd.github+json")
            .header("User-Agent", "RIPPLE")
            .timeout(Duration.ofSeconds(20))
            .build();
        HttpResponse<String> response;
        try {
            response = client.send(request, HttpResponse.BodyHandlers.ofString());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("interrupted", e);
        }
        if (response.statusCode() != 200) {
            throw new IOException("GitHub answered with status " + response.statusCode());
        }
        return newest(response.body());
    }

    /** The highest version among published vX.Y.Z releases in a GitHub releases list, or null. */
    static Release newest(String json) {
        Release best = null;
        JSONArray releases = new JSONArray(json);
        for (int i = 0; i < releases.length(); i++) {
            JSONObject r = releases.getJSONObject(i);
            String tag = r.optString("tag_name", "");
            if (r.optBoolean("draft") || r.optBoolean("prerelease") || !tag.matches("[vV]?\\d+(\\.\\d+)*")) {
                continue;
            }
            Release candidate = new Release(stripV(tag), r.optString("html_url", DOWNLOAD_PAGE));
            if (best == null || compare(candidate.version, best.version) > 0) {
                best = candidate;
            }
        }
        return best;
    }

    /** The version of this copy (from the JAR manifest), or "0" when unknown. */
    static String currentVersion() {
        Package pkg = ReleaseChecker.class.getPackage();
        String version = pkg == null ? null : pkg.getImplementationVersion();
        return version == null || version.isBlank() ? "0" : version.trim();
    }

    /** Compares dotted versions numerically ("1.10.0" is newer than "1.9.2"); other text counts as 0. */
    static int compare(String a, String b) {
        String[] x = stripV(a).split("[.\\-+]");
        String[] y = stripV(b).split("[.\\-+]");
        for (int i = 0; i < Math.max(x.length, y.length); i++) {
            int p = i < x.length ? number(x[i]) : 0;
            int q = i < y.length ? number(y[i]) : 0;
            if (p != q) {
                return Integer.compare(p, q);
            }
        }
        return 0;
    }

    static String stripV(String version) {
        String v = version == null ? "" : version.trim();
        return v.startsWith("v") || v.startsWith("V") ? v.substring(1) : v;
    }

    private static int number(String part) {
        try {
            return Integer.parseInt(part);
        } catch (NumberFormatException e) {
            return 0;
        }
    }
}
