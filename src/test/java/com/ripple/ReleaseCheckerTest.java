package com.ripple;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ReleaseCheckerTest {

    @Test
    void comparesVersionsNumerically() {
        assertTrue(ReleaseChecker.compare("1.10.0", "1.9.2") > 0);
        assertTrue(ReleaseChecker.compare("v1.1.0", "1.1") == 0);
        assertTrue(ReleaseChecker.compare("1.1.0", "1.1.1") < 0);
        assertTrue(ReleaseChecker.compare("2.0.0", "0") > 0, "an unknown version is older than any release");
        assertTrue(ReleaseChecker.compare("1.2.0-beta", "1.2.0") == 0);
    }

    @Test
    void picksTheHighestInstallerReleaseAndSkipsDemosDraftsAndPreReleases() {
        String json = "[{\"tag_name\":\"demos-v2\",\"html_url\":\"d\"},"
            + "{\"tag_name\":\"v1.3.0\",\"draft\":true,\"html_url\":\"x\"},"
            + "{\"tag_name\":\"v1.2.1\",\"prerelease\":true,\"html_url\":\"x\"},"
            + "{\"tag_name\":\"v1.10.0\",\"html_url\":\"https://github.com/Le0nZim/ripple/releases/tag/v1.10.0\"},"
            + "{\"tag_name\":\"v1.9.0\",\"html_url\":\"y\"}]";
        ReleaseChecker.Release r = ReleaseChecker.newest(json);
        assertEquals("1.10.0", r.version);
        assertEquals("https://github.com/Le0nZim/ripple/releases/tag/v1.10.0", r.page);
        assertNull(ReleaseChecker.newest("[{\"tag_name\":\"demos-v1\"}]"), "no installer release yet");
    }
}
