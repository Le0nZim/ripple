package com.ripple;

import java.io.File;
import java.util.Locale;

/**
 * Per-user folders for RIPPLE's own data (activity logs), outside the install
 * folder, which an installed copy may not be able to write to.
 */
final class AppDirs {

    private AppDirs() {
    }

    /**
     * Windows: %LOCALAPPDATA%\RIPPLE; macOS: ~/Library/Application Support/RIPPLE;
     * Linux: $XDG_DATA_HOME/ripple (default ~/.local/share/ripple). The system
     * property ripple.data.dir overrides all three.
     */
    static File dataDir() {
        String override = System.getProperty("ripple.data.dir");
        if (override != null && !override.isBlank()) {
            return new File(override);
        }
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String home = System.getProperty("user.home", ".");
        if (os.contains("win")) {
            String local = System.getenv("LOCALAPPDATA");
            return new File(local != null && !local.isBlank() ? local : home + "\\AppData\\Local", "RIPPLE");
        }
        if (os.contains("mac")) {
            return new File(home, "Library/Application Support/RIPPLE");
        }
        String xdg = System.getenv("XDG_DATA_HOME");
        return new File(xdg != null && !xdg.isBlank() ? xdg : home + "/.local/share", "ripple");
    }

    /** Activity logs: one folder per annotator, one subfolder per session. */
    static File activityDir() {
        return new File(dataDir(), "activity");
    }
}
