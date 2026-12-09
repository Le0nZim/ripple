package com.ripple;

import java.io.File;
import java.nio.file.AccessDeniedException;
import java.util.Locale;

/**
 * Says in plain words why a file could not be read or written, and what to do.
 *
 * <p>Java reports the operating system's reason only as text, alone or after the
 * file's path ("/media/lab/clip_1.json.part: Input/output error"), so the reason
 * is recognised by its wording on Linux, macOS and Windows. A drive that
 * disconnects or fails (an external or network drive, a failing disk) makes
 * every read and write in its folders fail this way.
 */
final class IoErrors {

    /** The operating system's words for a drive that stopped answering. */
    private static final String[] DRIVE_FAILED = {
        "input/output error",                         // Linux and macOS (EIO)
        "device not configured",                      // macOS: the device is gone (ENXIO)
        "no such device",                             // ENODEV, ENXIO on Linux
        "transport endpoint is not connected",        // a network or FUSE drive that dropped
        "stale file handle", "stale nfs file handle", // a network drive mounted again
        "host is down",
        "i/o device error",                           // Windows: ERROR_IO_DEVICE
        "device is not ready",                        // Windows: ERROR_NOT_READY
        "device is not connected",                    // Windows: ERROR_DEVICE_NOT_CONNECTED
        "cyclic redundancy check",                    // Windows: ERROR_CRC
        "network name is no longer available",        // Windows: ERROR_NETNAME_DELETED
        "network resource or device is no longer available",
        "unexpected network error",
        "semaphore timeout",                          // Windows: ERROR_SEM_TIMEOUT (USB drives)
        "device hardware error",
    };

    private static final String[] DRIVE_FULL = {
        "no space left on device", "disk quota exceeded",      // Linux and macOS
        "not enough space on the disk", "disk is full",         // Windows
    };

    private static final String[] READ_ONLY = {
        "read-only file system", "write protected", "write-protected",
    };

    private static final String[] DENIED = {
        "permission denied", "access is denied", "operation not permitted",
    };

    /**
     * The operating system says why in one short sentence. A longer text is a
     * message RIPPLE wrote itself (the tracking engine explains its own errors).
     */
    private static final int LONGEST_REASON = 120;

    private IoErrors() {
    }

    /**
     * A message for the person using RIPPLE, or null when {@code error} is not a
     * file that could not be read or written (the caller then shows it as it is).
     *
     * @param file the file that was being read or written, or null
     */
    static String explain(Throwable error, File file) {
        String reason = osReason(error);
        if (reason == null) {
            return null;
        }
        String text = reason.toLowerCase(Locale.ROOT);
        String folder = folderOf(file);
        if (containsAny(text, DRIVE_FAILED)) {
            return "The drive that holds " + folder + " reported an error (\"" + reason + "\"). "
                + "An external or network drive may have disconnected, or the disk may be failing; "
                + "RIPPLE cannot repair it. Check that the drive is connected (unplug it and plug it "
                + "in again, or restart the computer), then open the video again. If this happens "
                + "again, copy the video to the computer's own disk and open that copy.";
        }
        if (containsAny(text, DRIVE_FULL)) {
            return "The drive that holds " + folder + " is full (\"" + reason + "\"). "
                + "Free some space on it, for example by deleting the *_optical_flow.npz files that "
                + "RIPPLE stores next to the video (it computes them again when they are needed).";
        }
        if (containsAny(text, READ_ONLY)) {
            return folder + " is on a drive that can only be read (\"" + reason + "\"). "
                + "Copy the video to a drive you can write to and open that copy.";
        }
        if (innermost(error) instanceof AccessDeniedException || containsAny(text, DENIED)) {
            return "RIPPLE is not allowed to write in " + folder + " (\"" + reason + "\"). "
                + "Check the permissions of that folder, or copy the video to a folder of your own.";
        }
        return null;
    }

    /** {@link #explain} when it knows the error, else the error's own message. */
    static String describe(Throwable error, File file) {
        String explained = explain(error, file);
        if (explained != null) {
            return explained;
        }
        Throwable cause = innermost(error);
        String message = cause == null ? null : cause.getMessage();
        if (message == null || message.isBlank()) {
            message = error == null ? null : error.getMessage();
        }
        return message == null || message.isBlank() ? String.valueOf(error) : message;
    }

    /**
     * The operating system's reason: "Input/output error" from
     * "/media/lab/clip_1.json.part: Input/output error". For an
     * {@link AccessDeniedException}, which carries only the path, "Permission denied".
     * Null when the message is not one (a message RIPPLE wrote, or none).
     */
    static String osReason(Throwable error) {
        Throwable cause = innermost(error);
        if (cause == null) {
            return null;
        }
        String message = cause.getMessage();
        if (cause instanceof AccessDeniedException) {
            String why = ((AccessDeniedException) cause).getReason();
            return why == null || why.isBlank() ? "Permission denied" : why.trim();
        }
        if (message == null || message.isBlank()) {
            return null;
        }
        int colon = message.lastIndexOf(": ");
        String reason = (colon >= 0 ? message.substring(colon + 2) : message).trim();
        return reason.isEmpty() || reason.length() > LONGEST_REASON ? null : reason;
    }

    /** The innermost cause that has a message (wrappers repeat it with a class name). */
    private static Throwable innermost(Throwable error) {
        Throwable found = error;
        int depth = 0;
        for (Throwable cause = error; cause != null && depth < 20; cause = cause.getCause(), depth++) {
            if (cause.getMessage() != null && !cause.getMessage().isBlank()) {
                found = cause;
            }
            if (cause.getCause() == cause) {
                break;
            }
        }
        return found;
    }

    private static String folderOf(File file) {
        if (file == null) {
            return "this folder";
        }
        File absolute = file.getAbsoluteFile();
        File folder = absolute.getParentFile();
        return (folder == null ? absolute : folder).getPath();
    }

    private static boolean containsAny(String text, String[] needles) {
        for (String needle : needles) {
            if (text.contains(needle)) {
                return true;
            }
        }
        return false;
    }
}
