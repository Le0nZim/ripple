package com.ripple;

import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.channels.OverlappingFileLockException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;

/**
 * Keeps one RIPPLE open per user. A second RIPPLE window would share the first
 * one's tracking engine, and closing either window stops that engine while the
 * other may still be using it.
 *
 * <p>The guard is an operating-system file lock: it disappears with the process,
 * even after a crash, so there is never a stale lock to clean up.
 */
final class SingleInstanceGuard {

    static final String ALREADY_OPEN_MESSAGE = "RIPPLE is already open.\n\n"
        + "Switch to the RIPPLE window that is already running.\n"
        + "If you just closed RIPPLE, wait a few seconds and open it again.";

    private static FileChannel channel;  // kept open for as long as RIPPLE runs
    private static FileLock lock;

    private SingleInstanceGuard() {
    }

    /** The lock file: in the per-user runtime folder when there is one, else the temp folder. */
    static Path defaultLockFile() {
        String user = System.getProperty("user.name", "user").replaceAll("[^A-Za-z0-9._-]", "_");
        String runtime = System.getenv("XDG_RUNTIME_DIR");
        Path dir = runtime != null && !runtime.isBlank() && Files.isWritable(Path.of(runtime))
            ? Path.of(runtime)
            : Path.of(System.getProperty("java.io.tmpdir"));
        return dir.resolve("ripple-" + user + ".lock");
    }

    /**
     * Become the only RIPPLE, waiting up to {@code waitMs} for one that is still
     * closing. Returns false when another RIPPLE holds the lock. Returns true when
     * the lock file cannot be used at all: the guard must never keep RIPPLE from
     * starting.
     */
    static synchronized boolean acquire(Path file, long waitMs) {
        if (lock != null) {
            return true;
        }
        FileChannel opened;
        try {
            opened = FileChannel.open(file, StandardOpenOption.CREATE, StandardOpenOption.WRITE);
        } catch (IOException | RuntimeException e) {
            return true;
        }
        long deadline = System.nanoTime() + waitMs * 1_000_000L;
        try {
            while (true) {
                FileLock taken;
                try {
                    taken = opened.tryLock();
                } catch (OverlappingFileLockException e) {
                    taken = null;  // another channel in this JVM holds it
                }
                if (taken != null) {
                    channel = opened;
                    lock = taken;
                    return true;
                }
                if (System.nanoTime() >= deadline) {
                    break;
                }
                Thread.sleep(250);
            }
        } catch (IOException e) {
            closeQuietly(opened);
            return true;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            closeQuietly(opened);
            return true;
        }
        closeQuietly(opened);
        return false;
    }

    /** Give the lock up (the operating system also does this when RIPPLE exits). */
    static synchronized void release() {
        try {
            if (lock != null) {
                lock.release();
            }
        } catch (IOException ignored) {
            // The channel is closed below either way.
        }
        lock = null;
        closeQuietly(channel);
        channel = null;
    }

    private static void closeQuietly(FileChannel c) {
        if (c == null) {
            return;
        }
        try {
            c.close();
        } catch (IOException ignored) {
            // Nothing else to do.
        }
    }
}
