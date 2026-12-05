package com.ripple;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

class SingleInstanceGuardTest {

    /** A separate Java process that holds the lock, like an open RIPPLE. */
    private static final String HOLDER = String.join("\n",
        "import java.nio.channels.FileChannel;",
        "import java.nio.file.*;",
        "public class Holder {",
        "    public static void main(String[] a) throws Exception {",
        "        FileChannel c = FileChannel.open(Path.of(a[0]), StandardOpenOption.CREATE, StandardOpenOption.WRITE);",
        "        System.out.println(c.tryLock() != null ? \"locked\" : \"busy\");",
        "        System.out.flush();",
        "        Thread.sleep(120_000);",
        "    }",
        "}");

    @AfterEach
    void releaseGuard() {
        SingleInstanceGuard.release();
    }

    private static Process startHolder(Path dir, Path lockFile) throws Exception {
        Path source = dir.resolve("Holder.java");
        Files.writeString(source, HOLDER);
        String java = ProcessHandle.current().info().command().orElse("java");
        Process holder = new ProcessBuilder(java, source.toString(), lockFile.toString())
            .redirectErrorStream(true).start();
        BufferedReader out = new BufferedReader(new InputStreamReader(holder.getInputStream(), StandardCharsets.UTF_8));
        assertEquals("locked", out.readLine(), "the holder process could not take the lock");
        return holder;
    }

    @Test
    void firstRippleGetsTheLock(@TempDir Path dir) {
        assertTrue(SingleInstanceGuard.acquire(dir.resolve("ripple.lock"), 0));
    }

    @Test
    void secondRippleIsTurnedAwayUntilTheFirstOneExits(@TempDir Path dir) throws Exception {
        Path lockFile = dir.resolve("ripple.lock");
        Process holder = startHolder(dir, lockFile);
        try {
            long start = System.nanoTime();
            assertFalse(SingleInstanceGuard.acquire(lockFile, 600), "a second RIPPLE must not start");
            assertTrue(System.nanoTime() - start >= 500_000_000L, "it should wait for a closing RIPPLE first");
        } finally {
            holder.destroyForcibly();
            assertTrue(holder.waitFor(30, TimeUnit.SECONDS));
        }
        // The operating system dropped the lock with the process: no stale lock remains.
        assertTrue(SingleInstanceGuard.acquire(lockFile, 5_000));
    }

    @Test
    void anUnusableLockFileNeverKeepsRippleFromStarting(@TempDir Path dir) {
        assertTrue(SingleInstanceGuard.acquire(dir.resolve("missing folder").resolve("ripple.lock"), 0));
    }

    @Test
    void lockFileIsPerUser() {
        Path file = SingleInstanceGuard.defaultLockFile();
        assertTrue(file.getFileName().toString().startsWith("ripple-"), file.toString());
        assertTrue(file.getFileName().toString().endsWith(".lock"), file.toString());
    }
}
