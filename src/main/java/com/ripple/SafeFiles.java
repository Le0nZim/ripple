package com.ripple;

import java.io.File;
import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

/**
 * Writes files so that a write that fails (a full disk, a crash) never destroys
 * the file that was there: the new content goes to a temporary file in the same
 * folder, which takes the place of the old file only when it is complete.
 */
final class SafeFiles {

    private SafeFiles() {
    }

    /** Writes one file. */
    interface Writer {
        void write(File file) throws Exception;
    }

    /**
     * Lets {@code writer} write a temporary file next to {@code target} and puts
     * it in {@code target}'s place. When the writer fails, {@code target} is
     * untouched and the temporary file is removed.
     */
    static void replace(File target, Writer writer) throws Exception {
        File folder = target.getAbsoluteFile().getParentFile();
        File temporary = new File(folder, target.getName() + ".part");
        try {
            writer.write(temporary);
            try {
                Files.move(temporary.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(temporary.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(temporary.toPath());
        }
    }

    /** Same, for content that is already in memory. */
    static void write(File target, byte[] content) throws IOException {
        try {
            replace(target, file -> Files.write(file.toPath(), content));
        } catch (IOException | RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException(e);
        }
    }
}
