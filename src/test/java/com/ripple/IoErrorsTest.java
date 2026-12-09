package com.ripple;

import org.junit.jupiter.api.Test;

import java.io.File;
import java.io.IOException;
import java.nio.file.AccessDeniedException;
import java.nio.file.FileSystemException;
import java.util.concurrent.ExecutionException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** A drive that disconnects, fills up or is read-only: the messages say so, and what to do. */
class IoErrorsTest {

    private static final File CLIP = new File("/media/lab/drive/cells_clips/cells_clip_002.json");

    @Test
    void aDriveThatFailedIsNamedWithItsFolderAndWhatToDo() {
        // Java reports a read or write the drive failed with the system's words alone.
        String message = IoErrors.explain(new IOException("Input/output error"), CLIP);
        assertNotNull(message);
        assertTrue(message.contains(CLIP.getAbsoluteFile().getParent()), message);
        assertTrue(message.contains("\"Input/output error\""), message);
        assertTrue(message.contains("disconnected"), message);
    }

    @Test
    void theSystemsWordsAreFoundAfterAPathAndInsideWrappers() {
        IOException write = new FileSystemException(CLIP.getPath() + ".part", null, "Input/output error");
        assertNotNull(IoErrors.explain(write, CLIP));
        assertNotNull(IoErrors.explain(new ExecutionException(write), CLIP));
        assertEquals("Input/output error", IoErrors.osReason(write));
        // macOS and Windows word a drive that is gone differently.
        assertNotNull(IoErrors.explain(new IOException("Device not configured"), CLIP));
        assertNotNull(IoErrors.explain(new IOException(
            "The request could not be performed because of an I/O device error"), CLIP));
        assertNotNull(IoErrors.explain(new IOException("The semaphore timeout period has expired"), CLIP));
    }

    @Test
    void aFullReadOnlyOrForbiddenDriveIsExplainedToo() {
        String full = IoErrors.explain(new IOException("No space left on device"), CLIP);
        assertTrue(full.contains("is full") && full.contains("_optical_flow.npz"), full);
        assertTrue(IoErrors.explain(new IOException("There is not enough space on the disk"), CLIP).contains("is full"));
        assertTrue(IoErrors.explain(new IOException("Read-only file system"), CLIP).contains("can only be read"));
        String denied = IoErrors.explain(new AccessDeniedException(CLIP.getPath()), CLIP);
        assertTrue(denied.contains("not allowed"), denied);
    }

    @Test
    void messagesRippleWroteItselfAreShownAsTheyAre() {
        // The tracking engine explains a drive failure itself; it is not explained twice.
        String engine = "The computer could not read or write cells.tif in /media/lab/drive: the drive reported "
            + "\"Input/output error\". An external or network drive may have disconnected, or the disk may be "
            + "failing. RIPPLE cannot repair the drive.";
        IOException fromEngine = new IOException(engine);
        assertNull(IoErrors.explain(fromEngine, CLIP));
        assertEquals(engine, IoErrors.describe(new ExecutionException(fromEngine), CLIP));
        assertEquals("Server busy", IoErrors.describe(new IOException("Server busy"), CLIP));
        assertNull(IoErrors.explain(new IOException("Could not start the tracking engine."), null));
    }
}
