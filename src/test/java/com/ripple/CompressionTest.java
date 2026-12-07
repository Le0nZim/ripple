package com.ripple;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.IOException;
import java.util.Arrays;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * RIPPLE's Zstandard and Blosc decoders against data compressed by the
 * reference libraries (see src/test/resources/geff/make_fixtures.py).
 */
class CompressionTest {

    @Test
    void zstandardDataFromTheReferenceLibraryDecompressesExactly() throws IOException {
        Map<String, byte[]> files = TestFiles.entries("/geff/zstd.zip");
        String[] manifest = TestFiles.manifest(files);
        assertTrue(manifest.length >= 50, "samples: " + manifest.length);
        for (String line : manifest) {
            String[] f = line.split(" ");
            byte[] plain = Zstd.decompress(files.get(f[0]));
            assertEquals(Integer.parseInt(f[1]), plain.length, f[0]);
            assertEquals(f[2], TestFiles.sha256(plain), f[0]);
        }
    }

    @Test
    void bloscDataFromTheReferenceLibraryDecompressesExactly() throws IOException {
        Map<String, byte[]> files = TestFiles.entries("/geff/blosc.zip");
        String[] manifest = TestFiles.manifest(files);
        assertTrue(manifest.length >= 250, "samples: " + manifest.length);
        for (String line : manifest) {
            String[] f = line.split(" ");
            byte[] plain = Blosc.decompress(files.get(f[0]));
            assertEquals(Integer.parseInt(f[1]), plain.length, f[0]);
            assertEquals(f[2], TestFiles.sha256(plain), f[0]);
        }
    }

    @Test
    void zstandardStopsAtTheSizeTheCallerExpects() throws IOException {
        byte[] zeros = TestFiles.entries("/geff/zstd.zip").get("zeros_L3.zst");
        assertEquals(300000, Zstd.decompress(zeros, 0, zeros.length, 300000).length);
        assertThrows(IOException.class, () -> Zstd.decompress(zeros, 0, zeros.length, 299999));
    }

    @Test
    void zstandardRejectsWhatIsNotZstandard() {
        assertThrows(IOException.class, () -> Zstd.decompress("not compressed at all".getBytes()));
        assertThrows(IOException.class, () -> Zstd.decompress(new byte[]{0x28, (byte) 0xB5, 0x2F}));
    }

    /** A decoder that reads a damaged file must say so: no other exception, no endless loop. */
    @Test
    @Timeout(120)
    void damagedZstandardDataEndsInAnIOException() throws IOException {
        Map<String, byte[]> files = TestFiles.entries("/geff/zstd.zip");
        for (String name : new String[]{"text_L3.zst", "text_L19.zst", "four_values_L1.zst", "ids_L-3.zst",
            "quarter_steps_L19.zst"}) {
            byte[] good = files.get(name);
            for (int cut = 1; cut < good.length; cut += 1 + cut / 40) {
                byte[] part = Arrays.copyOf(good, cut);
                assertThrows(IOException.class, () -> Zstd.decompress(part), name + " cut at " + cut);
            }
            for (int i = 0; i < good.length; i += 1 + i / 200) {
                for (int flip : new int[]{0x01, 0x80, 0xFF}) {
                    byte[] bad = good.clone();
                    bad[i] ^= (byte) flip;
                    try {
                        Zstd.decompress(bad, 0, bad.length, 1 << 22);
                    } catch (IOException expected) {
                        // the decoder noticed
                    }
                }
            }
        }
    }

    @Test
    @Timeout(120)
    void damagedBloscDataEndsInAnIOException() throws IOException {
        Map<String, byte[]> files = TestFiles.entries("/geff/blosc.zip");
        for (String name : new String[]{"ids_u8_lz4_s1_b0.blosc", "pos_f8_blosclz_s1_b1024.blosc",
            "frames_i4_zstd_s2_b0.blosc", "pos_f4_zlib_s0_b1024.blosc", "flags_u1_lz4hc_s0_b0.blosc"}) {
            byte[] good = files.get(name);
            assertThrows(IOException.class, () -> Blosc.decompress(Arrays.copyOf(good, 10)), name);
            for (int cut = 16; cut < good.length; cut += 1 + cut / 40) {
                byte[] part = Arrays.copyOf(good, cut);
                try {
                    Blosc.decompress(part, 1 << 22);
                } catch (IOException expected) {
                    // the decoder noticed
                }
            }
            for (int i = 0; i < good.length; i += 1 + i / 200) {
                for (int flip : new int[]{0x01, 0x80, 0xFF}) {
                    byte[] bad = good.clone();
                    bad[i] ^= (byte) flip;
                    try {
                        Blosc.decompress(bad, 1 << 22);
                    } catch (IOException expected) {
                        // the decoder noticed
                    }
                }
            }
        }
    }
}
