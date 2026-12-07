package com.ripple;

import java.io.IOException;
import java.util.zip.DataFormatException;
import java.util.zip.Inflater;

/**
 * Decompression of the Blosc 1 container, which Zarr arrays written by older
 * zarr-python versions and by Java tools use: blocks compressed with LZ4,
 * Zstandard, zlib or BloscLZ, after a byte or bit shuffle. Follows c-blosc 1.21
 * (blosc.c, shuffle.c, blosclz.c). Damaged input ends in an IOException.
 */
final class Blosc {

    private static final int HEADER = 16;
    private static final int MAX_SPLITS = 16;
    private static final int MIN_BUFFERSIZE = 128;
    private static final int BLOSCLZ_MAX_DISTANCE = 8191;
    /** The largest array RIPPLE reads. */
    private static final int MAX_OUTPUT = 1 << 30;

    private Blosc() {
    }

    static byte[] decompress(byte[] src) throws IOException {
        return decompress(src, MAX_OUTPUT);
    }

    /** @param limit the most bytes the caller expects; more than that ends in an IOException */
    static byte[] decompress(byte[] src, long limit) throws IOException {
        try {
            return decode(src, limit);
        } catch (IndexOutOfBoundsException | NegativeArraySizeException | IllegalArgumentException e) {
            throw damaged();
        }
    }

    private static IOException damaged() {
        return new IOException("The Blosc-compressed data is damaged.");
    }

    private static int i32(byte[] b, int p) {
        return (b[p] & 0xFF) | (b[p + 1] & 0xFF) << 8 | (b[p + 2] & 0xFF) << 16 | (b[p + 3] & 0xFF) << 24;
    }

    private static byte[] decode(byte[] src, long limit) throws IOException {
        if (src.length < HEADER) {
            throw damaged();
        }
        int flags = src[2] & 0xFF;
        int typeSize = Math.max(1, src[3] & 0xFF);
        int total = i32(src, 4);
        int blockSize = i32(src, 8);
        int compressed = i32(src, 12);
        if (total < 0 || total > Math.min(limit, MAX_OUTPUT) || blockSize < 0 || blockSize > MAX_OUTPUT
                || compressed < HEADER || compressed > src.length) {
            throw damaged();
        }
        byte[] out = new byte[total];
        if (total == 0) {
            return out;
        }
        if ((flags & 2) != 0) {
            // Stored without compression.
            if (HEADER + total > src.length) {
                throw damaged();
            }
            System.arraycopy(src, HEADER, out, 0, total);
            return out;
        }
        if (blockSize <= 0) {
            throw damaged();
        }
        boolean byteShuffle = (flags & 1) != 0 && typeSize > 1;
        boolean bitShuffle = (flags & 4) != 0;
        boolean dontSplit = (flags & 0x10) != 0;
        int codec = flags >>> 5;
        int blocks = (total + blockSize - 1) / blockSize;
        if (HEADER + 4L * blocks > src.length) {
            throw damaged();
        }
        byte[] block = new byte[Math.min(blockSize, total)];
        for (int b = 0; b < blocks; b++) {
            int size = Math.min(blockSize, total - b * blockSize);
            boolean leftover = size < blockSize;
            int splits = !dontSplit && typeSize <= MAX_SPLITS && size / typeSize >= MIN_BUFFERSIZE && !leftover
                ? typeSize : 1;
            int each = size / splits;
            int p = i32(src, HEADER + 4 * b);
            int filled = 0;
            for (int s = 0; s < splits; s++) {
                if (p < 0 || p + 4 > src.length) {
                    throw damaged();
                }
                int length = i32(src, p);
                p += 4;
                if (length < 0 || p + length > src.length) {
                    throw damaged();
                }
                if (length == each) {
                    System.arraycopy(src, p, block, filled, each);
                } else {
                    inner(codec, src, p, length, block, filled, each);
                }
                p += length;
                filled += each;
            }
            if (filled != size) {
                throw damaged();
            }
            int at = b * blockSize;
            if (byteShuffle) {
                unshuffle(typeSize, size, block, out, at);
            } else if (bitShuffle && size >= typeSize && (size / typeSize) % 8 == 0) {
                bitUnshuffle(typeSize, size, block, out, at);
            } else {
                System.arraycopy(block, 0, out, at, size);
            }
        }
        return out;
    }

    private static void inner(int codec, byte[] src, int from, int length, byte[] out, int to, int size)
            throws IOException {
        switch (codec) {
            case 0:
                if (bloscLz(src, from, length, out, to, size) != size) {
                    throw damaged();
                }
                return;
            case 1:
                if (lz4(src, from, length, out, to, size) != size) {
                    throw damaged();
                }
                return;
            case 3: {
                Inflater inflater = new Inflater();
                try {
                    inflater.setInput(src, from, length);
                    int done = 0;
                    while (done < size) {
                        int n = inflater.inflate(out, to + done, size - done);
                        if (n <= 0) {
                            throw damaged();
                        }
                        done += n;
                    }
                } catch (DataFormatException e) {
                    throw damaged();
                } finally {
                    inflater.end();
                }
                return;
            }
            case 4: {
                byte[] plain = Zstd.decompress(src, from, length, size);
                if (plain.length != size) {
                    throw damaged();
                }
                System.arraycopy(plain, 0, out, to, size);
                return;
            }
            default:
                throw new IOException("The data is compressed with a Blosc codec RIPPLE does not read (Snappy).");
        }
    }

    /** One LZ4 block. Returns the number of bytes written. */
    static int lz4(byte[] src, int from, int length, byte[] out, int to, int size) throws IOException {
        int ip = from;
        int end = from + length;
        int op = to;
        int limit = to + size;
        while (ip < end) {
            int token = src[ip++] & 0xFF;
            int literals = token >>> 4;
            if (literals == 15) {
                int b;
                do {
                    if (ip >= end) {
                        throw damaged();
                    }
                    b = src[ip++] & 0xFF;
                    literals += b;
                } while (b == 255);
            }
            if (ip + literals > end || op + literals > limit) {
                throw damaged();
            }
            System.arraycopy(src, ip, out, op, literals);
            ip += literals;
            op += literals;
            if (ip >= end) {
                break;  // the last sequence has literals only
            }
            if (ip + 2 > end) {
                throw damaged();
            }
            int offset = (src[ip] & 0xFF) | (src[ip + 1] & 0xFF) << 8;
            ip += 2;
            int match = token & 15;
            if (match == 15) {
                int b;
                do {
                    if (ip >= end) {
                        throw damaged();
                    }
                    b = src[ip++] & 0xFF;
                    match += b;
                } while (b == 255);
            }
            match += 4;
            if (offset == 0 || op - offset < to || op + match > limit) {
                throw damaged();
            }
            for (int i = 0; i < match; i++) {
                out[op + i] = out[op - offset + i];
            }
            op += match;
        }
        return op - to;
    }

    /** BloscLZ (a FastLZ variant), as blosclz_decompress in c-blosc 1.21. */
    private static int bloscLz(byte[] src, int from, int length, byte[] out, int to, int size) throws IOException {
        if (length == 0) {
            return 0;
        }
        int ip = from;
        int end = from + length;
        int op = to;
        int limit = to + size;
        int ctrl = src[ip++] & 31;
        while (true) {
            if (ctrl >= 32) {
                int len = (ctrl >>> 5) - 1;
                int ofs = (ctrl & 31) << 8;
                int code;
                if (len == 7 - 1) {
                    do {
                        if (ip + 1 >= end) {
                            throw damaged();
                        }
                        code = src[ip++] & 0xFF;
                        len += code;
                    } while (code == 255);
                } else if (ip + 1 >= end) {
                    throw damaged();
                }
                code = src[ip++] & 0xFF;
                len += 3;
                int ref = op - ofs - code;
                if (code == 255 && ofs == (31 << 8)) {
                    if (ip + 1 >= end) {
                        throw damaged();
                    }
                    ofs = (src[ip] & 0xFF) << 8 | (src[ip + 1] & 0xFF);
                    ip += 2;
                    ref = op - ofs - BLOSCLZ_MAX_DISTANCE;
                }
                if (op + len > limit || ref - 1 < to) {
                    throw damaged();
                }
                if (ip >= end) {
                    break;
                }
                ctrl = src[ip++] & 0xFF;
                ref--;
                for (int i = 0; i < len; i++) {
                    out[op + i] = out[ref + i];
                }
                op += len;
            } else {
                ctrl++;
                if (op + ctrl > limit || ip + ctrl > end) {
                    throw damaged();
                }
                System.arraycopy(src, ip, out, op, ctrl);
                ip += ctrl;
                op += ctrl;
                if (ip >= end) {
                    break;
                }
                ctrl = src[ip++] & 0xFF;
            }
        }
        return op - to;
    }

    /** Byte shuffle undone: the first bytes of all elements come first, then the second bytes, and so on. */
    private static void unshuffle(int typeSize, int size, byte[] in, byte[] out, int to) {
        int elements = size / typeSize;
        for (int j = 0; j < typeSize; j++) {
            int row = j * elements;
            for (int i = 0; i < elements; i++) {
                out[to + i * typeSize + j] = in[row + i];
            }
        }
        int done = elements * typeSize;
        System.arraycopy(in, done, out, to + done, size - done);
    }

    /**
     * Bit shuffle undone (bitshuffle-generic.c): for each byte of the element
     * type and each of its 8 bits there is a row of one bit per element, eight
     * elements to a byte.
     */
    private static void bitUnshuffle(int typeSize, int size, byte[] in, byte[] out, int to) {
        int elements = size / typeSize;
        int rowBytes = elements / 8;
        java.util.Arrays.fill(out, to, to + elements * typeSize, (byte) 0);
        for (int j = 0; j < typeSize; j++) {
            for (int bit = 0; bit < 8; bit++) {
                int row = (j * 8 + bit) * rowBytes;
                for (int g = 0; g < rowBytes; g++) {
                    int packed = in[row + g] & 0xFF;
                    if (packed == 0) {
                        continue;
                    }
                    for (int k = 0; k < 8; k++) {
                        if ((packed >>> k & 1) != 0) {
                            out[to + (g * 8 + k) * typeSize + j] |= (byte) (1 << bit);
                        }
                    }
                }
            }
        }
        int done = elements * typeSize;
        System.arraycopy(in, done, out, to + done, size - done);
    }
}
