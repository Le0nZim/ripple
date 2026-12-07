package com.ripple;

import java.io.IOException;
import java.util.Arrays;

/**
 * Zstandard decompression (RFC 8878). RIPPLE needs it to read GEFF files,
 * whose arrays the reference writer compresses with Zstandard; there is no
 * decoder in the Java library. Decoding only, without dictionaries.
 *
 * Every read is checked: damaged input ends in an IOException.
 */
final class Zstd {

    private static final long MAGIC = 0xFD2FB528L;
    private static final int MAX_BLOCK = 128 * 1024;
    /** A frame larger than this is not something RIPPLE reads (arrays of tracking results). */
    private static final long MAX_OUTPUT = Integer.MAX_VALUE - 8;

    private Zstd() {
    }

    static byte[] decompress(byte[] src) throws IOException {
        return decompress(src, 0, src.length);
    }

    static byte[] decompress(byte[] src, int offset, int length) throws IOException {
        return decompress(src, offset, length, MAX_OUTPUT);
    }

    /** @param limit the most bytes the caller expects; more than that ends in an IOException */
    static byte[] decompress(byte[] src, int offset, int length, long limit) throws IOException {
        if (offset < 0 || length < 0 || offset + length > src.length) {
            throw damaged();
        }
        try {
            Output out = new Output(Math.min(limit, MAX_OUTPUT));
            int p = offset;
            int end = offset + length;
            while (p < end) {
                if (end - p < 4) {
                    throw damaged();
                }
                long magic = u32(src, p);
                if (magic == MAGIC) {
                    p = new Frame(src, end, out).decode(p + 4);
                } else if ((magic & 0xFFFFFFF0L) == 0x184D2A50L) {
                    // A skippable frame: its size and that many bytes of something else.
                    if (end - p < 8) {
                        throw damaged();
                    }
                    long skip = 8 + u32(src, p + 4);
                    if (skip > end - p) {
                        throw damaged();
                    }
                    p += (int) skip;
                } else {
                    throw new IOException("The data is not Zstandard-compressed.");
                }
            }
            return out.toArray();
        } catch (IndexOutOfBoundsException | NegativeArraySizeException | IllegalArgumentException e) {
            throw damaged();
        }
    }

    private static IOException damaged() {
        return new IOException("The Zstandard-compressed data is damaged.");
    }

    private static long u32(byte[] b, int p) {
        return (b[p] & 0xFFL) | (b[p + 1] & 0xFFL) << 8 | (b[p + 2] & 0xFFL) << 16 | (b[p + 3] & 0xFFL) << 24;
    }

    /** Index of the highest set bit; -1 for 0. */
    private static int highBit(int v) {
        return 31 - Integer.numberOfLeadingZeros(v);
    }

    /** The decompressed bytes so far; matches copy from it. */
    private static final class Output {
        byte[] data = new byte[1 << 16];
        int size;
        final long limit;

        Output(long limit) {
            this.limit = limit;
        }

        void ensure(int more) throws IOException {
            long need = (long) size + more;
            if (need > limit) {
                throw new IOException("The Zstandard-compressed data is larger than expected.");
            }
            if (need > data.length) {
                data = Arrays.copyOf(data, (int) Math.min(Integer.MAX_VALUE - 8, Math.max(need, data.length * 2L)));
            }
        }

        void write(byte[] src, int from, int length) throws IOException {
            ensure(length);
            System.arraycopy(src, from, data, size, length);
            size += length;
        }

        byte[] toArray() {
            return Arrays.copyOf(data, size);
        }
    }

    /** Bits of a byte range read as one little-endian number; positions below 0 read as 0. */
    private static long bits(byte[] d, int base, int length, int position, int count) {
        if (count <= 0) {
            return 0;
        }
        int shift = 0;
        if (position < 0) {
            shift = -position;
            count -= shift;
            position = 0;
            if (count <= 0) {
                return 0;
            }
        }
        int first = position >>> 3;
        long v = 0;
        for (int i = 0; i < 8 && first + i < length; i++) {
            v |= (d[base + first + i] & 0xFFL) << (8 * i);
        }
        v >>>= position & 7;
        v &= (1L << count) - 1;
        return v << shift;
    }

    /** A bitstream read from its end towards its start (RFC 8878, section 4.1). */
    private static final class Backward {
        final byte[] d;
        final int base;
        final int length;
        /** Bits not yet read; negative once more was read than the stream holds. */
        int left;

        Backward(byte[] d, int base, int length) throws IOException {
            if (length <= 0 || base < 0 || base + length > d.length || d[base + length - 1] == 0) {
                throw damaged();
            }
            this.d = d;
            this.base = base;
            this.length = length;
            // The highest set bit of the last byte marks the end; the bits below it are data.
            this.left = (length - 1) * 8 + highBit(d[base + length - 1] & 0xFF);
        }

        long read(int count) {
            left -= count;
            return bits(d, base, length, left, count);
        }

        long peek(int count) {
            return bits(d, base, length, left - count, count);
        }
    }

    /** A bitstream read forwards, lowest bit first (FSE table descriptions). */
    private static final class Forward {
        final byte[] d;
        final int base;
        final int length;
        int position;

        Forward(byte[] d, int base, int length) {
            this.d = d;
            this.base = base;
            this.length = length;
        }

        int read(int count) throws IOException {
            if (position + count > length * 8) {
                throw damaged();
            }
            int v = (int) bits(d, base, length, position, count);
            position += count;
            return v;
        }

        int bytesUsed() {
            return (position + 7) >>> 3;
        }
    }

    /** An FSE decoding table (RFC 8878, section 4.1.1). */
    private static final class Fse {
        final int log;
        final int[] symbol;
        final int[] bits;
        final int[] base;

        /** Table from normalized counts; -1 is the "less than 1" probability. */
        Fse(int log, int[] counts, int symbols) throws IOException {
            this.log = log;
            int size = 1 << log;
            symbol = new int[size];
            bits = new int[size];
            base = new int[size];
            int[] next = new int[symbols];
            int high = size - 1;
            for (int s = 0; s < symbols; s++) {
                if (counts[s] == -1) {
                    if (high < 0) {
                        throw damaged();
                    }
                    symbol[high--] = s;
                    next[s] = 1;
                } else {
                    next[s] = counts[s];
                }
            }
            int step = (size >> 1) + (size >> 3) + 3;
            int mask = size - 1;
            int position = 0;
            for (int s = 0; s < symbols; s++) {
                for (int i = 0; i < counts[s]; i++) {
                    symbol[position] = s;
                    do {
                        position = (position + step) & mask;
                    } while (position > high);
                }
            }
            if (position != 0) {
                throw damaged();
            }
            for (int i = 0; i < size; i++) {
                int n = next[symbol[i]]++;
                bits[i] = log - highBit(n);
                base[i] = (n << bits[i]) - size;
            }
        }

        /** A table that always gives one symbol (the RLE mode of a sequence table). */
        Fse(int only) {
            log = 0;
            symbol = new int[]{only};
            bits = new int[]{0};
            base = new int[]{0};
        }

        /** Reads a table description (section 4.1.1) and tells how many bytes it took in {@code used[0]}. */
        static Fse read(byte[] d, int from, int end, int maxLog, int maxSymbol, int[] used) throws IOException {
            Forward in = new Forward(d, from, end - from);
            int log = 5 + in.read(4);
            if (log > maxLog) {
                throw damaged();
            }
            int remaining = 1 << log;
            int[] counts = new int[maxSymbol + 1];
            int s = 0;
            while (remaining > 0 && s <= maxSymbol) {
                int count = highBit(remaining + 1) + 1;
                int value = in.read(count);
                int lowerMask = (1 << (count - 1)) - 1;
                int threshold = (1 << count) - 1 - (remaining + 1);
                if ((value & lowerMask) < threshold) {
                    in.position--;
                    value &= lowerMask;
                } else if (value > lowerMask) {
                    value -= threshold;
                }
                int probability = value - 1;
                remaining -= Math.abs(probability);
                counts[s++] = probability;
                if (probability == 0) {
                    int repeat = in.read(2);
                    while (true) {
                        for (int i = 0; i < repeat && s <= maxSymbol; i++) {
                            counts[s++] = 0;
                        }
                        if (repeat != 3) {
                            break;
                        }
                        repeat = in.read(2);
                    }
                }
            }
            if (remaining != 0) {
                throw damaged();
            }
            used[0] = in.bytesUsed();
            return new Fse(log, counts, s);
        }
    }

    private static final int[] LL_BASE = new int[36];
    private static final int[] LL_BITS = new int[36];
    private static final int[] ML_BASE = new int[53];
    private static final int[] ML_BITS = new int[53];

    static {
        int[] llExtra = {1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        int value = 16;
        for (int code = 0; code < 36; code++) {
            if (code < 16) {
                LL_BASE[code] = code;
            } else {
                LL_BASE[code] = value;
                LL_BITS[code] = llExtra[code - 16];
                value += 1 << LL_BITS[code];
            }
        }
        int[] mlExtra = {1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        value = 35;
        for (int code = 0; code < 53; code++) {
            if (code < 32) {
                ML_BASE[code] = code + 3;
            } else {
                ML_BASE[code] = value;
                ML_BITS[code] = mlExtra[code - 32];
                value += 1 << ML_BITS[code];
            }
        }
    }

    private static final int[] LL_DEFAULT = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
    private static final int[] ML_DEFAULT = {1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
    private static final int[] OF_DEFAULT = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        -1, -1, -1, -1, -1};

    /** One frame: its blocks share the repeat offsets and the last Huffman and FSE tables. */
    private static final class Frame {
        final byte[] src;
        final int end;
        final Output out;
        int frameStart;
        final int[] repeat = {1, 4, 8};
        int[] huffSymbol;
        int[] huffBits;
        int huffLog;
        Fse llTable;
        Fse ofTable;
        Fse mlTable;
        byte[] literals = new byte[MAX_BLOCK];
        int literalCount;

        Frame(byte[] src, int end, Output out) {
            this.src = src;
            this.end = end;
            this.out = out;
        }

        int decode(int p) throws IOException {
            need(p, 1);
            int descriptor = src[p++] & 0xFF;
            boolean single = (descriptor & 0x20) != 0;
            boolean checksum = (descriptor & 4) != 0;
            if ((descriptor & 8) != 0) {
                throw damaged();
            }
            if (!single) {
                need(p, 1);
                p++;  // the window size: the whole output is kept anyway
            }
            int dictionaryBytes = new int[]{0, 1, 2, 4}[descriptor & 3];
            need(p, dictionaryBytes);
            for (int i = 0; i < dictionaryBytes; i++) {
                if (src[p + i] != 0) {
                    throw new IOException("The Zstandard-compressed data needs a dictionary, which RIPPLE does not have.");
                }
            }
            p += dictionaryBytes;
            int sizeFlag = descriptor >>> 6;
            int sizeBytes = sizeFlag == 0 ? (single ? 1 : 0) : sizeFlag == 1 ? 2 : sizeFlag == 2 ? 4 : 8;
            need(p, sizeBytes);
            p += sizeBytes;  // the content size is not needed: the blocks say how much there is
            frameStart = out.size;
            while (true) {
                need(p, 3);
                int header = (src[p] & 0xFF) | (src[p + 1] & 0xFF) << 8 | (src[p + 2] & 0xFF) << 16;
                p += 3;
                boolean last = (header & 1) != 0;
                int type = (header >>> 1) & 3;
                int size = header >>> 3;
                if (size > MAX_BLOCK) {
                    throw damaged();
                }
                if (type == 0) {
                    need(p, size);
                    out.write(src, p, size);
                    p += size;
                } else if (type == 1) {
                    need(p, 1);
                    out.ensure(size);
                    Arrays.fill(out.data, out.size, out.size + size, src[p]);
                    out.size += size;
                    p++;
                } else if (type == 2) {
                    need(p, size);
                    block(p, p + size);
                    p += size;
                } else {
                    throw damaged();
                }
                if (last) {
                    break;
                }
            }
            if (checksum) {
                need(p, 4);
                p += 4;
            }
            return p;
        }

        private void need(int p, int count) throws IOException {
            if (count < 0 || p < 0 || p + count > end) {
                throw damaged();
            }
        }

        /** A compressed block: literals, then the sequences that say how to mix them with matches. */
        private void block(int p, int blockEnd) throws IOException {
            p = readLiterals(p, blockEnd);
            if (p >= blockEnd) {
                throw damaged();
            }
            int count = src[p++] & 0xFF;
            if (count == 0) {
                if (p != blockEnd) {
                    throw damaged();
                }
                out.write(literals, 0, literalCount);
                return;
            }
            if (count >= 128) {
                if (count < 255) {
                    require(p < blockEnd);
                    count = ((count - 128) << 8) + (src[p++] & 0xFF);
                } else {
                    require(p + 1 < blockEnd);
                    count = (src[p] & 0xFF) + ((src[p + 1] & 0xFF) << 8) + 0x7F00;
                    p += 2;
                }
            }
            require(p < blockEnd);
            int modes = src[p++] & 0xFF;
            if ((modes & 3) != 0) {
                throw damaged();
            }
            int[] position = {p};
            llTable = table(modes >>> 6, llTable, LL_DEFAULT, 6, 9, 35, position, blockEnd);
            ofTable = table((modes >>> 4) & 3, ofTable, OF_DEFAULT, 5, 8, 31, position, blockEnd);
            mlTable = table((modes >>> 2) & 3, mlTable, ML_DEFAULT, 6, 9, 52, position, blockEnd);
            p = position[0];
            require(p < blockEnd);

            Backward in = new Backward(src, p, blockEnd - p);
            int blockStart = out.size;
            int ll = (int) in.read(llTable.log);
            int of = (int) in.read(ofTable.log);
            int ml = (int) in.read(mlTable.log);
            int literal = 0;
            for (int i = 0; i < count; i++) {
                int ofCode = ofTable.symbol[of];
                int mlCode = mlTable.symbol[ml];
                int llCode = llTable.symbol[ll];
                if (ofCode > 31 || mlCode > 52 || llCode > 35) {
                    throw damaged();
                }
                long offsetValue = (1L << ofCode) + in.read(ofCode);
                int matchLength = ML_BASE[mlCode] + (int) in.read(ML_BITS[mlCode]);
                int literalLength = LL_BASE[llCode] + (int) in.read(LL_BITS[llCode]);
                if (i + 1 < count) {
                    ll = llTable.base[ll] + (int) in.read(llTable.bits[ll]);
                    ml = mlTable.base[ml] + (int) in.read(mlTable.bits[ml]);
                    of = ofTable.base[of] + (int) in.read(ofTable.bits[of]);
                }
                if (in.left < 0) {
                    throw damaged();
                }
                long offset;
                if (offsetValue > 3) {
                    offset = offsetValue - 3;
                    repeat[2] = repeat[1];
                    repeat[1] = repeat[0];
                    repeat[0] = (int) Math.min(offset, Integer.MAX_VALUE);
                } else {
                    int index = (int) offsetValue + (literalLength == 0 ? 1 : 0);
                    if (index == 1) {
                        offset = repeat[0];
                    } else {
                        offset = index < 4 ? repeat[index - 1] : repeat[0] - 1;
                        if (index > 2) {
                            repeat[2] = repeat[1];
                        }
                        repeat[1] = repeat[0];
                        repeat[0] = (int) offset;
                    }
                }
                if (literal + literalLength > literalCount) {
                    throw damaged();
                }
                out.write(literals, literal, literalLength);
                literal += literalLength;
                if (offset <= 0 || offset > out.size - frameStart
                        || (long) out.size - blockStart + matchLength > MAX_BLOCK) {
                    throw damaged();
                }
                out.ensure(matchLength);
                int from = out.size - (int) offset;
                byte[] data = out.data;
                for (int k = 0; k < matchLength; k++) {
                    data[out.size + k] = data[from + k];
                }
                out.size += matchLength;
            }
            if (in.left != 0) {
                throw damaged();
            }
            out.write(literals, literal, literalCount - literal);
        }

        private void require(boolean condition) throws IOException {
            if (!condition) {
                throw damaged();
            }
        }

        /** The table of one of the three sequence codes, by its mode (section 3.1.1.3.2.1). */
        private Fse table(int mode, Fse previous, int[] standard, int standardLog, int maxLog, int maxSymbol,
                          int[] position, int blockEnd) throws IOException {
            switch (mode) {
                case 0:
                    return new Fse(standardLog, standard, standard.length);
                case 1:
                    require(position[0] < blockEnd);
                    int only = src[position[0]++] & 0xFF;
                    require(only <= maxSymbol);
                    return new Fse(only);
                case 2:
                    int[] used = new int[1];
                    Fse read = Fse.read(src, position[0], blockEnd, maxLog, maxSymbol, used);
                    position[0] += used[0];
                    return read;
                default:
                    if (previous == null) {
                        throw damaged();
                    }
                    return previous;
            }
        }

        /** Fills {@code literals} from the literals section and returns where it ends (section 3.1.1.3.1). */
        private int readLiterals(int p, int blockEnd) throws IOException {
            require(p < blockEnd);
            int b0 = src[p] & 0xFF;
            int type = b0 & 3;
            int format = (b0 >>> 2) & 3;
            int regenerated;
            int compressed = 0;
            int header;
            int streams = 1;
            if (type < 2) {
                if (format == 1) {
                    require(p + 1 < blockEnd);
                    regenerated = (b0 >>> 4) | (src[p + 1] & 0xFF) << 4;
                    header = 2;
                } else if (format == 3) {
                    require(p + 2 < blockEnd);
                    regenerated = (b0 >>> 4) | (src[p + 1] & 0xFF) << 4 | (src[p + 2] & 0xFF) << 12;
                    header = 3;
                } else {
                    regenerated = b0 >>> 3;
                    header = 1;
                }
            } else {
                header = format < 2 ? 3 : format + 2;
                require(p + header <= blockEnd);
                long v = 0;
                for (int i = 0; i < header; i++) {
                    v |= (src[p + i] & 0xFFL) << (8 * i);
                }
                int sizeBits = format < 2 ? 10 : format == 2 ? 14 : 18;
                regenerated = (int) ((v >>> 4) & ((1L << sizeBits) - 1));
                compressed = (int) ((v >>> (4 + sizeBits)) & ((1L << sizeBits) - 1));
                streams = format == 0 ? 1 : 4;
            }
            if (regenerated > MAX_BLOCK) {
                throw damaged();
            }
            p += header;
            literalCount = regenerated;
            if (type == 0) {
                require(p + regenerated <= blockEnd);
                System.arraycopy(src, p, literals, 0, regenerated);
                return p + regenerated;
            }
            if (type == 1) {
                require(p < blockEnd);
                Arrays.fill(literals, 0, regenerated, src[p]);
                return p + 1;
            }
            require(p + compressed <= blockEnd);
            int streamsStart = p;
            if (type == 2) {
                streamsStart = readHuffmanTable(p, p + compressed);
            } else if (huffSymbol == null) {
                throw damaged();
            }
            int streamsEnd = p + compressed;
            if (streams == 1) {
                huffmanStream(streamsStart, streamsEnd - streamsStart, 0, regenerated);
            } else {
                require(streamsEnd - streamsStart >= 6);
                int s1 = (src[streamsStart] & 0xFF) | (src[streamsStart + 1] & 0xFF) << 8;
                int s2 = (src[streamsStart + 2] & 0xFF) | (src[streamsStart + 3] & 0xFF) << 8;
                int s3 = (src[streamsStart + 4] & 0xFF) | (src[streamsStart + 5] & 0xFF) << 8;
                int data = streamsStart + 6;
                int s4 = streamsEnd - data - s1 - s2 - s3;
                require(s4 > 0);
                int each = (regenerated + 3) / 4;
                require(3 * each <= regenerated);
                huffmanStream(data, s1, 0, each);
                huffmanStream(data + s1, s2, each, each);
                huffmanStream(data + s1 + s2, s3, 2 * each, each);
                huffmanStream(data + s1 + s2 + s3, s4, 3 * each, regenerated - 3 * each);
            }
            return streamsEnd;
        }

        private void huffmanStream(int from, int length, int to, int count) throws IOException {
            Backward in = new Backward(src, from, length);
            for (int i = 0; i < count; i++) {
                int index = (int) in.peek(huffLog);
                literals[to + i] = (byte) huffSymbol[index];
                in.left -= huffBits[index];
            }
            if (in.left != 0) {
                throw damaged();
            }
        }

        /** Reads a Huffman tree description (section 4.2.1) and returns where the streams start. */
        private int readHuffmanTable(int p, int limit) throws IOException {
            require(p < limit);
            int head = src[p++] & 0xFF;
            int[] weights = new int[256];
            int count;
            if (head >= 128) {
                count = head - 127;
                require(p + (count + 1) / 2 <= limit);
                for (int i = 0; i < count; i++) {
                    int b = src[p + i / 2] & 0xFF;
                    weights[i] = (i & 1) == 0 ? b >>> 4 : b & 15;
                }
                p += (count + 1) / 2;
            } else {
                require(p + head <= limit && head > 0);
                int[] used = new int[1];
                Fse table = Fse.read(src, p, p + head, 6, 255, used);
                Backward in = new Backward(src, p + used[0], head - used[0]);
                int a = (int) in.read(table.log);
                int b = (int) in.read(table.log);
                count = 0;
                // Two states take turns; the stream ends when one of them reads past its start.
                while (true) {
                    require(count < 254);
                    weights[count++] = table.symbol[a];
                    a = table.base[a] + (int) in.read(table.bits[a]);
                    if (in.left < 0) {
                        weights[count++] = table.symbol[b];
                        break;
                    }
                    require(count < 254);
                    weights[count++] = table.symbol[b];
                    b = table.base[b] + (int) in.read(table.bits[b]);
                    if (in.left < 0) {
                        weights[count++] = table.symbol[a];
                        break;
                    }
                }
                p += head;
            }
            // The last weight is not stored: the weights add up to a power of two.
            int sum = 0;
            for (int i = 0; i < count; i++) {
                require(weights[i] <= 11);
                sum += weights[i] > 0 ? 1 << (weights[i] - 1) : 0;
            }
            require(sum > 0);
            int log = highBit(sum) + 1;
            int rest = (1 << log) - sum;
            require(log <= 11 && Integer.bitCount(rest) == 1);
            weights[count++] = highBit(rest) + 1;

            int size = 1 << log;
            int[] symbols = new int[size];
            int[] lengths = new int[size];
            int position = 0;
            // Codes go to the symbols from the lowest weight up, in symbol order within a weight.
            for (int weight = 1; weight <= log; weight++) {
                int span = 1 << (weight - 1);
                for (int s = 0; s < count; s++) {
                    if (weights[s] == weight) {
                        require(position + span <= size);
                        Arrays.fill(symbols, position, position + span, s);
                        Arrays.fill(lengths, position, position + span, log + 1 - weight);
                        position += span;
                    }
                }
            }
            require(position == size);
            huffSymbol = symbols;
            huffBits = lengths;
            huffLog = log;
            return p;
        }
    }
}
