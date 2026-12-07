package com.ripple;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.zip.CRC32C;
import java.util.zip.GZIPInputStream;
import java.util.zip.InflaterInputStream;

/**
 * A numeric array read whole from a Zarr folder (format version 2 or 3):
 * integers, floating-point numbers and booleans, in chunks or in shards,
 * compressed with Zstandard, Blosc, gzip, zlib or LZ4. This is what the GEFF
 * tracking format stores its detections and links in. Text and structured
 * arrays are not read.
 */
final class ZarrArray {

    /** The largest array, chunk or description file RIPPLE reads. */
    private static final long MAX_BYTES = 1L << 30;
    private static final int MAX_JSON = 64 << 20;
    private static final long MAX_CHUNKS = 1_000_000;

    final int[] shape;
    /** 'i' whole numbers, 'u' whole numbers without a sign, 'f' floating point, 'b' true or false. */
    final char kind;
    final int itemSize;
    /** The values in row order, each little-endian. */
    private final byte[] data;

    private ZarrArray(int[] shape, char kind, int itemSize, byte[] data) {
        this.shape = shape;
        this.kind = kind;
        this.itemSize = itemSize;
        this.data = data;
    }

    int length() {
        return data.length / itemSize;
    }

    long longAt(int index) {
        if (kind == 'f') {
            return Math.round(doubleAt(index));
        }
        long v = raw(index);
        if (kind == 'i') {
            int shift = 64 - 8 * itemSize;
            v = (v << shift) >> shift;
        }
        return v;
    }

    double doubleAt(int index) {
        long v = raw(index);
        if (kind == 'f') {
            return itemSize == 4 ? Float.intBitsToFloat((int) v) : Double.longBitsToDouble(v);
        }
        if (kind == 'u' && itemSize == 8 && v < 0) {
            return (v >>> 1) * 2.0 + (v & 1);
        }
        return longAt(index);
    }

    boolean isWholeNumbers() {
        return kind != 'f';
    }

    private long raw(int index) {
        int p = index * itemSize;
        long v = 0;
        for (int k = itemSize - 1; k >= 0; k--) {
            v = v << 8 | (data[p + k] & 0xFFL);
        }
        return v;
    }

    // ------------------------------------------------------------------
    // Folders
    // ------------------------------------------------------------------

    static boolean isArray(File folder) {
        if (new File(folder, ".zarray").isFile()) {
            return true;
        }
        File v3 = new File(folder, "zarr.json");
        if (!v3.isFile()) {
            return false;
        }
        try {
            return "array".equals(json(v3).optString("node_type"));
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * The attributes of a Zarr group or array: an empty object when it has
     * none, null when the folder is not part of a Zarr store.
     */
    static JSONObject attributes(File folder) throws IOException {
        File v3 = new File(folder, "zarr.json");
        if (v3.isFile()) {
            JSONObject attributes = json(v3).optJSONObject("attributes");
            return attributes != null ? attributes : new JSONObject();
        }
        File v2 = new File(folder, ".zattrs");
        if (v2.isFile()) {
            return json(v2);
        }
        if (new File(folder, ".zgroup").isFile() || new File(folder, ".zarray").isFile()) {
            return new JSONObject();
        }
        return null;
    }

    private static JSONObject json(File file) throws IOException {
        if (file.length() > MAX_JSON) {
            throw new IOException(file.getName() + " in " + file.getParentFile().getName() + " is too large to read.");
        }
        try {
            return new JSONObject(new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8));
        } catch (JSONException e) {
            throw new IOException(file.getName() + " in " + file.getParentFile().getName() + " is damaged.");
        }
    }

    // ------------------------------------------------------------------
    // Reading
    // ------------------------------------------------------------------

    static ZarrArray read(File folder) throws IOException {
        try {
            File v3 = new File(folder, "zarr.json");
            if (v3.isFile()) {
                JSONObject meta = json(v3);
                if ("array".equals(meta.optString("node_type"))) {
                    return new Reader(folder).readV3(meta);
                }
            }
            File v2 = new File(folder, ".zarray");
            if (v2.isFile()) {
                return new Reader(folder).readV2(json(v2));
            }
        } catch (JSONException | ArithmeticException | IndexOutOfBoundsException | NegativeArraySizeException e) {
            throw new IOException("The array " + folder.getName() + " is described in a way RIPPLE cannot read.");
        } catch (OutOfMemoryError e) {
            throw new IOException("The array " + folder.getName() + " is too large for the memory RIPPLE has.");
        }
        throw new IOException(folder.getName() + " is not a Zarr array.");
    }

    /** What turns the bytes of one stored chunk back into values. */
    private static final class Codecs {
        /** Axis orders the values were rearranged by before storing, first to last. */
        final List<int[]> transposes = new ArrayList<>();
        boolean bigEndian;
        /** The configuration of a shard (a chunk that holds smaller chunks and their index), or null. */
        JSONObject sharding;
        /** Compression and checksums, in the order they were applied. */
        final List<JSONObject> onBytes = new ArrayList<>();
    }

    private static final class Reader {
        final File folder;
        char kind;
        int itemSize;
        byte[] fill;

        Reader(File folder) {
            this.folder = folder;
        }

        private IOException damaged() {
            return new IOException("The array " + folder.getName() + " is damaged.");
        }

        private IOException unsupported(String what) {
            return new IOException("The array " + folder.getName() + " " + what + ", which RIPPLE does not read.");
        }

        // ---------------- version 2 ----------------

        ZarrArray readV2(JSONObject meta) throws IOException {
            int[] shape = ints(meta.getJSONArray("shape"));
            int[] chunks = ints(meta.getJSONArray("chunks"));
            Object dtype = meta.get("dtype");
            if (!(dtype instanceof String) || ((String) dtype).length() < 3) {
                throw unsupported("holds values of a kind (" + dtype + ")");
            }
            String d = (String) dtype;
            kind = d.charAt(1);
            try {
                itemSize = Integer.parseInt(d.substring(2));
            } catch (NumberFormatException e) {
                itemSize = 0;
            }
            checkType(d);
            JSONArray filters = meta.optJSONArray("filters");
            if (filters != null && filters.length() > 0) {
                throw unsupported("uses the filter " + filters.getJSONObject(0).optString("id", "?"));
            }
            Codecs codecs = new Codecs();
            codecs.bigEndian = d.charAt(0) == '>';
            if ("F".equals(meta.optString("order", "C")) && shape.length > 1) {
                int[] reversed = new int[shape.length];
                for (int i = 0; i < reversed.length; i++) {
                    reversed[i] = reversed.length - 1 - i;
                }
                codecs.transposes.add(reversed);
            }
            JSONObject compressor = meta.optJSONObject("compressor");
            if (compressor != null) {
                JSONObject codec = new JSONObject();
                codec.put("name", "v2:" + compressor.optString("id"));
                codecs.onBytes.add(codec);
            }
            fill = fillBytes(meta.opt("fill_value"));
            String separator = meta.optString("dimension_separator", ".");
            return readChunks(shape, chunks, codecs, "", separator);
        }

        // ---------------- version 3 ----------------

        ZarrArray readV3(JSONObject meta) throws IOException {
            int[] shape = ints(meta.getJSONArray("shape"));
            Object type = meta.get("data_type");
            String name = type instanceof String ? (String) type : String.valueOf(type);
            switch (name) {
                case "bool":
                    kind = 'b';
                    itemSize = 1;
                    break;
                case "int8": case "int16": case "int32": case "int64":
                    kind = 'i';
                    itemSize = Integer.parseInt(name.substring(3)) / 8;
                    break;
                case "uint8": case "uint16": case "uint32": case "uint64":
                    kind = 'u';
                    itemSize = Integer.parseInt(name.substring(4)) / 8;
                    break;
                case "float32": case "float64":
                    kind = 'f';
                    itemSize = Integer.parseInt(name.substring(5)) / 8;
                    break;
                default:
                    throw unsupported("holds values of a kind (" + name + ")");
            }
            JSONObject grid = meta.getJSONObject("chunk_grid");
            if (!"regular".equals(grid.optString("name"))) {
                throw unsupported("is divided into chunks in the way called " + grid.optString("name"));
            }
            int[] chunks = ints(grid.getJSONObject("configuration").getJSONArray("chunk_shape"));
            Codecs codecs = codecs(meta.getJSONArray("codecs"));
            fill = fillBytes(meta.opt("fill_value"));
            JSONObject keys = meta.optJSONObject("chunk_key_encoding");
            String encoding = keys != null ? keys.optString("name", "default") : "default";
            JSONObject keyConfiguration = keys != null ? keys.optJSONObject("configuration") : null;
            boolean plain = "v2".equals(encoding);
            String separator = keyConfiguration != null && keyConfiguration.has("separator")
                ? keyConfiguration.getString("separator") : plain ? "." : "/";
            return readChunks(shape, chunks, codecs, plain ? "" : "c", separator);
        }

        private Codecs codecs(JSONArray list) throws IOException {
            Codecs out = new Codecs();
            boolean toBytes = false;
            for (int i = 0; i < list.length(); i++) {
                Object entry = list.get(i);
                JSONObject codec = entry instanceof JSONObject ? (JSONObject) entry
                    : new JSONObject().put("name", String.valueOf(entry));
                String name = codec.optString("name");
                JSONObject configuration = codec.optJSONObject("configuration");
                switch (name) {
                    case "transpose": {
                        Object order = configuration != null ? configuration.opt("order") : null;
                        if (toBytes || !(order instanceof JSONArray)) {
                            throw damaged();
                        }
                        out.transposes.add(ints((JSONArray) order));
                        break;
                    }
                    case "bytes":
                    case "endian":
                        out.bigEndian = configuration != null && "big".equals(configuration.optString("endian"));
                        toBytes = true;
                        break;
                    case "sharding_indexed":
                        if (configuration == null || toBytes) {
                            throw damaged();
                        }
                        out.sharding = configuration;
                        toBytes = true;
                        break;
                    default:
                        if (!toBytes) {
                            throw unsupported("is stored with " + name);
                        }
                        out.onBytes.add(codec);
                }
            }
            if (!toBytes) {
                throw damaged();
            }
            return out;
        }

        // ---------------- both versions ----------------

        private void checkType(String dtype) throws IOException {
            boolean known = kind == 'b' && itemSize == 1
                || (kind == 'i' || kind == 'u') && (itemSize == 1 || itemSize == 2 || itemSize == 4 || itemSize == 8)
                || kind == 'f' && (itemSize == 4 || itemSize == 8);
            if (!known) {
                throw unsupported("holds values of a kind (" + dtype + ")");
            }
        }

        private int[] ints(JSONArray a) throws IOException {
            int[] out = new int[a.length()];
            for (int i = 0; i < out.length; i++) {
                long v = a.getLong(i);
                if (v < 0 || v > Integer.MAX_VALUE) {
                    throw damaged();
                }
                out[i] = (int) v;
            }
            return out;
        }

        private long bytesOf(int[] shape) throws IOException {
            long n = itemSize;
            for (int s : shape) {
                n = Math.multiplyExact(n, (long) s);
                if (n > MAX_BYTES) {
                    throw new IOException("The array " + folder.getName() + " is larger than RIPPLE reads.");
                }
            }
            return n;
        }

        /** The bytes of one element that stands for "nothing stored here", or null for zeros. */
        private byte[] fillBytes(Object value) {
            long bits;
            if (value instanceof Boolean) {
                bits = (Boolean) value ? 1 : 0;
            } else if (kind == 'f') {
                double v;
                if (value instanceof Number) {
                    v = ((Number) value).doubleValue();
                } else if ("NaN".equals(value)) {
                    v = Double.NaN;
                } else if ("Infinity".equals(value)) {
                    v = Double.POSITIVE_INFINITY;
                } else if ("-Infinity".equals(value)) {
                    v = Double.NEGATIVE_INFINITY;
                } else {
                    return null;
                }
                bits = itemSize == 4 ? Float.floatToRawIntBits((float) v) : Double.doubleToRawLongBits(v);
            } else if (value instanceof Number) {
                bits = value instanceof java.math.BigInteger ? ((java.math.BigInteger) value).longValue()
                    : ((Number) value).longValue();
            } else {
                return null;
            }
            byte[] out = new byte[itemSize];
            boolean zero = true;
            for (int k = 0; k < itemSize; k++) {
                out[k] = (byte) (bits >>> (8 * k));
                zero &= out[k] == 0;
            }
            return zero ? null : out;
        }

        private byte[] filled(int bytes) {
            byte[] out = new byte[bytes];
            if (fill != null) {
                for (int p = 0; p < bytes; p += itemSize) {
                    System.arraycopy(fill, 0, out, p, itemSize);
                }
            }
            return out;
        }

        private ZarrArray readChunks(int[] shape, int[] chunks, Codecs codecs, String prefix, String separator)
                throws IOException {
            if (chunks.length != shape.length || separator.isEmpty()) {
                throw damaged();
            }
            byte[] data = filled((int) bytesOf(shape));
            int[] count = new int[shape.length];
            long total = 1;
            for (int d = 0; d < shape.length; d++) {
                if (chunks[d] <= 0) {
                    throw damaged();
                }
                count[d] = (shape[d] + chunks[d] - 1) / chunks[d];
                total *= count[d];
            }
            if (total > MAX_CHUNKS) {
                throw unsupported("is divided into " + total + " chunks");
            }
            bytesOf(chunks);
            int[] index = new int[shape.length];
            int[] origin = new int[shape.length];
            for (long n = 0; n < total; n++) {
                StringBuilder key = new StringBuilder(prefix);
                for (int d = 0; d < index.length; d++) {
                    if (key.length() > 0) {
                        key.append(separator);
                    }
                    key.append(index[d]);
                    origin[d] = index[d] * chunks[d];
                }
                if (index.length == 0 && prefix.isEmpty()) {
                    key.append('0');
                }
                File file = new File(folder, key.toString().replace('/', File.separatorChar));
                if (file.isFile()) {
                    if (file.length() > MAX_BYTES) {
                        throw new IOException("The array " + folder.getName() + " is larger than RIPPLE reads.");
                    }
                    byte[] chunk = decode(Files.readAllBytes(file.toPath()), codecs, chunks, 0);
                    copy(chunk, chunks, data, shape, origin);
                }
                for (int d = index.length - 1; d >= 0; d--) {
                    if (++index[d] < count[d]) {
                        break;
                    }
                    index[d] = 0;
                }
            }
            return new ZarrArray(shape, kind, itemSize, data);
        }

        /** The values of one chunk in row order, little-endian, from its stored bytes. */
        private byte[] decode(byte[] stored, Codecs codecs, int[] shape, int depth) throws IOException {
            int bytes = (int) bytesOf(shape);
            byte[] b = stored;
            for (int i = codecs.onBytes.size() - 1; i >= 0; i--) {
                b = undo(codecs.onBytes.get(i), b, bytes);
            }
            // The shape the values had when they were turned into bytes.
            int[] storedShape = shape;
            for (int[] order : codecs.transposes) {
                storedShape = permuted(storedShape, order);
            }
            if (codecs.sharding != null) {
                if (depth > 2) {
                    throw damaged();
                }
                b = shard(b, codecs.sharding, storedShape, depth);
            } else {
                if (b.length < bytes) {
                    throw damaged();
                }
                if (codecs.bigEndian && itemSize > 1) {
                    b = Arrays.copyOf(b, bytes);
                    for (int p = 0; p < bytes; p += itemSize) {
                        for (int k = 0; k < itemSize / 2; k++) {
                            byte t = b[p + k];
                            b[p + k] = b[p + itemSize - 1 - k];
                            b[p + itemSize - 1 - k] = t;
                        }
                    }
                }
            }
            for (int i = codecs.transposes.size() - 1; i >= 0; i--) {
                int[] before = shape;
                for (int k = 0; k < i; k++) {
                    before = permuted(before, codecs.transposes.get(k));
                }
                b = untranspose(b, before, codecs.transposes.get(i));
            }
            return b;
        }

        private int[] permuted(int[] shape, int[] order) throws IOException {
            if (order.length != shape.length) {
                throw damaged();
            }
            boolean[] seen = new boolean[order.length];
            int[] out = new int[shape.length];
            for (int i = 0; i < order.length; i++) {
                if (order[i] >= order.length || seen[order[i]]) {
                    throw damaged();
                }
                seen[order[i]] = true;
                out[i] = shape[order[i]];
            }
            return out;
        }

        /** Values stored as transpose(a, order), put back in the order of a (whose shape is given). */
        private byte[] untranspose(byte[] stored, int[] shape, int[] order) throws IOException {
            int[] storedShape = permuted(shape, order);
            int n = shape.length;
            int[] storedStride = new int[n];
            int stride = itemSize;
            for (int i = n - 1; i >= 0; i--) {
                storedStride[i] = stride;
                stride *= storedShape[i];
            }
            // Moving one step along axis order[i] of a is one step along axis i of what is stored.
            int[] step = new int[n];
            for (int i = 0; i < n; i++) {
                step[order[i]] = storedStride[i];
            }
            byte[] out = new byte[stride];
            int[] index = new int[n];
            int from = 0;
            for (int to = 0; to < out.length; to += itemSize) {
                System.arraycopy(stored, from, out, to, itemSize);
                for (int d = n - 1; d >= 0; d--) {
                    from += step[d];
                    if (++index[d] < shape[d]) {
                        break;
                    }
                    from -= step[d] * shape[d];
                    index[d] = 0;
                }
            }
            return out;
        }

        private byte[] undo(JSONObject codec, byte[] b, int expected) throws IOException {
            String name = codec.optString("name").toLowerCase(Locale.ROOT);
            boolean v2 = name.startsWith("v2:");
            if (v2) {
                name = name.substring(3);
            } else if (name.startsWith("numcodecs.")) {
                name = name.substring("numcodecs.".length());
            }
            // A shard is larger than the values it holds by its index only.
            long limit = Math.min(MAX_BYTES, 2L * expected + (1 << 20));
            switch (name) {
                case "zstd":
                    return Zstd.decompress(b, 0, b.length, limit);
                case "blosc":
                    return Blosc.decompress(b, limit);
                case "gzip":
                    return inflate(new GZIPInputStream(new ByteArrayInputStream(b)), limit);
                case "zlib":
                    return inflate(new InflaterInputStream(new ByteArrayInputStream(b)), limit);
                case "lz4": {
                    // numcodecs writes the size of the values first, then one LZ4 block.
                    if (b.length < 4) {
                        throw damaged();
                    }
                    int size = (b[0] & 0xFF) | (b[1] & 0xFF) << 8 | (b[2] & 0xFF) << 16 | (b[3] & 0xFF) << 24;
                    if (size < 0 || size > limit) {
                        throw damaged();
                    }
                    byte[] out = new byte[size];
                    if (Blosc.lz4(b, 4, b.length - 4, out, 0, size) != size) {
                        throw damaged();
                    }
                    return out;
                }
                case "crc32c": {
                    if (b.length < 4) {
                        throw damaged();
                    }
                    CRC32C crc = new CRC32C();
                    crc.update(b, 0, b.length - 4);
                    long stored = (b[b.length - 4] & 0xFFL) | (b[b.length - 3] & 0xFFL) << 8
                        | (b[b.length - 2] & 0xFFL) << 16 | (b[b.length - 1] & 0xFFL) << 24;
                    if (crc.getValue() != stored) {
                        throw damaged();
                    }
                    return Arrays.copyOf(b, b.length - 4);
                }
                default:
                    throw unsupported("is compressed with " + name);
            }
        }

        private byte[] inflate(InputStream in, long limit) throws IOException {
            try (InputStream stream = in) {
                byte[] out = stream.readNBytes((int) Math.min(Integer.MAX_VALUE - 8, limit + 1));
                if (out.length > limit) {
                    throw damaged();
                }
                return out;
            } catch (java.util.zip.ZipException | java.io.EOFException e) {
                throw damaged();
            }
        }

        /** The values of a shard: smaller chunks, each stored by the shard's own codecs, and an index of them. */
        private byte[] shard(byte[] b, JSONObject configuration, int[] shape, int depth) throws IOException {
            int[] inner = ints(configuration.getJSONArray("chunk_shape"));
            if (inner.length != shape.length) {
                throw damaged();
            }
            int[] count = new int[shape.length];
            int chunks = 1;
            for (int d = 0; d < shape.length; d++) {
                if (inner[d] <= 0 || shape[d] % inner[d] != 0) {
                    throw damaged();
                }
                count[d] = shape[d] / inner[d];
                chunks = Math.multiplyExact(chunks, count[d]);
            }
            Codecs innerCodecs = codecs(configuration.getJSONArray("codecs"));
            Codecs indexCodecs = codecs(configuration.getJSONArray("index_codecs"));
            if (indexCodecs.sharding != null || !indexCodecs.transposes.isEmpty()) {
                throw damaged();
            }
            int indexBytes = Math.multiplyExact(chunks, 16);
            for (JSONObject codec : indexCodecs.onBytes) {
                if (!"crc32c".equals(codec.optString("name"))) {
                    throw unsupported("keeps the index of its shards compressed");
                }
                indexBytes += 4;
            }
            if (indexBytes > b.length) {
                throw damaged();
            }
            boolean atStart = "start".equals(configuration.optString("index_location", "end"));
            byte[] index = atStart ? Arrays.copyOf(b, indexBytes)
                : Arrays.copyOfRange(b, b.length - indexBytes, b.length);
            for (int i = indexCodecs.onBytes.size() - 1; i >= 0; i--) {
                index = undo(indexCodecs.onBytes.get(i), index, chunks * 16);
            }
            byte[] out = filled((int) bytesOf(shape));
            int[] at = new int[shape.length];
            int[] origin = new int[shape.length];
            for (int n = 0; n < chunks; n++) {
                long offset = u64(index, n * 16, indexCodecs.bigEndian);
                long length = u64(index, n * 16 + 8, indexCodecs.bigEndian);
                if (offset != -1 || length != -1) {
                    if (offset < 0 || length < 0 || offset + length > b.length) {
                        throw damaged();
                    }
                    for (int d = 0; d < at.length; d++) {
                        origin[d] = at[d] * inner[d];
                    }
                    byte[] part = Arrays.copyOfRange(b, (int) offset, (int) (offset + length));
                    copy(decode(part, innerCodecs, inner, depth + 1), inner, out, shape, origin);
                }
                for (int d = at.length - 1; d >= 0; d--) {
                    if (++at[d] < count[d]) {
                        break;
                    }
                    at[d] = 0;
                }
            }
            return out;
        }

        private static long u64(byte[] b, int p, boolean bigEndian) {
            long v = 0;
            for (int k = 0; k < 8; k++) {
                v = v << 8 | (b[bigEndian ? p + k : p + 7 - k] & 0xFFL);
            }
            return v;
        }

        /** Copies the part of a chunk that lies inside the array to its place (both in row order). */
        private void copy(byte[] chunk, int[] chunkShape, byte[] array, int[] shape, int[] origin) throws IOException {
            int n = shape.length;
            if (chunk.length < bytesOf(chunkShape)) {
                throw damaged();
            }
            if (n == 0) {
                System.arraycopy(chunk, 0, array, 0, itemSize);
                return;
            }
            int row = Math.min(chunkShape[n - 1], shape[n - 1] - origin[n - 1]) * itemSize;
            if (row <= 0) {
                return;
            }
            int[] index = new int[n - 1];
            long rows = 1;
            for (int d = 0; d < n - 1; d++) {
                rows *= chunkShape[d];
            }
            for (long r = 0; r < rows; r++) {
                boolean inside = true;
                long from = 0;
                long to = 0;
                for (int d = 0; d < n - 1; d++) {
                    int position = origin[d] + index[d];
                    inside &= position < shape[d];
                    from = from * chunkShape[d] + index[d];
                    to = to * shape[d] + position;
                }
                if (inside) {
                    System.arraycopy(chunk, (int) (from * chunkShape[n - 1] * itemSize), array,
                        (int) ((to * shape[n - 1] + origin[n - 1]) * itemSize), row);
                }
                for (int d = n - 2; d >= 0; d--) {
                    if (++index[d] < chunkShape[d]) {
                        break;
                    }
                    index[d] = 0;
                }
            }
        }
    }
}
