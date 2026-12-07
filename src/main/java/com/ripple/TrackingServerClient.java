package com.ripple;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONString;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.net.ConnectException;
import java.net.InetSocketAddress;
import java.net.SocketTimeoutException;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.SelectionKey;
import java.nio.channels.Selector;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * Sends requests to the Python tracking server over its socket: TCP on Windows,
 * a Unix domain socket on macOS and Linux. One request per connection; the
 * server answers with one line of JSON and closes the connection.
 *
 * <p>Requests can be written as the arguments the run_persistent_tracking scripts
 * take ({@code compute_flow --tiff video.tif ...}). {@link #requestFromArgs}
 * turns them into the server's JSON with the same rules as
 * {@code src/main/python/send_command.py}, so both paths send identical requests.
 */
final class TrackingServerClient {

    /** The server closes the connection without a reply only when its process dies. */
    static final String SERVER_STOPPED_MESSAGE =
        "The tracking engine stopped before it finished this request. This usually means "
        + "the computer ran out of memory. Use Tools > Split video into clips to make more, "
        + "shorter clips (or raise Downsample in Advanced Settings), then try again.";

    /** Nothing is listening: the server is not running (or still starting). */
    static final class ServerUnavailableException extends IOException {
        ServerUnavailableException(String message, Throwable cause) {
            super(message, cause);
        }
    }

    private static final int CONNECT_TIMEOUT_MS = 1500;

    private final String host;
    private final int port;
    private final Path socketPath;

    private TrackingServerClient(String host, int port, Path socketPath) {
        this.host = host;
        this.port = port;
        this.socketPath = socketPath;
    }

    static TrackingServerClient tcp(String host, int port) {
        return new TrackingServerClient(host, port, null);
    }

    static TrackingServerClient unix(String socketPath) {
        return new TrackingServerClient(null, 0, Paths.get(socketPath));
    }

    boolean isTcp() {
        return socketPath == null;
    }

    String describe() {
        return isTcp() ? host + ":" + port : socketPath.toString();
    }

    /**
     * Send one request and return the server's reply.
     *
     * @param readTimeoutMs how long to wait for the reply; 0 waits until the server
     *                      answers or exits (long computations can take hours)
     * @throws ServerUnavailableException when no server is listening
     * @throws IOException                when the server dies mid-request, the reply
     *                                    is not JSON, or the wait times out
     */
    JSONObject send(JSONObject request, int readTimeoutMs) throws IOException {
        byte[] payload = (request.toString() + "\n").getBytes(StandardCharsets.UTF_8);
        String reply;
        try (SocketChannel channel = connect()) {
            ByteBuffer out = ByteBuffer.wrap(payload);
            while (out.hasRemaining()) {
                channel.write(out);
            }
            try {
                channel.shutdownOutput();
            } catch (IOException alreadyClosed) {
                // On macOS this fails when the engine has answered and closed already; the reply is still there.
            }
            reply = readReply(channel, readTimeoutMs);
        }
        if (reply.isBlank()) {
            throw new IOException(SERVER_STOPPED_MESSAGE);
        }
        try {
            return new JSONObject(reply);
        } catch (JSONException e) {
            String shown = reply.length() > 300 ? reply.substring(0, 300) + "..." : reply;
            throw new IOException("The tracking engine sent a reply RIPPLE could not read: " + shown, e);
        }
    }

    /** True when the server answers a ping within {@code timeoutMs}. */
    boolean ping(int timeoutMs) {
        try {
            JSONObject reply = send(new JSONObject().put("command", "ping"), timeoutMs);
            return "ok".equals(reply.optString("status"));
        } catch (IOException e) {
            return false;
        }
    }

    /**
     * The user an answering engine runs as: "" for an engine that does not say
     * (older versions), null when no engine answers.
     */
    String pingOwner(int timeoutMs) {
        try {
            JSONObject reply = send(new JSONObject().put("command", "ping"), timeoutMs);
            return "ok".equals(reply.optString("status")) ? reply.optString("user", "") : null;
        } catch (IOException e) {
            return null;
        }
    }

    /**
     * The first of these TCP ports that this user's engine can use: one on
     * which this user's engine already answers, or one nothing listens on. A
     * port on which another user's engine or another program listens is passed
     * over, so that people logged in to one computer each get their own engine
     * and nobody stops somebody else's.
     */
    static int pickTcpPort(String host, int[] candidates, String user) {
        for (int port : candidates) {
            String owner = tcp(host, port).pingOwner(1500);
            if (owner != null) {
                if (owner.isEmpty() || owner.equalsIgnoreCase(user)) {
                    return port;
                }
                continue;
            }
            try (java.net.Socket probe = new java.net.Socket()) {
                probe.connect(new InetSocketAddress(host, port), 500);
                // Something that is not a tracking engine listens here.
            } catch (IOException nothingListens) {
                return port;
            }
        }
        return candidates[0];
    }

    private SocketChannel connect() throws IOException {
        if (isTcp()) {
            SocketChannel channel = SocketChannel.open();
            try {
                channel.socket().connect(new InetSocketAddress(host, port), CONNECT_TIMEOUT_MS);
                return channel;
            } catch (ConnectException | SocketTimeoutException e) {
                channel.close();
                throw new ServerUnavailableException("The tracking engine is not running (" + describe() + ")", e);
            } catch (IOException e) {
                channel.close();
                throw e;
            }
        }
        if (!Files.exists(socketPath)) {
            throw new ServerUnavailableException("The tracking engine is not running (" + describe() + ")", null);
        }
        SocketChannel channel = SocketChannel.open(StandardProtocolFamily.UNIX);
        try {
            channel.connect(UnixDomainSocketAddress.of(socketPath));
            return channel;
        } catch (ConnectException e) {
            // A socket file left behind by a server that exited.
            channel.close();
            throw new ServerUnavailableException("The tracking engine is not running (" + describe() + ")", e);
        } catch (IOException e) {
            channel.close();
            throw e;
        }
    }

    /**
     * Read up to the first newline. A connection reset counts as end of data, so a
     * server killed mid-request reads as an empty reply on every OS.
     */
    private static String readReply(SocketChannel channel, int readTimeoutMs) throws IOException {
        channel.configureBlocking(false);
        ByteArrayOutputStream received = new ByteArrayOutputStream();
        ByteBuffer buffer = ByteBuffer.allocate(64 * 1024);
        long deadline = readTimeoutMs > 0 ? System.nanoTime() + readTimeoutMs * 1_000_000L : 0;
        try (Selector selector = Selector.open()) {
            channel.register(selector, SelectionKey.OP_READ);
            while (true) {
                long waitMs = 0;  // 0 = wait without a limit
                if (readTimeoutMs > 0) {
                    waitMs = (deadline - System.nanoTime()) / 1_000_000L;
                    if (waitMs <= 0) {
                        throw new SocketTimeoutException(
                            "The tracking engine did not answer within " + (readTimeoutMs / 1000) + " s");
                    }
                }
                selector.select(waitMs);
                selector.selectedKeys().clear();
                if (Thread.currentThread().isInterrupted()) {
                    throw new InterruptedIOException("Request to the tracking engine was interrupted");
                }
                buffer.clear();
                int n;
                try {
                    n = channel.read(buffer);
                } catch (IOException reset) {
                    break;
                }
                if (n < 0) {
                    break;
                }
                for (int i = 0; i < n; i++) {
                    byte b = buffer.get(i);
                    if (b == '\n') {
                        return received.toString(StandardCharsets.UTF_8).trim();
                    }
                    received.write(b);
                }
            }
        }
        return received.toString(StandardCharsets.UTF_8).trim();
    }

    // ------------------------------------------------------------------------
    // Script-style arguments -> server request (mirror of send_command.py)
    // ------------------------------------------------------------------------

    private static final Map<String, String> COMMAND_NAMES = Map.of(
        "track_seed", "propagate_track",
        "track_anchors", "optimize_track");

    private static final Map<String, String> PARAM_NAMES = Map.of(
        "tiff", "video_path",
        "output_dir", "output_path",
        "flow_method", "method",
        "working_width", "target_width",
        "working_height", "target_height",
        "dis_downsample_factor", "downsample_factor");

    private static final Map<String, String> FLOW_COMMANDS = Map.of(
        "dis", "compute_dis_flow",
        "dis_fast", "compute_dis_fast_flow");

    private static final Pattern INTEGER = Pattern.compile("[+-]?\\d+");
    private static final Pattern DECIMAL = Pattern.compile("[+-]?(\\d+\\.?\\d*|\\.\\d+)([eE][+-]?\\d+)?");
    private static final Pattern CLIP_TOKEN = Pattern.compile("_f\\d+-\\d+_");

    /** A float that stays a float in JSON (org.json would write 15.0 as 15). */
    static final class PyFloat extends Number implements JSONString {
        private final double value;

        PyFloat(double value) {
            this.value = value;
        }

        @Override
        public String toJSONString() {
            return Double.toString(value);
        }

        @Override
        public int intValue() {
            return (int) value;
        }

        @Override
        public long longValue() {
            return (long) value;
        }

        @Override
        public float floatValue() {
            return (float) value;
        }

        @Override
        public double doubleValue() {
            return value;
        }

        @Override
        public String toString() {
            return toJSONString();
        }
    }

    /**
     * Build the server request for script-style arguments: {@code args.get(0)} is
     * the command, then {@code --name value} pairs. Same rules as send_command.py:
     * names lose their dashes and some are renamed (tiff becomes video_path, ...),
     * values become booleans, integers or floats when they look like one,
     * compute_flow is routed to the handler for its flow method, load_flow finds
     * the newest cached flow file, and anchor files are read into the request.
     */
    static JSONObject requestFromArgs(List<String> args) throws IOException {
        if (args == null || args.isEmpty()) {
            throw new IllegalArgumentException("missing command");
        }
        JSONObject request = new JSONObject();
        request.put("command", COMMAND_NAMES.getOrDefault(args.get(0), args.get(0)));
        int i = 1;
        while (i < args.size()) {
            String arg = args.get(i);
            if (!arg.startsWith("--")) {
                i++;
                continue;
            }
            String key = arg.substring(2).replace('-', '_');
            if (key.equals("tcp") || key.equals("use_tcp") || key.equals("unix") || key.equals("use_unix")) {
                i++;
                continue;
            }
            if (key.equals("tcp_host") || key.equals("tcp_port") || key.equals("socket_path") || key.equals("socket")) {
                i += 2;
                continue;
            }
            key = PARAM_NAMES.getOrDefault(key, key);
            if (i + 1 < args.size() && !args.get(i + 1).startsWith("--")) {
                // A video named 007.tif or true.tif keeps its name: names and paths are text.
                request.put(key, isText(key) ? args.get(i + 1) : parseValue(args.get(i + 1)));
                i += 2;
            } else {
                request.put(key, true);
                i++;
            }
        }

        if ("compute_flow".equals(request.getString("command"))) {
            String method = String.valueOf(request.opt("method") == null ? "dis" : request.opt("method"));
            if (!FLOW_COMMANDS.containsKey(method)) {
                throw new IOException("Unknown flow method '" + method + "'. Use dis or dis_fast.");
            }
            request.put("command", FLOW_COMMANDS.get(method));
        }
        if ("load_flow".equals(request.getString("command")) && !request.has("flow_path")) {
            request.put("flow_path", newestCachedFlow(request));
        }
        if (request.has("anchors")) {
            JSONArray anchors = readJsonArray(String.valueOf(request.get("anchors")), "anchors file must contain a non-empty array", null);
            request.put("anchors", anchors);
        }
        if (request.has("anchors_bundle")) {
            Object bundlePath = request.remove("anchors_bundle");
            JSONArray tracks = readJsonArray(String.valueOf(bundlePath),
                "anchors bundle must contain a non-empty 'tracks' array", "tracks");
            request.put("tracks", tracks);
        }
        return request;
    }

    /** Keys whose values are names or paths and are never read as numbers or booleans. */
    static boolean isText(String key) {
        return key.equals("video_name") || key.equals("method") || key.equals("correction_method")
            || key.equals("anchors") || key.equals("anchors_bundle") || key.endsWith("_path")
            || key.endsWith("_dir") || key.equals("tiff") || key.equals("input") || key.equals("output");
    }

    /** Same conversion as send_command.py: true/false, then int, then float, else text. */
    static Object parseValue(String value) {
        if (value.equalsIgnoreCase("true")) {
            return true;
        }
        if (value.equalsIgnoreCase("false")) {
            return false;
        }
        if (INTEGER.matcher(value).matches()) {
            try {
                return Long.parseLong(value);
            } catch (NumberFormatException tooBig) {
                return value;
            }
        }
        if (DECIMAL.matcher(value).matches()) {
            return new PyFloat(Double.parseDouble(value));
        }
        return value;
    }

    private static String newestCachedFlow(JSONObject request) throws IOException {
        Object outputPath = request.opt("output_path");
        Object videoPath = request.opt("video_path");
        Object videoNameValue = request.opt("video_name");
        String method = String.valueOf(request.opt("method") == null ? "dis" : request.opt("method"));
        String videoName = videoNameValue == null || Boolean.FALSE.equals(videoNameValue) ? "" : String.valueOf(videoNameValue);
        if (videoName.isEmpty() && videoPath instanceof String && !((String) videoPath).isEmpty()) {
            String base = Paths.get((String) videoPath).getFileName().toString();
            int dot = base.lastIndexOf('.');
            videoName = dot > 0 ? base.substring(0, dot) : base;
        }
        if (outputPath == null || Boolean.FALSE.equals(outputPath) || String.valueOf(outputPath).isEmpty() || videoName.isEmpty()) {
            throw new IOException("load_flow requires --flow-path OR (--output-dir and --video-name/--tiff)");
        }
        File dir = new File(String.valueOf(outputPath));
        if (!dir.isDirectory()) {
            throw new IOException("--output-dir must be a directory for load_flow inference: " + outputPath);
        }
        String prefix = videoName + "_" + method;
        List<File> candidates = new ArrayList<>();
        File[] files = dir.listFiles();
        if (files != null) {
            for (File f : files) {
                if (f.getName().startsWith(prefix) && f.getName().endsWith("_optical_flow.npz") && f.isFile()) {
                    candidates.add(f);
                }
            }
        }
        Object w = request.opt("target_width");
        Object h = request.opt("target_height");
        if (isTruthyNumber(w) && isTruthyNumber(h)) {
            String tag = "_" + ((Number) w).longValue() + "x" + ((Number) h).longValue() + "_";
            List<File> tagged = new ArrayList<>();
            for (File f : candidates) {
                if (f.getName().contains(tag)) {
                    tagged.add(f);
                }
            }
            if (!tagged.isEmpty()) {
                candidates = tagged;
            }
        }
        Object start = request.opt("frame_start");
        Object end = request.opt("frame_end");
        List<File> kept = new ArrayList<>();
        if (start instanceof Number && end instanceof Number) {
            String token = "_f" + ((Number) start).longValue() + "-" + ((Number) end).longValue() + "_";
            for (File f : candidates) {
                if (f.getName().contains(token)) {
                    kept.add(f);
                }
            }
        } else {
            for (File f : candidates) {
                if (!CLIP_TOKEN.matcher(f.getName()).find()) {
                    kept.add(f);
                }
            }
        }
        if (kept.isEmpty()) {
            throw new IOException("No cached flow files found for method=" + method + " in " + outputPath
                + ". Compute flow first or pass --flow-path explicitly.");
        }
        kept.sort(Comparator.comparingLong(File::lastModified).reversed());
        return kept.get(0).getPath();
    }

    private static boolean isTruthyNumber(Object value) {
        return value instanceof Number && ((Number) value).doubleValue() != 0;
    }

    private static JSONArray readJsonArray(String path, String emptyMessage, String field) throws IOException {
        String text = Files.readString(Paths.get(path), StandardCharsets.UTF_8);
        Object parsed;
        try {
            parsed = new org.json.JSONTokener(text).nextValue();
        } catch (JSONException e) {
            throw new IOException(e.getMessage(), e);
        }
        if (field != null && parsed instanceof JSONObject) {
            parsed = ((JSONObject) parsed).opt(field);
        }
        if (!(parsed instanceof JSONArray) || ((JSONArray) parsed).isEmpty()) {
            throw new IOException(emptyMessage);
        }
        return (JSONArray) parsed;
    }

    /** Lower-case OS name helper kept here so tests can reason about transports. */
    static boolean isWindows() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
    }
}
