package com.ripple;

import org.json.JSONObject;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.DisabledOnOs;
import org.junit.jupiter.api.condition.OS;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.net.InetSocketAddress;
import java.net.SocketTimeoutException;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class TrackingServerClientTest {

    /** How a fake server answers one connection. */
    private enum Reply { PONG, CLOSE_WITHOUT_REPLY, NEVER }

    /** Accept one connection on {@code server}, read the request, then answer. */
    private static Thread serveOnce(ServerSocketChannel server, Reply reply, AtomicReference<String> received) {
        Thread thread = new Thread(() -> {
            try (SocketChannel client = server.accept()) {
                ByteBuffer buffer = ByteBuffer.allocate(4096);
                StringBuilder text = new StringBuilder();
                while (client.read(buffer) > 0 || text.indexOf("\n") < 0) {
                    buffer.flip();
                    text.append(StandardCharsets.UTF_8.decode(buffer));
                    buffer.clear();
                    if (text.indexOf("\n") >= 0) {
                        break;
                    }
                }
                received.set(text.toString().trim());
                if (reply == Reply.PONG) {
                    client.write(ByteBuffer.wrap("{\"status\":\"ok\",\"message\":\"pong\"}\n".getBytes(StandardCharsets.UTF_8)));
                } else if (reply == Reply.NEVER) {
                    Thread.sleep(5_000);
                }
            } catch (Exception ignored) {
                // The test decides what counts as success.
            }
        });
        thread.setDaemon(true);
        thread.start();
        return thread;
    }

    private static ServerSocketChannel tcpServer() throws IOException {
        ServerSocketChannel server = ServerSocketChannel.open();
        server.bind(new InetSocketAddress("127.0.0.1", 0));
        return server;
    }

    private static int port(ServerSocketChannel server) throws IOException {
        return ((InetSocketAddress) server.getLocalAddress()).getPort();
    }

    @Test
    void tcpRequestGetsTheServersReply() throws Exception {
        try (ServerSocketChannel server = tcpServer()) {
            AtomicReference<String> received = new AtomicReference<>();
            serveOnce(server, Reply.PONG, received);
            JSONObject reply = TrackingServerClient.tcp("127.0.0.1", port(server))
                .send(new JSONObject().put("command", "ping"), 5_000);
            assertEquals("pong", reply.getString("message"));
            assertEquals("ping", new JSONObject(received.get()).getString("command"));
        }
    }

    @Test
    void serverThatDiesMidRequestReportsLikelyOutOfMemory() throws Exception {
        try (ServerSocketChannel server = tcpServer()) {
            serveOnce(server, Reply.CLOSE_WITHOUT_REPLY, new AtomicReference<>());
            IOException e = assertThrows(IOException.class, () -> TrackingServerClient.tcp("127.0.0.1", port(server))
                .send(new JSONObject().put("command", "compute_dis_flow"), 0));
            assertEquals(TrackingServerClient.SERVER_STOPPED_MESSAGE, e.getMessage());
        }
    }

    @Test
    void nothingListeningMeansServerUnavailable() throws Exception {
        int freePort;
        try (ServerSocketChannel probe = tcpServer()) {
            freePort = port(probe);
        }
        TrackingServerClient client = TrackingServerClient.tcp("127.0.0.1", freePort);
        assertThrows(TrackingServerClient.ServerUnavailableException.class,
            () -> client.send(new JSONObject().put("command", "ping"), 1_000));
        assertFalse(client.ping(1_000));
    }

    @Test
    void slowReplyTimesOut() throws Exception {
        try (ServerSocketChannel server = tcpServer()) {
            serveOnce(server, Reply.NEVER, new AtomicReference<>());
            assertThrows(SocketTimeoutException.class, () -> TrackingServerClient.tcp("127.0.0.1", port(server))
                .send(new JSONObject().put("command", "status"), 300));
        }
    }

    @Test
    void interruptCancelsAWaitWithoutTimeout() throws Exception {
        try (ServerSocketChannel server = tcpServer()) {
            serveOnce(server, Reply.NEVER, new AtomicReference<>());
            AtomicReference<Throwable> thrown = new AtomicReference<>();
            CountDownLatch done = new CountDownLatch(1);
            Thread caller = new Thread(() -> {
                try {
                    TrackingServerClient.tcp("127.0.0.1", port(server)).send(new JSONObject().put("command", "x"), 0);
                } catch (Throwable t) {
                    thrown.set(t);
                } finally {
                    done.countDown();
                }
            });
            caller.start();
            Thread.sleep(300);
            caller.interrupt();
            assertTrue(done.await(5, TimeUnit.SECONDS), "interrupt did not end the wait");
            assertInstanceOf(IOException.class, thrown.get());
        }
    }

    @Test
    @DisabledOnOs(OS.WINDOWS)
    void unixSocketRequestAndStaleSocketFile(@TempDir Path dir) throws Exception {
        Path socket = dir.resolve("s.sock");
        TrackingServerClient client = TrackingServerClient.unix(socket.toString());
        assertThrows(TrackingServerClient.ServerUnavailableException.class,
            () -> client.send(new JSONObject().put("command", "ping"), 1_000));

        try (ServerSocketChannel server = ServerSocketChannel.open(StandardProtocolFamily.UNIX)) {
            server.bind(UnixDomainSocketAddress.of(socket));
            serveOnce(server, Reply.PONG, new AtomicReference<>());
            assertTrue(client.ping(5_000));
        }
        // The server is gone but its socket file is still there.
        assertTrue(Files.exists(socket));
        assertThrows(TrackingServerClient.ServerUnavailableException.class,
            () -> client.send(new JSONObject().put("command", "ping"), 1_000));
    }

    /**
     * A request and a reply far larger than the socket buffers (8 KB on macOS) arrive
     * whole, over the transport RIPPLE uses on this OS.
     */
    @Test
    void largeRequestAndReplyArriveWhole(@TempDir Path dir) throws Exception {
        boolean windows = System.getProperty("os.name", "").toLowerCase().startsWith("windows");
        String big = "neuron α ".repeat(30_000);  // about 300 KB of UTF-8
        Path socket = dir.resolve("s.sock");
        try (ServerSocketChannel server = windows ? tcpServer() : ServerSocketChannel.open(StandardProtocolFamily.UNIX)) {
            if (!windows) {
                server.bind(UnixDomainSocketAddress.of(socket));
            }
            AtomicReference<String> received = new AtomicReference<>();
            Thread peer = new Thread(() -> {
                try (SocketChannel connection = server.accept()) {
                    ByteArrayOutputStream request = new ByteArrayOutputStream();
                    ByteBuffer buffer = ByteBuffer.allocate(4096);
                    while (connection.read(buffer) >= 0) {  // until the client ends its request
                        request.write(buffer.array(), 0, buffer.position());
                        buffer.clear();
                    }
                    received.set(request.toString(StandardCharsets.UTF_8).trim());
                    ByteBuffer reply = ByteBuffer.wrap((new JSONObject().put("status", "ok").put("echo", big) + "\n")
                        .getBytes(StandardCharsets.UTF_8));
                    while (reply.hasRemaining()) {
                        connection.write(reply);
                    }
                } catch (IOException ignored) {
                    // The assertions below report what went wrong.
                }
            });
            peer.setDaemon(true);
            peer.start();
            TrackingServerClient client = windows
                ? TrackingServerClient.tcp("127.0.0.1", port(server))
                : TrackingServerClient.unix(socket.toString());
            JSONObject reply = client.send(new JSONObject().put("command", "optimize_tracks").put("tracks", big), 30_000);
            assertEquals(big, reply.getString("echo"));
            assertEquals(big, new JSONObject(received.get()).getString("tracks"));
        }
    }

    @Test
    void scriptArgumentsBecomeTheServersRequest() throws Exception {
        JSONObject request = TrackingServerClient.requestFromArgs(List.of(
            "compute_flow", "--tiff", "C:\\Lab Data\\video (1).tif", "--flow-method", "dis",
            "--dis-downsample-factor", "1", "--blob-radius", "3.0", "--save-to-disk", "true",
            "--working-width", "1536", "--crop-detection"));
        assertEquals("compute_dis_flow", request.getString("command"));
        assertEquals("C:\\Lab Data\\video (1).tif", request.getString("video_path"));
        assertEquals(1L, request.get("downsample_factor"));
        assertEquals(1536L, request.get("target_width"));
        assertEquals(Boolean.TRUE, request.get("save_to_disk"));
        assertEquals(Boolean.TRUE, request.get("crop_detection"));
        // Floats must stay floats on the wire (org.json would write 3.0 as 3).
        assertTrue(request.toString().contains("\"blob_radius\":3.0"), request.toString());
        assertEquals("propagate_track", TrackingServerClient.requestFromArgs(List.of("track_seed")).getString("command"));
        assertEquals("compute_dis_flow", TrackingServerClient.requestFromArgs(
            List.of("compute_flow", "--tiff", "v.tif")).getString("command"));
        assertEquals("compute_dis_fast_flow", TrackingServerClient.requestFromArgs(
            List.of("compute_flow", "--flow-method", "dis_fast")).getString("command"));
        for (String removed : List.of("raft", "locotrack", "trackpy")) {
            IOException error = assertThrows(IOException.class, () -> TrackingServerClient.requestFromArgs(
                List.of("compute_flow", "--flow-method", removed)));
            assertTrue(error.getMessage().contains("Use dis or dis_fast"), error.getMessage());
        }
    }

    @Test
    void loadFlowPicksTheNewestMatchingCache(@TempDir Path dir) throws Exception {
        Path older = Files.createFile(dir.resolve("v_dis_100x50_ds1_optical_flow.npz"));
        Path newer = Files.createFile(dir.resolve("v_dis_100x50_ds2_optical_flow.npz"));
        Path clip = Files.createFile(dir.resolve("v_dis_100x50_f0-9_ds1_optical_flow.npz"));
        assertTrue(older.toFile().setLastModified(1_000_000L));
        assertTrue(newer.toFile().setLastModified(2_000_000L));
        JSONObject full = TrackingServerClient.requestFromArgs(List.of("load_flow", "--tiff", "/data/v.tif",
            "--output-dir", dir.toString(), "--flow-method", "dis", "--working-width", "100", "--working-height", "50"));
        assertEquals(newer.toString(), full.getString("flow_path"));
        JSONObject clipRequest = TrackingServerClient.requestFromArgs(List.of("load_flow", "--tiff", "/data/v.tif",
            "--output-dir", dir.toString(), "--flow-method", "dis", "--frame-start", "0", "--frame-end", "9"));
        assertEquals(clip.toString(), clipRequest.getString("flow_path"));
        IOException none = assertThrows(IOException.class, () -> TrackingServerClient.requestFromArgs(List.of(
            "load_flow", "--tiff", "/data/v.tif", "--output-dir", dir.toString(), "--flow-method", "dis_fast")));
        assertTrue(none.getMessage().startsWith("No cached flow files found"), none.getMessage());
    }
}
