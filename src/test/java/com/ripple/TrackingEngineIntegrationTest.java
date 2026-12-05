package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import java.io.File;
import java.io.IOException;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Drives the real Python tracking engine through {@link TrackingServerClient},
 * with the same script-style commands RIPPLE sends. Runs only when
 * RIPPLE_ENGINE_PYTHON names a Python that has the engine's packages, e.g.
 * {@code RIPPLE_ENGINE_PYTHON=$CONDA_PREFIX/bin/python mvn test}.
 */
@EnabledIfEnvironmentVariable(named = "RIPPLE_ENGINE_PYTHON", matches = ".+")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class TrackingEngineIntegrationTest {

    private static Process engine;
    private static TrackingServerClient client;
    private static Path work;
    private static Path video;
    private static File engineLog;

    @BeforeAll
    static void startEngine() throws Exception {
        String python = System.getenv("RIPPLE_ENGINE_PYTHON");
        // A space and parentheses in the folder name, like real downloads ("ripple-main (1)").
        work = Files.createTempDirectory("ripple engine (it) ");
        video = work.resolve("blob video.tif");
        run(python, "-c",
            "import numpy as np, sys, tifffile\n"
            + "yy, xx = np.mgrid[:64, :80]\n"
            + "v = np.stack([255 * np.exp(-((xx - 20 - 2 * t) ** 2 + (yy - 32) ** 2) / 30.0) for t in range(24)])\n"
            + "tifffile.imwrite(sys.argv[1], v.astype(np.uint8), imagej=True)\n",
            video.toString());

        int port;
        try (ServerSocket probe = new ServerSocket(0)) {
            port = probe.getLocalPort();
        }
        File server = new File("src/main/python/tracking_server.py").getAbsoluteFile();
        engineLog = work.resolve("engine.log").toFile();
        ProcessBuilder pb = new ProcessBuilder(python, server.getPath(),
            "--tcp-host", "127.0.0.1", "--tcp-port", String.valueOf(port), "--mode", "cpu", "--device", "cpu");
        pb.redirectErrorStream(true);
        pb.redirectOutput(engineLog);
        pb.environment().put("PYTHONIOENCODING", "utf-8");
        engine = pb.start();
        client = TrackingServerClient.tcp("127.0.0.1", port);
        long deadline = System.currentTimeMillis() + 180_000;
        while (!client.ping(2_000)) {
            assertTrue(engine.isAlive(), "engine exited during startup:\n" + log());
            assertTrue(System.currentTimeMillis() < deadline, "engine did not start:\n" + log());
            Thread.sleep(500);
        }
    }

    @AfterAll
    static void stopEngine() throws Exception {
        if (engine != null && engine.isAlive()) {
            engine.destroyForcibly();
            engine.waitFor(30, TimeUnit.SECONDS);
        }
    }

    private static String log() {
        try {
            return Files.readString(engineLog.toPath(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "(no log)";
        }
    }

    private static void run(String... command) throws Exception {
        Process p = new ProcessBuilder(command).redirectErrorStream(true).start();
        String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(0, p.waitFor(), out);
    }

    private static JSONObject command(String... args) throws IOException {
        JSONObject reply = client.send(TrackingServerClient.requestFromArgs(List.of(args)), 0);
        assertEquals("ok", reply.optString("status"), () -> reply + "\n" + log());
        return reply;
    }

    @Test
    @Order(1)
    void statusReportsTheEngine() throws Exception {
        JSONObject status = client.send(new JSONObject().put("command", "status"), 5_000);
        assertEquals("cpu", status.getString("execution_mode"));
        assertFalse(status.getString("python").isEmpty());
        assertFalse(status.getBoolean("busy"));
    }

    @Test
    @Order(2)
    void computesAndReloadsClipFlow() throws Exception {
        JSONObject flow = command("compute_flow", "--tiff", video.toString(), "--frame-start", "2",
            "--frame-end", "20", "--output-dir", work.toString(), "--video-name", "blob video",
            "--flow-method", "dis", "--dis-downsample-factor", "1", "--working-width", "80",
            "--working-height", "64", "--save-to-disk", "true", "--force-recompute", "true");
        assertEquals(new JSONArray("[18, 64, 80, 2]").toString(), flow.getJSONArray("shape").toString());
        command("clear_memory");
        // No --flow-path: the newest cached clip file is found from the folder.
        JSONObject loaded = command("load_flow", "--tiff", video.toString(), "--frame-start", "2",
            "--frame-end", "20", "--output-dir", work.toString(), "--video-name", "blob video",
            "--flow-method", "dis", "--working-width", "80", "--working-height", "64");
        assertEquals(new JSONArray("[18, 64, 80, 2]").toString(), loaded.getJSONArray("shape").toString());
    }

    @Test
    @Order(3)
    void tracksFromASeedAndFromAnchors() throws Exception {
        command("track_seed", "--tiff", video.toString(), "--frame-start", "2", "--frame-end", "20",
            "--output-dir", work.toString(), "--video-name", "blob video", "--seed-x", "24",
            "--seed-y", "32", "--seed-frame", "2");
        JSONObject seeded = new JSONObject(Files.readString(work.resolve("blob video_annotations.json"), StandardCharsets.UTF_8));
        JSONArray frames = seeded.getJSONArray("tracks").getJSONObject(0).getJSONArray("frames");
        assertEquals(19, frames.length());

        Path anchors = work.resolve("anchors α.json");
        Files.writeString(anchors, "[{\"frame\": 2, \"x\": 24, \"y\": 32}, {\"frame\": 20, \"x\": 60, \"y\": 32}]",
            StandardCharsets.UTF_8);
        command("track_anchors", "--tiff", video.toString(), "--frame-start", "2", "--frame-end", "20",
            "--output-dir", work.toString(), "--video-name", "blob video", "--anchors", anchors.toString(),
            "--correction-method", "full_blend");
        JSONObject optimized = new JSONObject(Files.readString(work.resolve("blob video_annotations.json"), StandardCharsets.UTF_8));
        JSONArray points = optimized.getJSONArray("tracks").getJSONObject(0).getJSONArray("frames");
        List<Integer> xs = new ArrayList<>();
        for (int i = 0; i < points.length(); i++) {
            xs.add(points.getJSONObject(i).getInt("x"));
        }
        assertEquals(24, xs.get(0));
        assertEquals(60, xs.get(xs.size() - 1));
    }

    @Test
    @Order(4)
    void reportsMemoryAndClears() throws Exception {
        JSONObject memory = client.send(new JSONObject().put("command", "memory_status"), 10_000);
        assertTrue(memory.getLong("available_bytes") > 0);
        command("clear_cache");
    }

    @Test
    @Order(5)
    void stopEndsTheEngine() throws Exception {
        client.send(new JSONObject().put("command", "stop"), 10_000);
        assertTrue(engine.waitFor(30, TimeUnit.SECONDS), "engine still running after stop");
        assertFalse(client.ping(1_000));
    }
}
