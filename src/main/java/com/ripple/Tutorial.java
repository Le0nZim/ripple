package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import javax.swing.*;
import java.awt.*;
import java.awt.event.ComponentAdapter;
import java.awt.event.ComponentEvent;
import java.awt.geom.Rectangle2D;
import java.awt.geom.RoundRectangle2D;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.List;

/**
 * Interactive first-run tutorial. It opens a short recording of jellyfish neurons that ships with
 * RIPPLE, then walks the user through making a dim neuron easier to see and creating, checking,
 * correcting (one click on the last frame), completing and saving its track. Steps advance on what
 * the user actually does (the
 * {@link AnnotationEvents}), and the reference positions that ship with the clip
 * mark where to click, check the clicks and pick the frame worth correcting.
 */
public final class Tutorial implements AnnotationEvents.Listener {

    /** What the tutorial needs from the main window. */
    public interface Host {
        JFrame frame();
        /** Opens a video (the user may still cancel, for example to save their own work). */
        void openVideo(File video);
        /** Computes optical flow for the open video now. */
        void computeFlow();
        Map<Integer, Point> track(String trackId);
        /**
         * A control the tutorial points at: "new-track", "slider", "save" or "complete:TRACK_ID"
         * (the complete button on that track's card). Null when it is not on screen.
         */
        Component pointTarget(String key);
        int currentFrame();
        void showFrame(int frame0);
        void repaintVideo();
        Map<String, String> settings(Collection<String> keys);
        /** Applies settings (a null value removes the key) and refreshes the settings panel. */
        void applySettings(Map<String, String> values);
        JButton accentButton(String text);
        JButton plainButton(String text);
        void tutorialClosed(boolean finished);
    }

    /** Settings the tutorial uses so every run behaves the same; the user's are restored at the end. */
    static final Map<String, String> TUTORIAL_SETTINGS;

    static {
        Map<String, String> s = new LinkedHashMap<>();
        s.put("flow.method", "dis");
        s.put("dis.downsample.factor", "1");
        s.put("correction.method", Constants.CORRECTION_METHOD_RIPTIDE);
        s.put("tracking.mode", "single-seed");
        s.put("correction.local.mode", "false");
        s.put("dis.use.blob.detection", "false");
        s.put("auto.compute.optical.flow", "false");
        s.put("cache.flow.to.disk", "false");
        TUTORIAL_SETTINGS = Collections.unmodifiableMap(s);
    }

    /** Pixels within which a track counts as on the object (the spots have a radius of about 3 px). */
    static final double ON_TARGET_PX = 3.0;
    static final String VIDEO_RESOURCE = "tutorial/jellyfish_neurons.tif";
    static final String TRUTH_RESOURCE = "tutorial/jellyfish_neurons_truth.json";
    static final String SAMPLE_NAME = "jellyfish_neurons.tif";
    /**
     * The brightness step advances once the display's white level is at or below this. The target neuron peaks
     * at about 32 of 255 (16 to 44), the brightest neurons at about 150; the step suggests a white level of 90.
     */
    static final double WHITE_GOAL = 110;

    private enum Step { WELCOME, OPEN, BRIGHTNESS, NEW_TRACK, SEED, WATCH, CORRECT, COMPLETE, SAVE, DONE }

    private static final int TOTAL_STEPS = 8;  // OPEN .. SAVE as numbered for the user

    private final Host host;
    private final AnnotationEvents events;
    private final List<Point2D[]> truth = new ArrayList<>();
    private final int target = 0;  // the dim neuron in the upper right
    private File sample;
    private Map<String, String> savedSettings;
    private Step step = Step.WELCOME;
    private String trackId;
    private final Set<Integer> framesSeen = new HashSet<>();
    private int correctionFrame = -1;
    private double accuracyBefore = Double.NaN;
    private int corrections;
    private String feedback = "";
    private String welcomeNote = "";

    private JWindow window;
    private JLabel title;
    private JLabel body;
    private JButton primary;
    private JButton secondary;
    private final javax.swing.Timer pulse;
    private double phase;
    private ComponentAdapter follower;
    private PointerLayer pointer;

    /** A small floating point: x, y. */
    static final class Point2D {
        final double x;
        final double y;

        Point2D(double x, double y) {
            this.x = x;
            this.y = y;
        }
    }

    public Tutorial(Host host, AnnotationEvents events) throws IOException {
        this.host = host;
        this.events = events;
        loadTruth();
        pulse = new javax.swing.Timer(40, e -> {
            phase += 0.18;
            host.repaintVideo();
            if (pointer != null) {
                pointer.repaint();
            }
        });
    }

    /** An extra paragraph for the welcome card (HTML), such as what RIPPLE records. */
    public void setWelcomeNote(String html) {
        welcomeNote = html == null ? "" : html;
    }

    private void loadTruth() throws IOException {
        try (InputStream in = Tutorial.class.getClassLoader().getResourceAsStream(TRUTH_RESOURCE)) {
            if (in == null) {
                throw new IOException("The tutorial clip is missing from this copy of RIPPLE.");
            }
            JSONObject json = new JSONObject(new String(in.readAllBytes(), StandardCharsets.UTF_8));
            for (Object o : json.getJSONArray("objects")) {
                JSONArray positions = ((JSONObject) o).getJSONArray("positions");
                Point2D[] pts = new Point2D[positions.length()];
                for (int i = 0; i < pts.length; i++) {
                    JSONArray p = positions.optJSONArray(i);
                    pts[i] = p == null ? null : new Point2D(p.getDouble(0), p.getDouble(1));
                }
                truth.add(pts);
            }
        }
    }

    // ------------------------------------------------------------------
    // Lifecycle
    // ------------------------------------------------------------------

    /** Shows the welcome card. */
    public void start() {
        events.addListener(this);
        buildWindow();
        go(Step.WELCOME);
        events.emit(AnnotationEvents.Type.TUTORIAL, "action", "shown");
    }

    /** Ends the tutorial and puts the user's settings back. */
    public void close(boolean finished) {
        events.removeListener(this);
        pulse.stop();
        if (savedSettings != null) {
            host.applySettings(savedSettings);
            savedSettings = null;
        }
        if (window != null) {
            if (follower != null) {
                host.frame().removeComponentListener(follower);
            }
            window.dispose();
            window = null;
        }
        if (pointer != null) {
            pointer.remove();
            pointer = null;
        }
        events.emit(AnnotationEvents.Type.TUTORIAL, "action", finished ? "finished" : "closed",
            "step", step.name().toLowerCase(Locale.ROOT));
        host.repaintVideo();
        host.tutorialClosed(finished);
    }

    public boolean isActive() {
        return window != null;
    }

    /** True for the tutorial's own copy of the clip (it is not added to Recent videos). */
    public boolean isSampleFile(String path) {
        return sample != null && path != null && new File(path).getAbsoluteFile().equals(sample.getAbsoluteFile());
    }

    /**
     * Copies the clip that ships with RIPPLE into a fresh folder, so every run starts clean.
     * The folder (with anything saved into it during practice) is deleted when RIPPLE exits;
     * not before, because the clip may stay open after the tutorial ends.
     */
    static File copySample() throws IOException {
        File dir = Files.createTempDirectory("ripple-tutorial-").toFile();
        Runtime.getRuntime().addShutdownHook(new Thread(() -> deleteFolder(dir), "ripple-tutorial-cleanup"));
        File video = new File(dir, SAMPLE_NAME);
        try (InputStream in = Tutorial.class.getClassLoader().getResourceAsStream(VIDEO_RESOURCE)) {
            if (in == null) {
                throw new IOException("The tutorial clip is missing from this copy of RIPPLE.");
            }
            Files.copy(in, video.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
        return video;
    }

    private static void deleteFolder(File dir) {
        File[] files = dir.listFiles();
        if (files != null) {
            for (File f : files) {
                if (f.isDirectory()) {
                    deleteFolder(f);
                } else {
                    f.delete();
                }
            }
        }
        dir.delete();
    }

    // ------------------------------------------------------------------
    // Steps
    // ------------------------------------------------------------------

    private void go(Step next) {
        step = next;
        switch (next) {
            case WELCOME:
                show(0, "Welcome to RIPPLE",
                    "Track one neuron in a short recording of fluorescent neurons in a jellyfish (80 frames), "
                        + "in about a minute: make a dim neuron easier to see, start a track, check it, correct it "
                        + "with one click, and save it. A yellow box and an arrow show where to click.<br><br>"
                        + "Your own settings are restored at the end. You can leave the tutorial at any time."
                        + (welcomeNote.isEmpty() ? "" : "<br><br>" + welcomeNote),
                    "Start", this::begin, "Not now", () -> close(false));
                break;
            case OPEN:
                show(1, "Open a video",
                    "RIPPLE opened the neuron clip and is computing the <b>optical flow</b>: how every pixel "
                        + "moves from one frame to the next. Tracking uses it. On this small clip it takes a moment; "
                        + "on long videos it is the slow step.", "Open again", () -> host.openVideo(sample),
                    "Exit tutorial", () -> close(false));
                break;
            case BRIGHTNESS:
                host.showFrame(0);
                show(2, "Make the neuron easier to see",
                    "The neuron you will track is <b>dim</b> (inside the yellow box). Click <b>Brightness</b> "
                        + "(marked by the arrow) and drag the <b>White (max)</b> slider a little to the left, until "
                        + "the neuron is easy to see; a white level of about 90 works. Then close that window. "
                        + "This changes only the display, not the data.",
                    null, null, "Exit tutorial", () -> close(false));
                break;
            case NEW_TRACK:
                show(3, "Start a track",
                    "Click <b>+ New Track</b> (marked by the arrow), at the top of the <b>Tracks</b> list. Each "
                        + "track follows one object.", null, null, "Exit tutorial", () -> close(false));
                break;
            case SEED:
                host.showFrame(0);
                show(4, "Click the neuron",
                    "On frame 1, click the <b>dim neuron inside the yellow box</b>. RIPPLE then follows it "
                        + "through every frame.<br><br>Tip: Ctrl + mouse wheel zooms.",
                    null, null, "Exit tutorial", () -> close(false));
                break;
            case WATCH:
                show(5, "Check the track",
                    "RIPPLE followed the neuron through all frames. Drag the <b>frame slider</b> (marked by the "
                        + "arrow), or press <b>→</b> and <b>←</b>, and watch the track's marker. The neuron is dim, "
                        + "so in the middle of the clip the marker slips off it.",
                    "Next", () -> go(Step.CORRECT), "Exit tutorial", () -> close(false));
                break;
            case CORRECT:
                enterCorrect();
                break;
            case COMPLETE:
                show(7, "Mark it complete",
                    "Click the round <b>check-mark button</b> on the track's card (marked by the arrow). RIPPLE "
                        + "asks how to finish the track: click <b>Mark complete</b>. (Trim and Mark occlusions are "
                        + "for cells that appear late, divide or are hidden.) Completed tracks are locked, and their "
                        + "annotation time stops.", null, null, "Exit tutorial",
                    () -> close(false));
                break;
            case SAVE:
                show(8, "Save your work",
                    "Click <b>Save</b> (marked by the arrow) or press <b>Ctrl+S</b>, and keep the suggested "
                        + "options. RIPPLE saves "
                        + "the tracks as a JSON file next to the video, and Import annotations opens it again later. "
                        + "(This practice clip sits in a temporary folder that RIPPLE clears when it closes.)",
                    null, null, "Exit tutorial", () -> close(false));
                break;
            case DONE:
                pulse.stop();
                show(-1, "You're ready",
                    "You made a dim neuron easier to see, started a track, checked it, corrected it with one click, "
                        + "marked it complete and saved it.<br><br>"
                        + "Next steps: right-click a track to label, trim or divide it; Tools › Track statistics measures speed and "
                        + "path length; Tools › Check tracks finds jumps and swaps; File › Export tracks for Fiji "
                        + "or NumPy. The Help button explains everything else.",
                    "Finish", () -> close(true), null, null);
                break;
            default:
                break;
        }
        updatePulse();
        host.repaintVideo();
    }

    private void begin() {
        try {
            savedSettings = host.settings(TUTORIAL_SETTINGS.keySet());
            host.applySettings(TUTORIAL_SETTINGS);
            sample = copySample();
        } catch (IOException e) {
            JOptionPane.showMessageDialog(host.frame(), "Could not start the tutorial:\n" + e.getMessage(),
                "Tutorial", JOptionPane.ERROR_MESSAGE);
            close(false);
            return;
        }
        go(Step.OPEN);
        events.emit(AnnotationEvents.Type.TUTORIAL, "action", "started");
        SwingUtilities.invokeLater(() -> host.openVideo(sample));
    }

    private void enterCorrect() {
        Map<Integer, Point> track = host.track(trackId);
        double[] err = errors(track);
        int worst = -1;
        for (int f = 0; f < err.length; f++) {
            if (!Double.isNaN(err[f]) && (worst < 0 || err[f] > err[worst])) {
                worst = f;
            }
        }
        accuracyBefore = accuracy(err);
        if (worst < 0 || err[worst] <= ON_TARGET_PX) {
            correctionFrame = -1;
            show(6, "Correct the track",
                "Your track is within " + (int) ON_TARGET_PX + " px of the neuron on every frame, so it needs no "
                    + "correction. When a track is off the object on a frame, you click the object on that frame, "
                    + "and RIPPLE recomputes the track through all your clicks. The amber triangle under the "
                    + "timeline marks the frame most worth checking; press <b>G</b> to go there.", "Next", () -> go(Step.COMPLETE),
                "Exit tutorial", () -> close(false));
            return;
        }
        String earlier = feedback;
        feedback = "";
        int last = err.length - 1;
        String text;
        if (corrections == 0 && !Double.isNaN(err[last])) {
            // The first correction goes on the last frame: one click there puts the whole track back on the neuron.
            correctionFrame = last;
            text = String.format(Locale.ROOT, "%sThe neuron is dim, and the track slipped off it: it is within %d px "
                    + "of the neuron on only %.0f%% of the frames. One click fixes this. Click <b>Show me</b> to go to "
                    + "the <b>last frame</b>, then click the <b>neuron inside the yellow box</b>. RIPPLE then recomputes "
                    + "the whole track through your two clicks.",
                earlier.isEmpty() ? "" : earlier + "<br><br>", (int) ON_TARGET_PX, 100 * accuracyBefore);
        } else {
            correctionFrame = worst;
            text = String.format(Locale.ROOT, "%sOn <b>frame %d</b> the track is %.0f px from the neuron. Click "
                    + "<b>Show me</b>, then click the <b>neuron inside the yellow box</b>. RIPPLE then recomputes the "
                    + "track through your clicks.",
                earlier.isEmpty() ? "" : earlier + "<br><br>", worst + 1, err[worst]);
        }
        show(6, "Correct the track", text, "Show me", () -> host.showFrame(correctionFrame),
            "Exit tutorial", () -> close(false));
    }

    // ------------------------------------------------------------------
    // Events
    // ------------------------------------------------------------------

    @Override
    public void onEvent(AnnotationEvents.Event e) {
        SwingUtilities.invokeLater(() -> handle(e));
    }

    private void handle(AnnotationEvents.Event e) {
        if (window == null) {
            return;
        }
        String type = e.type;
        if (AnnotationEvents.Type.VIDEO_OPENED.equals(type) && step != Step.WELCOME) {
            if (isSampleFile(e.getString("path"))) {
                if (step == Step.OPEN) {
                    host.computeFlow();
                }
            } else {
                show(-1, "Tutorial paused",
                    "Another video is open. The tutorial uses its neuron clip.", "Reopen the clip",
                    () -> { go(Step.OPEN); host.openVideo(sample); }, "Exit tutorial", () -> close(false));
            }
            return;
        }
        if (AnnotationEvents.Type.FRAME_CHANGED.equals(type)) {
            framesSeen.add(e.getInt("to", -1));
            if (step == Step.WATCH && (framesSeen.size() >= 40 || framesSeen.contains(truthFrames() - 1))) {
                go(Step.CORRECT);
                return;
            }
            updatePulse();
            return;
        }
        if (AnnotationEvents.Type.TRACKS_DELETED.equals(type) && trackId != null) {
            JSONArray deleted = e.data.optJSONArray("tracks");
            if (deleted != null && deleted.toList().contains(trackId) && step.ordinal() > Step.NEW_TRACK.ordinal()) {
                trackId = null;
                go(Step.NEW_TRACK);
            }
            return;
        }
        switch (step) {
            case OPEN:
                if (AnnotationEvents.Type.FLOW_READY.equals(type)) {
                    go(Step.BRIGHTNESS);
                }
                break;
            case BRIGHTNESS:
                if (AnnotationEvents.Type.DISPLAY_CHANGED.equals(type) && e.data.optDouble("max", Double.NaN) <= WHITE_GOAL) {
                    go(Step.NEW_TRACK);
                }
                break;
            case NEW_TRACK:
                if (AnnotationEvents.Type.TRACK_CREATED.equals(type)) {
                    trackId = e.getString("track");
                    go(Step.SEED);
                }
                break;
            case SEED:
                if (AnnotationEvents.Type.POINT_ADDED.equals(type) && "seed".equals(e.getString("kind"))) {
                    trackId = e.getString("track");
                    double d = distanceToTruth(e.getInt("frame", 0), e.data.optDouble("x"), e.data.optDouble("y"));
                    if (d > 2 * ON_TARGET_PX) {
                        feedback = String.format(Locale.ROOT,
                            "Your first click was %.0f px from the neuron, so the track may follow something else. "
                                + "That is fine: the next step shows how to fix it.", d);
                    }
                } else if (AnnotationEvents.Type.TRACK_UPDATED.equals(type) && e.getString("track").equals(trackId)) {
                    framesSeen.clear();
                    go(Step.WATCH);  // shows and then clears a note about a far-off first click
                }
                break;
            case CORRECT:
                if (AnnotationEvents.Type.TRACK_UPDATED.equals(type) && e.getString("track").equals(trackId)
                        && String.valueOf(e.getString("operation")).contains("correction")) {
                    corrections++;
                    double after = accuracy(errors(host.track(trackId)));
                    String result = String.format(Locale.ROOT,
                        "Before your correction the track was within %d px of the neuron in %.0f%% of frames; "
                            + "now in %.0f%%.", (int) ON_TARGET_PX, 100 * accuracyBefore, 100 * after);
                    if (after < 0.85 && corrections < 3) {
                        feedback = result + " One more correction will help.";
                        enterCorrect();
                    } else {
                        show(6, "Correct the track", result + "<br><br>Each click is an anchor: the track passes through it, and RIPPLE "
                                + "recomputes the frames between your clicks from the optical flow and the image.", "Next",
                            () -> go(Step.COMPLETE), "Exit tutorial", () -> close(false));
                        correctionFrame = -1;
                        updatePulse();
                    }
                }
                break;
            case COMPLETE:
                if (AnnotationEvents.Type.TRACK_COMPLETED.equals(type)) {
                    go(Step.SAVE);
                }
                break;
            case SAVE:
                if (AnnotationEvents.Type.ANNOTATIONS_SAVED.equals(type)) {
                    go(Step.DONE);
                }
                break;
            default:
                break;
        }
    }

    // ------------------------------------------------------------------
    // Reference positions
    // ------------------------------------------------------------------

    private int truthFrames() {
        return truth.isEmpty() ? 0 : truth.get(target).length;
    }

    private Point2D truthAt(int frame) {
        Point2D[] pts = truth.isEmpty() ? null : truth.get(target);
        return pts == null || frame < 0 || frame >= pts.length ? null : pts[frame];
    }

    double distanceToTruth(int frame, double x, double y) {
        Point2D t = truthAt(frame);
        return t == null ? Double.NaN : Math.hypot(t.x - x, t.y - y);
    }

    /** Per frame: distance from the track to the reference position (NaN where either is missing). */
    double[] errors(Map<Integer, Point> track) {
        double[] err = new double[truthFrames()];
        Arrays.fill(err, Double.NaN);
        if (track == null) {
            return err;
        }
        for (int f = 0; f < err.length; f++) {
            Point p = track.get(f);
            if (p != null) {
                err[f] = distanceToTruth(f, p.x, p.y);
            }
        }
        return err;
    }

    /** Share of reference frames where the track is within {@link #ON_TARGET_PX} of the object. */
    static double accuracy(double[] err) {
        int n = 0;
        int ok = 0;
        for (double e : err) {
            if (!Double.isNaN(e)) {
                n++;
                if (e <= ON_TARGET_PX) {
                    ok++;
                }
            } else {
                n++;  // a frame without a position is a miss
            }
        }
        return n == 0 ? 0 : (double) ok / n;
    }

    // ------------------------------------------------------------------
    // Pointing: a box around what to click, and an arrow at it
    // ------------------------------------------------------------------

    static final Color POINTER = new Color(255, 196, 46);
    private static final Color OUTLINE = new Color(0, 0, 0, 170);

    /** The frame (0-indexed) whose object is boxed on the video, or -1 for none. */
    private int videoTargetFrame() {
        if (window == null) {
            return -1;
        }
        if (step == Step.SEED || step == Step.BRIGHTNESS) {
            return 0;
        }
        if (step == Step.CORRECT && correctionFrame >= 0) {
            return correctionFrame;
        }
        return -1;
    }

    /** The control to click in this step (a {@link Host#pointTarget} key), or null. */
    private String controlTarget() {
        if (window == null) {
            return null;
        }
        switch (step) {
            case BRIGHTNESS:
                return "brightness";
            case NEW_TRACK:
                return "new-track";
            case WATCH:
                return "slider";
            case COMPLETE:
                return trackId == null ? null : "complete:" + trackId;
            case SAVE:
                return "save";
            default:
                return null;
        }
    }

    private void updatePulse() {
        boolean onVideo = videoTargetFrame() >= 0 && videoTargetFrame() == host.currentFrame();
        boolean onControl = controlTarget() != null;
        if ((onVideo || onControl) && !pulse.isRunning()) {
            pulse.start();
        } else if (!onVideo && !onControl && pulse.isRunning()) {
            pulse.stop();
        }
        if (pointer != null) {
            pointer.repaint();
        }
    }

    /**
     * Boxes the object to click on the video, with an arrow pointing at it. dstX/dstY is the
     * screen position of the image's top-left corner; pixelWidth/pixelHeight the screen size of
     * one image pixel.
     */
    public void paintOverlay(Graphics2D g, int frame0, int dstX, int dstY, double pixelWidth, double pixelHeight) {
        int frame = videoTargetFrame();
        if (frame < 0 || frame != frame0) {
            return;
        }
        Point2D t = truthAt(frame);
        if (t == null) {
            return;
        }
        double cx = dstX + (t.x + 0.5) * pixelWidth;
        double cy = dstY + (t.y + 0.5) * pixelHeight;
        double half = Math.max(15, 4 * Math.min(pixelWidth, pixelHeight));
        Graphics2D g2 = (Graphics2D) g.create();
        Rectangle2D box = new Rectangle2D.Double(cx - half, cy - half, 2 * half, 2 * half);
        drawBox(g2, box);
        // From the upper left; from the right next to the left edge of the view, and from below next to its top
        // edge. Each side is chosen on its own, so an object near the top right corner gets an arrow from the lower
        // left that stays inside the view.
        double sx = cx - 110 > 0 ? 1 : -1;
        double sy = cy - 110 > 0 ? 1 : -1;
        double ux = sx * 0.70710678;
        double uy = sy * 0.70710678;
        double tipX = sx > 0 ? box.getMinX() - 3 : box.getMaxX() + 3;
        double tipY = sy > 0 ? box.getMinY() - 3 : box.getMaxY() + 3;
        drawArrow(g2, tipX, tipY, ux, uy);
        g2.dispose();
    }

    /** A glowing yellow box with a dark outline, visible on dark and bright backgrounds. */
    static void drawBox(Graphics2D g, Rectangle2D box) {
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        double arc = Math.min(12, box.getWidth() / 3);
        for (int i = 3; i >= 1; i--) {
            g.setColor(new Color(POINTER.getRed(), POINTER.getGreen(), POINTER.getBlue(), 40 * (4 - i)));
            g.setStroke(new BasicStroke(3f + 3f * i));
            g.draw(new RoundRectangle2D.Double(box.getX(), box.getY(), box.getWidth(), box.getHeight(), arc, arc));
        }
        g.setColor(OUTLINE);
        g.setStroke(new BasicStroke(5f));
        g.draw(new RoundRectangle2D.Double(box.getX(), box.getY(), box.getWidth(), box.getHeight(), arc, arc));
        g.setColor(POINTER);
        g.setStroke(new BasicStroke(3f));
        g.draw(new RoundRectangle2D.Double(box.getX(), box.getY(), box.getWidth(), box.getHeight(), arc, arc));
    }

    /**
     * An arrow whose tip rests at (tipX, tipY), pointing along (ux, uy), bobbing toward the
     * target so the eye catches it.
     */
    void drawArrow(Graphics2D g, double tipX, double tipY, double ux, double uy) {
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        double bob = 6 * (1 - Math.cos(phase)) / 2;
        double x = tipX - ux * (2 + 6 - bob);
        double y = tipY - uy * (2 + 6 - bob);
        double length = 64;
        double head = 22;
        double headHalf = 13;
        double shaftHalf = 4.5;
        double nx = -uy;
        double ny = ux;
        java.awt.geom.Path2D.Double arrow = new java.awt.geom.Path2D.Double();
        double bx = x - ux * head;
        double by = y - uy * head;
        double tx = x - ux * length;
        double ty = y - uy * length;
        arrow.moveTo(x, y);
        arrow.lineTo(bx + nx * headHalf, by + ny * headHalf);
        arrow.lineTo(bx + nx * shaftHalf, by + ny * shaftHalf);
        arrow.lineTo(tx + nx * shaftHalf, ty + ny * shaftHalf);
        arrow.lineTo(tx - nx * shaftHalf, ty - ny * shaftHalf);
        arrow.lineTo(bx - nx * shaftHalf, by - ny * shaftHalf);
        arrow.lineTo(bx - nx * headHalf, by - ny * headHalf);
        arrow.closePath();
        Graphics2D shadow = (Graphics2D) g.create();
        shadow.translate(2, 3);
        shadow.setColor(new Color(0, 0, 0, 90));
        shadow.fill(arrow);
        shadow.dispose();
        g.setColor(POINTER);
        g.fill(arrow);
        g.setColor(OUTLINE);
        g.setStroke(new BasicStroke(1.6f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
        g.draw(arrow);
    }

    /** Draws the box and arrow over the main window's controls. It never receives the mouse. */
    private final class PointerLayer extends JComponent {
        private final JLayeredPane pane;
        private final ComponentAdapter sizer;

        PointerLayer(JLayeredPane pane) {
            this.pane = pane;
            setOpaque(false);
            setBounds(0, 0, pane.getWidth(), pane.getHeight());
            sizer = new ComponentAdapter() {
                @Override
                public void componentResized(ComponentEvent e) {
                    setBounds(0, 0, pane.getWidth(), pane.getHeight());
                }
            };
            pane.addComponentListener(sizer);
            // Above the window's content, below pop-up menus and tooltips.
            pane.add(this, JLayeredPane.PALETTE_LAYER);
        }

        void remove() {
            pane.removeComponentListener(sizer);
            pane.remove(this);
            pane.repaint();
        }

        @Override
        public boolean contains(int x, int y) {
            return false;  // clicks go to the controls underneath
        }

        @Override
        protected void paintComponent(Graphics g0) {
            String key = controlTarget();
            Component c = key == null ? null : host.pointTarget(key);
            if (c == null || !c.isShowing()) {
                return;
            }
            Rectangle r = SwingUtilities.convertRectangle(c.getParent(), c.getBounds(), this);
            Rectangle2D box = new Rectangle2D.Double(r.x - 5, r.y - 5, r.width + 10, r.height + 10);
            Graphics2D g = (Graphics2D) g0.create();
            drawBox(g, box);
            // The arrow comes from the side with the most room.
            double left = box.getMinX();
            double top = box.getMinY();
            double right = getWidth() - box.getMaxX();
            double bottom = getHeight() - box.getMaxY();
            if (box.getWidth() > 4 * box.getHeight() && top >= 100) {
                // A wide control (the frame slider): from above, near its start, where its handle is.
                drawArrow(g, box.getMinX() + Math.min(90, box.getWidth() / 4), box.getMinY() - 2, 0, 1);
            } else if (left >= 100 && left >= right) {
                drawArrow(g, box.getMinX() - 2, box.getCenterY(), 1, 0);
            } else if (top >= 100) {
                drawArrow(g, box.getCenterX(), box.getMinY() - 2, 0, 1);
            } else if (right >= 100) {
                drawArrow(g, box.getMaxX() + 2, box.getCenterY(), -1, 0);
            } else {
                drawArrow(g, box.getCenterX(), box.getMaxY() + 2, 0, -1);
            }
            g.dispose();
        }
    }

    // ------------------------------------------------------------------
    // Coach panel
    // ------------------------------------------------------------------

    private void buildWindow() {
        window = new JWindow(host.frame());
        window.setFocusableWindowState(false);  // keyboard shortcuts keep working in the main window
        JPanel panel = new JPanel(new BorderLayout(0, 10));
        panel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(new Color(66, 133, 244), 2),
            BorderFactory.createEmptyBorder(14, 16, 12, 16)));
        title = new JLabel();
        title.setFont(title.getFont().deriveFont(Font.BOLD, 15f));
        body = new JLabel();
        body.setFont(body.getFont().deriveFont(13f));
        body.setVerticalAlignment(SwingConstants.TOP);
        JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        buttons.setOpaque(false);
        secondary = host.plainButton(" ");
        primary = host.accentButton(" ");
        buttons.add(secondary);
        buttons.add(primary);
        panel.add(title, BorderLayout.NORTH);
        panel.add(body, BorderLayout.CENTER);
        panel.add(buttons, BorderLayout.SOUTH);
        window.setContentPane(panel);
        follower = new ComponentAdapter() {
            @Override
            public void componentMoved(ComponentEvent e) {
                place();
            }

            @Override
            public void componentResized(ComponentEvent e) {
                place();
            }
        };
        host.frame().addComponentListener(follower);
        pointer = new PointerLayer(host.frame().getLayeredPane());
    }

    private void show(int number, String heading, String html, String primaryText, Runnable primaryAction,
                      String secondaryText, Runnable secondaryAction) {
        if (window == null) {
            return;
        }
        String prefix = number > 0 ? "Step " + number + " of " + TOTAL_STEPS + ": " : "";
        title.setText(prefix + heading);
        String extra = !feedback.isEmpty() && step == Step.WATCH ? "<br><br><i>" + feedback + "</i>" : "";
        if (step == Step.WATCH) {
            feedback = "";
        }
        body.setText("<html><div style='width:340px'>" + html + extra + "</div></html>");
        configure(primary, primaryText, primaryAction);
        configure(secondary, secondaryText, secondaryAction);
        window.pack();
        place();
        window.setVisible(true);
    }

    private static void configure(JButton button, String text, Runnable action) {
        for (java.awt.event.ActionListener l : button.getActionListeners()) {
            button.removeActionListener(l);
        }
        button.setVisible(text != null);
        if (text != null) {
            button.setText(text);
            button.addActionListener(e -> action.run());
        }
    }

    /** Bottom-left corner of the main window, over the settings panel. */
    private void place() {
        if (window == null) {
            return;
        }
        Rectangle b = host.frame().getBounds();
        window.setLocation(b.x + 24, b.y + b.height - window.getHeight() - 80);
    }
}
