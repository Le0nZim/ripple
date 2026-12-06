package com.ripple;

import org.json.JSONArray;
import org.json.JSONObject;

import javax.swing.*;
import java.awt.*;
import java.awt.event.ComponentAdapter;
import java.awt.event.ComponentEvent;
import java.awt.geom.Ellipse2D;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.*;
import java.util.List;

/**
 * Interactive first-run tutorial. It opens a short jellyfish clip that ships with
 * RIPPLE, then walks the user through creating, checking, correcting, completing
 * and saving one track. Steps advance on what the user actually does (the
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
        s.put("correction.method", "full_blend");
        s.put("tracking.mode", "single-seed");
        s.put("correction.local.mode", "false");
        s.put("dis.use.blob.detection", "false");
        s.put("auto.compute.optical.flow", "false");
        s.put("cache.flow.to.disk", "false");
        TUTORIAL_SETTINGS = Collections.unmodifiableMap(s);
    }

    /** Pixels within which a track counts as on the object (the spots have a radius of about 3 px). */
    static final double ON_TARGET_PX = 3.0;
    static final String VIDEO_RESOURCE = "tutorial/jellyfish.tif";
    static final String TRUTH_RESOURCE = "tutorial/jellyfish_truth.json";

    private enum Step { WELCOME, OPEN, NEW_TRACK, SEED, WATCH, CORRECT, COMPLETE, SAVE, DONE }

    private static final int TOTAL_STEPS = 7;  // OPEN .. SAVE as numbered for the user

    private final Host host;
    private final AnnotationEvents events;
    private final List<Point2D[]> truth = new ArrayList<>();
    private final int target = 0;  // the spot on the lower-right rim of the bell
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
        pulse = new javax.swing.Timer(60, e -> {
            phase += 0.25;
            host.repaintVideo();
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
        File video = new File(dir, "jellyfish.tif");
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
                    "Track one structure in a short jellyfish recording (80 frames) in about five minutes: "
                        + "start a track, check it, fix it with one click, and save it.<br><br>"
                        + "Your own settings are restored at the end. You can leave the tutorial at any time."
                        + (welcomeNote.isEmpty() ? "" : "<br><br>" + welcomeNote),
                    "Start", this::begin, "Not now", () -> close(false));
                break;
            case OPEN:
                show(1, "Open a video",
                    "RIPPLE opened the jellyfish clip and is computing the <b>optical flow</b>: how every pixel "
                        + "moves from one frame to the next. Tracking uses it. On this small clip it takes a moment; "
                        + "on long videos it is the slow step.", "Open again", () -> host.openVideo(sample),
                    "Exit tutorial", () -> close(false));
                break;
            case NEW_TRACK:
                show(2, "Start a track",
                    "Click <b>+ New Track</b> at the top of the <b>Tracks</b> list on the right. Each track follows "
                        + "one object.", null, null, "Exit tutorial", () -> close(false));
                break;
            case SEED:
                host.showFrame(0);
                show(3, "Click the object",
                    "On frame 1, click the <b>dark spot inside the yellow ring</b> (the ring pulses). RIPPLE then "
                        + "follows that spot through every frame.<br><br>Tip: Ctrl + mouse wheel zooms.",
                    null, null, "Exit tutorial", () -> close(false));
                break;
            case WATCH:
                show(4, "Check the track",
                    "RIPPLE followed the spot through all frames. Drag the frame slider under the video, or press "
                        + "<b>→</b> and <b>←</b>, and watch whether the dot stays on the spot.",
                    "Next", () -> go(Step.CORRECT), "Exit tutorial", () -> close(false));
                break;
            case CORRECT:
                enterCorrect();
                break;
            case COMPLETE:
                show(6, "Mark it complete",
                    "Click the <b>✓</b> on the track's card on the right. RIPPLE asks whether the object was ever "
                        + "hidden: answer <b>No</b>, this spot stays visible. Completed tracks are locked, and their "
                        + "annotation time stops.", null, null, "Exit tutorial", () -> close(false));
                break;
            case SAVE:
                show(7, "Save your work",
                    "Press <b>Ctrl+S</b> (File › Save annotations) and keep the suggested options. RIPPLE saves "
                        + "the tracks as a JSON file next to the video, and Import annotations opens it again later. "
                        + "(This practice clip sits in a temporary folder that RIPPLE clears when it closes.)",
                    null, null, "Exit tutorial", () -> close(false));
                break;
            case DONE:
                pulse.stop();
                show(-1, "You're ready",
                    "That is the whole loop: <b>click, check, correct, complete, save</b>.<br><br>"
                        + "Next steps: right-click a track to label it; Tools › Track statistics measures speed and "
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
            show(5, "Correct the track",
                "Your track stays within " + (int) ON_TARGET_PX + " px of the spot on every frame, so there is nothing "
                    + "to fix here. On harder videos you click the object wherever the track drifts, and RIPPLE "
                    + "re-fits the whole track to your clicks.", "Next", () -> go(Step.COMPLETE),
                "Exit tutorial", () -> close(false));
            return;
        }
        correctionFrame = worst;
        String earlier = feedback;
        feedback = "";
        show(5, "Correct the track",
            String.format(Locale.ROOT, "%sOn <b>frame %d</b> the track is %.0f px off the spot. Click <b>Show me</b>, "
                    + "then click the <b>dark spot inside the ring</b>. One click re-fits the whole track.",
                earlier.isEmpty() ? "" : earlier + "<br><br>", worst + 1, err[worst]),
            "Show me", () -> host.showFrame(correctionFrame), "Exit tutorial", () -> close(false));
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
                    "Another video is open. The tutorial uses the jellyfish clip.", "Reopen the clip",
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
                            "Your first click was %.0f px from the spot, so the track may follow something else. "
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
                        "Before your correction the track was on the spot (within %d px of the expert annotation) "
                            + "in %.0f%% of frames; now in %.0f%%.", (int) ON_TARGET_PX, 100 * accuracyBefore, 100 * after);
                    if (after < 0.85 && corrections < 3) {
                        feedback = result + " One more correction will help.";
                        enterCorrect();
                    } else {
                        show(5, "Correct the track", result + "<br><br>Each click anchors the track; RIPPLE re-fits "
                                + "the frames between your clicks with the optical flow.", "Next",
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
    // Drawing
    // ------------------------------------------------------------------

    /** The frame (0-indexed) where the pulsing ring belongs, or -1 for none. */
    private int ringFrame() {
        if (window == null) {
            return -1;
        }
        if (step == Step.SEED) {
            return 0;
        }
        if (step == Step.CORRECT && correctionFrame >= 0) {
            return correctionFrame;
        }
        return -1;
    }

    private void updatePulse() {
        boolean visible = ringFrame() >= 0 && ringFrame() == host.currentFrame();
        if (visible && !pulse.isRunning()) {
            pulse.start();
        } else if (!visible && pulse.isRunning()) {
            pulse.stop();
        }
    }

    /**
     * Draws the "click here" ring. dstX/dstY is the screen position of the image's
     * top-left corner; pixelWidth/pixelHeight the screen size of one image pixel.
     */
    public void paintOverlay(Graphics2D g, int frame0, int dstX, int dstY, double pixelWidth, double pixelHeight) {
        int frame = ringFrame();
        if (frame < 0 || frame != frame0) {
            return;
        }
        Point2D t = truthAt(frame);
        if (t == null) {
            return;
        }
        double cx = dstX + (t.x + 0.5) * pixelWidth;
        double cy = dstY + (t.y + 0.5) * pixelHeight;
        double base = Math.max(10, 5 * Math.min(pixelWidth, pixelHeight));
        double r = base + 4 * Math.sin(phase);
        Graphics2D g2 = (Graphics2D) g.create();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setStroke(new BasicStroke(3f));
        g2.setColor(new Color(0, 0, 0, 140));
        g2.draw(new Ellipse2D.Double(cx - r - 1, cy - r - 1, 2 * r + 2, 2 * r + 2));
        g2.setColor(new Color(251, 188, 4));
        g2.draw(new Ellipse2D.Double(cx - r, cy - r, 2 * r, 2 * r));
        g2.dispose();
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
