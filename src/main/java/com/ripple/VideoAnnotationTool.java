package com.ripple;

import ij.IJ;
import ij.ImagePlus;
import ij.io.FileInfo;
import ij.io.FileOpener;
import ij.io.Opener;
import ij.plugin.frame.ContrastAdjuster;
import ij.process.ImageProcessor;

import javax.swing.*;
import javax.swing.filechooser.FileNameExtensionFilter;
import javax.swing.event.PopupMenuListener;
import javax.swing.event.PopupMenuEvent;
import java.awt.*;
import java.awt.event.*;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.io.*;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import javax.swing.Timer;
import java.util.*;
import java.util.List;
import java.util.Properties;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.json.JSONArray;
import org.json.JSONObject;
import org.json.JSONException;
import javax.swing.event.ChangeListener;
import javax.swing.event.ChangeEvent;


public class VideoAnnotationTool {
    private JFrame frame;
    private JLabel imageLabel;
    private JLabel statusLabel;
    private BufferedImage currentImage;
    private double zoomFactor = 1.0;
    private double imageOffsetX = 0.0;  // Horizontal translation for viewport centering and panning operations
    private double imageOffsetY = 0.0;  // Vertical translation for viewport centering and panning operations
    private ImagePlus imp;
    
    
    /** Developer diagnostics; printed only when RIPPLE_DEBUG=1 or -Dripple.debug=true. */
    private static final boolean DEBUG_LOG = "1".equals(System.getenv("RIPPLE_DEBUG"))
        || Boolean.getBoolean("ripple.debug");

    private static void debugLog(String message) {
        if (DEBUG_LOG) {
            System.out.println("[DEBUG] " + message);
        }
    }

    
    
    
    /**
     * The configured flow method as an internal name ("dis" or "dis_fast"). Display
     * names such as "DIS (Fast)" and methods RIPPLE no longer has map to these.
     */
    private String getConfiguredFlowMethod() {
        return mapDisplayToMethod(config.getProperty("flow.method", Constants.FLOW_METHOD_DIS));
    }
    
    /**
     * Get the total system memory in GB.
     * Fallback for the free-RAM estimate used to plan clips.
     * Tries multiple approaches for cross-platform compatibility.
     */
    private static double getSystemMemoryGB() {
        // Method 1: Try com.sun.management.OperatingSystemMXBean (works on most JVMs)
        try {
            java.lang.management.OperatingSystemMXBean osBean = 
                java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            // Use reflection to avoid compile-time dependency on com.sun.management
            java.lang.reflect.Method method = osBean.getClass().getMethod("getTotalMemorySize");
            method.setAccessible(true);
            long totalMem = (Long) method.invoke(osBean);
            if (totalMem > 0) {
                return totalMem / (1024.0 * 1024.0 * 1024.0);
            }
        } catch (Exception ignored) {
            // Method not available, try fallback
        }
        
        // Method 2: Try getTotalPhysicalMemorySize (older JDKs)
        try {
            java.lang.management.OperatingSystemMXBean osBean = 
                java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            java.lang.reflect.Method method = osBean.getClass().getMethod("getTotalPhysicalMemorySize");
            method.setAccessible(true);
            long totalMem = (Long) method.invoke(osBean);
            if (totalMem > 0) {
                return totalMem / (1024.0 * 1024.0 * 1024.0);
            }
        } catch (Exception ignored) {
            // Method not available, try fallback
        }
        
        // Method 3: Platform-specific commands
        String osName = System.getProperty("os.name", "").toLowerCase();
        try {
            if (osName.contains("linux")) {
                // Linux: read /proc/meminfo
                java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.FileReader("/proc/meminfo"));
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.startsWith("MemTotal:")) {
                        // Format: "MemTotal:       16384000 kB"
                        String[] parts = line.split("\\s+");
                        if (parts.length >= 2) {
                            long kB = Long.parseLong(parts[1]);
                            reader.close();
                            return kB / (1024.0 * 1024.0);
                        }
                    }
                }
                reader.close();
            } else if (osName.contains("mac") || osName.contains("darwin")) {
                // macOS: use sysctl
                Process proc = Runtime.getRuntime().exec(new String[]{"sysctl", "-n", "hw.memsize"});
                java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.InputStreamReader(proc.getInputStream()));
                String line = reader.readLine();
                reader.close();
                proc.waitFor();
                if (line != null && !line.isEmpty()) {
                    return Long.parseLong(line.trim()) / (1024.0 * 1024.0 * 1024.0);
                }
            } else if (osName.contains("win")) {
                // Windows: use wmic
                Process proc = Runtime.getRuntime().exec(
                    new String[]{"wmic", "ComputerSystem", "get", "TotalPhysicalMemory"});
                java.io.BufferedReader reader = new java.io.BufferedReader(
                    new java.io.InputStreamReader(proc.getInputStream()));
                String line;
                while ((line = reader.readLine()) != null) {
                    line = line.trim();
                    if (!line.isEmpty() && !line.startsWith("Total")) {
                        try {
                            long bytes = Long.parseLong(line);
                            reader.close();
                            proc.waitFor();
                            return bytes / (1024.0 * 1024.0 * 1024.0);
                        } catch (NumberFormatException ignored) {}
                    }
                }
                reader.close();
                proc.waitFor();
            }
        } catch (Exception ignored) {
            // Platform-specific approach failed
        }
        
        // Fallback: 32GB is safer than the JVM heap, which is often only 4-8GB
        System.err.println("Warning: Could not detect system memory. Using 32GB default.");
        return 32.0;
    }

    private static long getAvailableMemoryBytes() {
        try {
            java.lang.management.OperatingSystemMXBean osBean =
                java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            for (String methodName : new String[]{"getFreeMemorySize", "getFreePhysicalMemorySize"}) {
                try {
                    java.lang.reflect.Method method = osBean.getClass().getMethod(methodName);
                    method.setAccessible(true);
                    long value = (Long) method.invoke(osBean);
                    if (value > 0) {
                        return value;
                    }
                } catch (Exception ignored) {
                }
            }
        } catch (Exception ignored) {
        }
        try (java.io.BufferedReader reader = new java.io.BufferedReader(new java.io.FileReader("/proc/meminfo"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("MemAvailable:")) {
                    String[] parts = line.split("\\s+");
                    if (parts.length >= 2) {
                        return Long.parseLong(parts[1]) * 1024L;
                    }
                }
            }
        } catch (Exception ignored) {
        }
        return (long) (getSystemMemoryGB() * 0.40 * 1024.0 * 1024.0 * 1024.0);
    }
    
    // Zoom level limits (matching ImageJ's approach for stability at high zoom)
    private static final double MIN_ZOOM = 1.0 / 72.0;  // ~1.4%
    private static final double MAX_ZOOM = 32.0;  // 3200%
    
    // ====== COORDINATE CONVERSION HELPERS ======
    // These methods ensure consistent mapping between image pixels and screen coordinates.
    // The coordinate system matches exactly what drawImage uses internally.
    // 
    // For drawImage(currentImage, dstX, dstY, dstX+dstW, dstY+dstH, 0, 0, imgW, imgH):
    // - Image pixel (imgX, imgY) maps to screen rectangle starting at:
    //   screenX = dstX + imgX * dstW / imgW
    //   screenY = dstY + imgY * dstH / imgH
    // - The pixel occupies a rectangle of size (dstW/imgW) x (dstH/imgH)
    
    /**
     * Convert screen X coordinate to image X coordinate.
     * Uses the same math as drawImage's internal pixel mapping.
     */
    private int screenToImageX(double screenX) {
        if (currentImage == null) return 0;
        int imgW = currentImage.getWidth();
        int dstX = (int) Math.floor(imageOffsetX);
        int dstW = (int) Math.ceil(imgW * zoomFactor);
        // Inverse of: screenX = dstX + imgX * dstW / imgW
        return (int) Math.floor((screenX - dstX) * imgW / dstW);
    }
    
    /**
     * Convert screen Y coordinate to image Y coordinate.
     * Uses the same math as drawImage's internal pixel mapping.
     */
    private int screenToImageY(double screenY) {
        if (currentImage == null) return 0;
        int imgH = currentImage.getHeight();
        int dstY = (int) Math.floor(imageOffsetY);
        int dstH = (int) Math.ceil(imgH * zoomFactor);
        // Inverse of: screenY = dstY + imgY * dstH / imgH
        return (int) Math.floor((screenY - dstY) * imgH / dstH);
    }
    
    /**
     * Convert image X coordinate to screen X coordinate (top-left corner of pixel).
     * Uses the same math as drawImage's internal pixel mapping.
     */
    private int imageToScreenX(double imgX) {
        if (currentImage == null) return 0;
        int imgW = currentImage.getWidth();
        int dstX = (int) Math.floor(imageOffsetX);
        int dstW = (int) Math.ceil(imgW * zoomFactor);
        return dstX + (int) Math.floor(imgX * dstW / imgW);
    }
    
    /**
     * Convert image Y coordinate to screen Y coordinate (top-left corner of pixel).
     * Uses the same math as drawImage's internal pixel mapping.
     */
    private int imageToScreenY(double imgY) {
        if (currentImage == null) return 0;
        int imgH = currentImage.getHeight();
        int dstY = (int) Math.floor(imageOffsetY);
        int dstH = (int) Math.ceil(imgH * zoomFactor);
        return dstY + (int) Math.floor(imgY * dstH / imgH);
    }
    
    /**
     * Get the screen pixel size for rendering a single image pixel.
     * At zoom > 1, this is ceil(zoomFactor) to ensure full coverage.
     * At zoom <= 1, this is 1.
     */
    private int getScreenPixelSize() {
        return Math.max(1, (int) Math.ceil(zoomFactor));
    }
    
    // Offscreen buffer for smooth rendering (like ImageJ's paintDoubleBuffered)
    private Image offScreenImage;
    private int offScreenWidth, offScreenHeight;
    
    // Background thread for slice loading (like ImageJ's StackWindow)
    // This decouples slider responsiveness from image loading
    private Thread sliceLoaderThread;
    private volatile boolean sliceLoaderDone = false;
    private volatile int pendingSlice = 0;
    private final Object sliceLoaderLock = new Object();
    
    // ====== THEME SYSTEM (Dark Mode Only) ======
    // Current theme colors (dark mode only)
    private static Color PRIMARY_BG;
    private static Color SECONDARY_BG;
    private static Color PANEL_BG;
    private static Color BORDER_COLOR;
    private static Color ACCENT_BLUE = new Color(66, 133, 244);       // Primary accent (Google Blue) - same for both themes
    private static Color ACCENT_BLUE_HOVER = new Color(82, 150, 255); // Hover state
    private static Color ACCENT_GREEN = new Color(52, 168, 83);       // Success/positive
    private static Color ACCENT_RED = new Color(234, 67, 53);         // Delete/negative
    private static Color ACCENT_ORANGE = new Color(255, 152, 0);      // Object occlusion
    private static Color ACCENT_YELLOW = new Color(251, 188, 4);      // Warning/attention / low-quality tracking

    // Occlusion type constants
    private static final int OCCLUSION_OUT_OF_PLANE = 0;  // Out of plane - no educated guess possible (red, X marker)
    private static final int OCCLUSION_OBJECT = 1;        // Object occlusion - overlapping objects (orange, + marker)
    private static final int OCCLUSION_LOW_QUALITY = 2;   // Low-quality tracking (yellow, circle marker)
    private static Color TEXT_PRIMARY_COLOR;
    private static Color TEXT_SECONDARY_COLOR;
    private static Color TEXT_DISABLED_COLOR;
    private static Color SURFACE_HOVER_COLOR;
    
    // Dark Theme Colors (only theme supported)
    private static final Color DARK_PRIMARY = new Color(25, 28, 33);
    private static final Color DARK_SECONDARY = new Color(32, 36, 42);
    private static final Color DARK_PANEL = new Color(40, 44, 52);
    private static final Color DARK_BORDER = new Color(55, 60, 70);
    private static final Color DARK_TEXT_PRIMARY = new Color(232, 234, 237);
    private static final Color DARK_TEXT_SECONDARY = new Color(154, 160, 166);
    private static final Color DARK_TEXT_DISABLED = new Color(95, 99, 104);
    private static final Color DARK_SURFACE_HOVER = new Color(50, 54, 62);
    
    // Legacy color references (for backward compatibility)
    private static Color PRIMARY_DARK;
    private static Color SECONDARY_DARK;
    private static Color PANEL_DARK;
    private static Color BORDER_DARK;
    private static Color TEXT_PRIMARY;
    private static Color TEXT_SECONDARY;
    private static Color TEXT_DISABLED;
    private static Color SURFACE_HOVER;
    
    // Initialize theme colors (dark mode only)
    static {
        applyThemeColors();
    }
    
    private static void applyThemeColors() {
        // Apply dark theme colors (only theme supported)
        PRIMARY_BG = DARK_PRIMARY;
        SECONDARY_BG = DARK_SECONDARY;
        PANEL_BG = DARK_PANEL;
        BORDER_COLOR = DARK_BORDER;
        TEXT_PRIMARY_COLOR = DARK_TEXT_PRIMARY;
        TEXT_SECONDARY_COLOR = DARK_TEXT_SECONDARY;
        TEXT_DISABLED_COLOR = DARK_TEXT_DISABLED;
        SURFACE_HOVER_COLOR = DARK_SURFACE_HOVER;
        // Update legacy references
        PRIMARY_DARK = PRIMARY_BG;
        SECONDARY_DARK = SECONDARY_BG;
        PANEL_DARK = PANEL_BG;
        BORDER_DARK = BORDER_COLOR;
        TEXT_PRIMARY = TEXT_PRIMARY_COLOR;
        TEXT_SECONDARY = TEXT_SECONDARY_COLOR;
        TEXT_DISABLED = TEXT_DISABLED_COLOR;
        SURFACE_HOVER = SURFACE_HOVER_COLOR;
    }
    // Note: originalImp field was removed - it was never used and doubled memory requirements
    private int currentSlice = 1;
    private int totalSlices = 1;

    // Trajectory-based annotation data structures
    // Using HashMap for better performance - ordering preserved via iteration over sorted keys when needed
    private final Map<String, Map<Integer, Point>> trackAnnotations = new HashMap<>(32);
    private final Map<String, Color> trackColors = new HashMap<>(32);
    private String selectedTrackId = null;
    private int trackCounter = 1;
    private int colorIndex = 0;

    private Double viewMin = null, viewMax = null;

    // Optical flow computation and visualization state
    private boolean opticalFlowComputed = false;
    private String currentVideoPath = null;         // Original video path (for display/export)
    private String workingVideoPath = null;         // Path used for backend operations (may be compressed temp file)
    private String tempCompressedVideoPath = null;  // Path to temporary compressed video file (to clean up on exit)
    
    // Remember last directory for each file operation type (persists across sessions)
    private File lastOpenedVideoDirectory = null;   // Open Video file explorer
    private File lastExportVideoDirectory = null;   // Export Video with tracks
    private File lastExportAnnotationsDirectory = null;  // Export annotations
    private File lastImportAnnotationsDirectory = null;  // Import annotations
    private final List<String> recentVideoPaths = new ArrayList<>();
    private boolean annotationsDirty = false;
    private boolean followTrackDuringPlayback = true;
    private boolean onionSkinEnabled = false;
    private BufferedImage onionSkinImage = null;
    private int onionSkinSourceSlice = -1;
    private Timer autosaveTimer;
    private JMenu recentMenu;
    private JMenuItem undoMenuItem;
    private JMenuItem redoMenuItem;
    private JCheckBoxMenuItem followTrackMenuItem;
    private JCheckBoxMenuItem onionSkinMenuItem;
    private static final int MAX_UNDO_LEVELS = 50;
    private static final int AUTOSAVE_INTERVAL_MS = 2 * 60 * 1000;
    
    private ImagePlus flowVisualization = null;
    private boolean showingFlowViz = false;

    private final VideoBatchCoordinator batchCoordinator = new VideoBatchCoordinator();
    private JPanel batchStrip;
    private JPanel batchBanner;
    private JMenuItem splitClipsMenuItem;
    private JMenuItem fillClipsMenuItem;
    private VideoBatchPanel.Listener batchUiListener;
    private boolean batchSwitchInProgress;
    private final AtomicBoolean batchFillCancelled = new AtomicBoolean(false);
    
    // Toolbar components used outside initUI
    private JTextField gotoFrameField = null;       // Frame input field
    private JButton gotoFrameButton = null;         // Go To button
    private JButton playButton = null;              // Play button
    private JTextField fpsField = null;             // FPS input
    private JButton openButton = null;              // Open File button
    private JButton exportVideoButton = null;       // Export Video button
    private JButton importButton = null;            // Import button
    private JButton exportButton = null;            // Export button
    private JButton helpButton = null;              // Help button
    private JButton updateButton = null;            // Check GitHub for software updates
    private JButton flowVizToggle = null;           // Flow Viz button
    
    // Video pane overlay controls (positioned on top of the video area)
    private JPanel videoOverlayPanel = null;        // Container for overlay controls using JLayeredPane
    private JPanel cursorOverlayPanel = null;       // Top-left: cursor size and shape controls
    private JPanel zoomOverlayPanel = null;         // Bottom-right: zoom and pixel value controls
    private JSlider cursorSizeSlider = null;        // Slider for cursor size
    private JLabel cursorSizeValueLabel = null;     // Label showing cursor size value
    private JCheckBox circleCheckbox = null;        // Circle mode checkbox
    private JCheckBox opaqueCheckbox = null;        // Opaque mode checkbox
    private JCheckBox persistentCheckbox = null;    // Persistent mode checkbox
    
    // Zoom controls (in video overlay)
    private JLabel zoomLabel = null;                // Shows current zoom level (e.g., "100%")
    private JButton zoomInButton = null;            // Zoom in button
    private JButton zoomOutButton = null;           // Zoom out button
    private JButton zoomFitButton = null;           // Fit to window button
    private JButton zoomResetButton = null;         // Reset to 100% button
    
    // Left Configuration Panel (collapsible settings panel)
    private JPanel configurationSection = null;     // Main container for left config panel
    private JPanel configurationContent = null;     // Content area inside the panel
    private boolean configPanelCollapsed = false;   // Whether the panel is collapsed
    private int configPanelWidth = 420;             // Width of config panel when expanded
    
    // Right Annotation Panel (collapsible tracks panel)
    private JPanel annotationSection = null;        // Main container for right annotation panel
    private boolean annotationPanelCollapsed = false; // Whether the annotation panel is collapsed
    private int annotationPanelWidth = 340;         // Width of annotation panel when expanded
    
    // Split panes for resizable panels
    private JSplitPane leftSplitPane = null;        // Split pane for left panel and center
    private JSplitPane rightSplitPane = null;       // Split pane for center and right panel
    
    // Configuration panel UI components (need to be accessible for save/load)
    private JComboBox<String> cfgFlowMethodCombo = null;
    private JSpinner cfgDisDownsampleSpinner = null;
    private JCheckBox cfgAutoComputeCheck = null;
    private JComboBox<String> cfgTrackingModeCombo = null;
    private JCheckBox cfgLocalCorrectionCheckbox = null;
    private JSpinner cfgLocalWindowSpinner = null;
    private JCheckBox cfgBlobDetectionCheckbox = null;
    private JSpinner cfgBlobSearchRadiusSpinner = null;
    private JSpinner cfgBlobRadiusSpinner = null;
    private JPanel cfgBlobParamsPanel = null;
    private JComboBox<String> cfgCorrectionMethodCombo = null;  // Correction method: full_blend, blob_assisted or anchortrack
    private JSpinner cfgObjectRadiusSpinner = null;              // AnchorTrack object radius (px)
    private JCheckBox cfgCropDetectionCheckbox = null;           // AnchorTrack: blob search in window only
    private String lastStatusMessage = "";                      // Plain text of the last setStatus call
    /** AnchorTrack's "check this frame next" per track (see anchorTrackSuggestion). */
    private final Map<String, FrameSuggestion> anchorTrackSuggestions = new HashMap<>();

    private static final class FrameSuggestion {
        final String videoPath;
        final int frame;  // 0-indexed global frame

        FrameSuggestion(String videoPath, int frame) {
            this.videoPath = videoPath;
            this.frame = frame;
        }
    }
    private boolean isUpdatingConfigPanel = false;  // Flag to prevent recursive config updates
    
    
    // Video format metadata for coordinate system transformations
    private boolean isAviDownsampled = false;
    private double scaleFactorX = 1.0;
    private double scaleFactorY = 1.0;
    
    // Application configuration management
    private Properties config = new Properties();
    private static final String CONFIG_FILE = "config.properties";
    
    private final Map<String, List<Anchor>> trackAnchors = new LinkedHashMap<>();
    private boolean correctionMode = false;
    
    // Multi-seed trajectory optimization state tracking
    private final Map<String, Boolean> trackOptimized = new HashMap<>();  // Maintains optimization completion status per trajectory
    private final Map<String, Boolean> trackSelected = new HashMap<>();   // Maintains selection state for batch optimization operations
    
    // Time tracking for user productivity metrics
    // Tracks how long each track takes to complete (create + all corrections)
    private final Map<String, Long> trackTotalTime = new HashMap<>();     // Total accumulated time in milliseconds
    private final Map<String, Long> trackStartTime = new HashMap<>();     // Timestamp when track work started (0 if paused/completed)
    private final Map<String, Boolean> trackCompleted = new HashMap<>();  // Whether track is marked as complete
    private long sessionStartTime = 0;  // When the first track was created (for total session time)
    
    // Track trimming/clipping state
    // Stores the original (untrimmed) track data so editing can restore to pre-trim state
    private final Map<String, Map<Integer, Point>> trackUntrimmedAnnotations = new HashMap<>();  // Original annotations before trim
    private final Map<String, List<Anchor>> trackUntrimmedAnchors = new HashMap<>();  // Original anchors before trim
    private final Map<String, int[]> trackTrimRange = new HashMap<>();  // [startFrame, endFrame] inclusive (0-indexed)
    
    // Occlusion segments state (stretches where the object is hidden)
    // Stores OCCLUSION segments (frames where object is NOT visible)
    // Each segment is an int[3] array: [startFrame, endFrame, type] inclusive (0-indexed)
    // type: 0 = OCCLUSION_OUT_OF_PLANE, 1 = OCCLUSION_OBJECT, 2 = OCCLUSION_LOW_QUALITY
    // Frames INSIDE these segments are occluded; frames OUTSIDE are visible
    // Legacy int[2] arrays (no type) are treated as OCCLUSION_OUT_OF_PLANE for backward compatibility
    private final Map<String, List<int[]>> trackOcclusionSegments = new HashMap<>();  // List of [start, end, type] occlusion segments
    // Legacy alias for compatibility - now refers to occlusion segments (inverted logic handled in code)
    private final Map<String, List<int[]>> trackVisibleSegments = trackOcclusionSegments;  // Alias for backward compatibility

    // Track label (a category from the label list) and free-text note, by track
    private final Map<String, String> trackLabels = new HashMap<>();
    private final Map<String, String> trackNotes = new HashMap<>();
    // Physical scale of the open video (pixel size, frame interval)
    private Calibration calibration = Calibration.NONE;

    // What the annotator does, for the activity log and the tutorial
    private final AnnotationEvents events = new AnnotationEvents();
    private String navigationSource = null;  // how the next frame change was made (slider, step, review...)
    private Tutorial tutorial;
    private int lastEventFrame = -1;
    
    // Occlusion mode state (in-place multi-segment editor)
    private boolean occlusionModeActive = false;           // Whether occlusion mode is currently active
    private String occlusionModeTrackId = null;            // Track being edited for occlusions
    private int occlusionModeMinFrame = 0;                 // Track's minimum frame (0-indexed)
    private int occlusionModeMaxFrame = 0;                 // Track's maximum frame (0-indexed)
    private List<int[]> occlusionModeSegments = null;      // Current OCCLUSION segments being edited [start, end, type]
    private int occlusionModePendingStart = -1;            // Start frame of pending occlusion segment (-1 if not pending)
    private int occlusionModeSelectedType = OCCLUSION_OUT_OF_PLANE; // Currently selected occlusion type from dropdown
    private int occlusionModeDraggingSegmentIdx = -1;      // Index of segment being dragged (-1 if none)
    private boolean occlusionModeDraggingStart = false;    // True if dragging start of segment
    private boolean occlusionModeDraggingEnd = false;      // True if dragging end of segment
    private JPanel occlusionModeControlPanel = null;       // Control panel shown during occlusion mode
    private JLabel occlusionModeInfoLabel = null;          // Label showing occlusion info
    private JButton occlusionModeAddButton = null;         // Add/End occlusion segment button (changes state)
    private JComboBox<String> occlusionModeTypeCombo = null; // Dropdown for occlusion type selection
    private int frameBeforeOcclusionMode = 1;              // Frame that was shown before entering occlusion mode
    
    // Batch operation buttons in tracks header
    private JButton batchCompleteBtn = null;               // Mark selected tracks complete button (disabled when all selected are complete)
    
    // Trim mode state (in-place range slider for trimming)
    private boolean trimModeActive = false;           // Whether trim mode is currently active
    private String trimModeTrackId = null;            // Track being trimmed
    private int trimModeMinFrame = 0;                 // Track's minimum frame (0-indexed)
    private int trimModeMaxFrame = 0;                 // Track's maximum frame (0-indexed)
    private int trimModeStartValue = 0;               // Current start selection (0-indexed)
    private int trimModeEndValue = 0;                 // Current end selection (0-indexed)
    private boolean trimModeDraggingStart = false;    // True if dragging start thumb
    private boolean trimModeDraggingEnd = false;      // True if dragging end thumb
    private JPanel trimModeControlPanel = null;       // Control panel shown during trim mode
    private JLabel trimModeInfoLabel = null;          // Label showing trim info
    private int frameBeforeTrimMode = 1;              // Frame that was shown before entering trim mode
    
    // Server management
    private boolean serverWasRunningOnStart = false;
    private boolean serverAvailable = false;  // Whether server is ready for tracking operations
    private volatile boolean serverOperationInProgress = false;  // Prevents concurrent server operations
    private volatile boolean serverCancellationInProgress = false;  // True after user hits Cancel until worker/server finishes

    /**
     * Gate for long-running tracking-server operations.
     * If a cancel has been requested, show a "Cancelling..." popup to prevent immediate re-run.
     */
    private boolean blockIfServerBusy(String requestedOperationName) {
        if (!serverOperationInProgress && !serverCancellationInProgress) {
            return false;
        }

        if (serverCancellationInProgress) {
            JOptionPane.showMessageDialog(frame,
                "Cancelling operation in progress.\n\n" +
                "Please wait for the cancellation to finish before starting a new operation." +
                (requestedOperationName != null && !requestedOperationName.isBlank()
                    ? "\n\nRequested: " + requestedOperationName
                    : ""),
                "Cancelling Operation In Progress",
                JOptionPane.INFORMATION_MESSAGE);
        } else {
            JOptionPane.showMessageDialog(frame,
                "Another operation is still in progress.\n\n" +
                "Please wait for it to complete before starting a new one.",
                "Operation In Progress",
                JOptionPane.WARNING_MESSAGE);
        }
        return true;
    }

    /**
     * Generates a visually distinct RGB color for trajectory visualization.
     * Colors are selected from a constrained gamut to ensure visibility against typical backgrounds.
     * Optimized: Uses ThreadLocalRandom for better performance in concurrent scenarios.
     * @return A randomly generated Color with fixed alpha transparency
     */
    private Color generateRandomColor() {
        java.util.concurrent.ThreadLocalRandom random = java.util.concurrent.ThreadLocalRandom.current();
        // Generate bright, visible colors (avoiding too dark colors)
        int r = random.nextInt(50, 256); // 50-255
        int g = random.nextInt(50, 256); // 50-255
        int b = random.nextInt(50, 256); // 50-255
        return new Color(r, g, b, 200);
    }

    // Undo/Redo system
    private final Stack<AnnotationState> undoStack = new Stack<>();
    private final Stack<AnnotationState> redoStack = new Stack<>();

    private Point dragStartView = null;
    private Point dragStartMouse = null;  // Mouse position when drag started
    private double dragStartOffsetX = 0.0;  // Image offset when drag started
    private double dragStartOffsetY = 0.0;  // Image offset when drag started
    private Point hoverPoint = null;
    private int hoverCursorSize = 3;  // Size of hover cursor in pixels (odd numbers only: 3, 5, 7, ..., 51)
    private boolean cursorCircleMode = false;  // If true, draw circle instead of square
    private boolean cursorOpaqueMode = false;  // If true, fill the shape instead of just outline
    private boolean cursorPersistentMode = false;  // If true, apply cursor shape to all track points
    
    // Track quick-switch mode state (Shift+click feature)
    // Shift+click: Quick switch to track at clicked point
    // Ctrl+click: Toggle selection checkbox for track at clicked point (for batch operations)
    private boolean trackSwitchModeActive = false;  // True when Shift is held down
    private boolean multiSelectModeActive = false;  // True when Ctrl is held down (for multi-select preview)
    private String hoveredTrackId = null;  // Track ID under cursor in switch/multi-select mode (for visual feedback)

    private JLabel pageLabel;
    private JLabel pixelValueLabel;
    private JSlider frameSlider;
    private JPanel frameNavPanel;  // Reference to frame navigation panel for trim mode modifications
    
    // Slider zoom state - allows viewing a subset of frames for finer navigation
    private int sliderZoomStart = 1;      // First visible frame in zoomed view (1-indexed)
    private int sliderZoomEnd = 1;        // Last visible frame in zoomed view (1-indexed)
    private boolean sliderZoomed = false; // Whether slider is currently zoomed
    private JButton sliderZoomInButton;   // Zoom in button
    private JButton sliderZoomOutButton;  // Zoom out / reset button
    private JLabel sliderZoomLabel;       // Shows current zoom range

    private JPanel annotationPanel;
    private JScrollPane annotationScrollPane;  // Scroll pane for track list (for programmatic scrolling)
    private int rowHeight = 30;

    private Timer playTimer;

    private final int FRAME_JUMP_AMOUNT = 10;

    public static void main(String[] args) {
        // One RIPPLE per user: a second window would share the first one's tracking
        // engine, and closing either would stop it under the other. Wait briefly in
        // case the previous RIPPLE is still closing.
        if (!SingleInstanceGuard.acquire(SingleInstanceGuard.defaultLockFile(), 3_000)) {
            if (GraphicsEnvironment.isHeadless()) {
                System.err.println(SingleInstanceGuard.ALREADY_OPEN_MESSAGE);
            } else {
                try {
                    SwingUtilities.invokeAndWait(() -> JOptionPane.showMessageDialog(null,
                        SingleInstanceGuard.ALREADY_OPEN_MESSAGE, "RIPPLE", JOptionPane.INFORMATION_MESSAGE));
                } catch (Exception e) {
                    System.err.println(SingleInstanceGuard.ALREADY_OPEN_MESSAGE);
                }
            }
            System.exit(0);
        }
        SwingUtilities.invokeLater(() -> new VideoAnnotationTool().initUI());
    }

    private static class AnnotationState {
        Map<String, Map<Integer, Point>> trackAnnotations;
        Map<String, Color> trackColors;
        Map<String, List<Anchor>> trackAnchors;  // Changed from List<Point>
        Map<String, Boolean> trackOptimized;
        // NOTE: trackSelected and selectedTrackId are NOT saved in undo state
        // Selection is UI navigation, not data - undoing shouldn't change selection
        Map<String, Long> trackTotalTime;  // Time tracking
        Map<String, Long> trackStartTime;  // Time tracking
        Map<String, Boolean> trackCompleted;  // Completion state
        // Track trimming state
        Map<String, Map<Integer, Point>> trackUntrimmedAnnotations;  // Original annotations before trim
        Map<String, List<Anchor>> trackUntrimmedAnchors;  // Original anchors before trim
        Map<String, int[]> trackTrimRange;  // Trim range per track
        // Occlusion segments state
        Map<String, List<int[]>> trackVisibleSegments;  // Visible segments per track
        Map<String, String> trackLabels;
        Map<String, String> trackNotes;
        int trackCounter;
        int colorIndex;
        boolean correctionMode;
        String operationDescription;  // Description of what operation this state was saved before

        AnnotationState(Map<String, Map<Integer, Point>> tracks, 
                       Map<String, Color> colors,
                       Map<String, List<Anchor>> anchors,  // Changed parameter type
                       Map<String, Boolean> optimized,
                       Map<String, Long> totalTime,
                       Map<String, Long> startTime,
                       Map<String, Boolean> completed,
                       Map<String, Map<Integer, Point>> untrimmedAnnotations,
                       Map<String, List<Anchor>> untrimmedAnchors,
                       Map<String, int[]> trimRange,
                       Map<String, List<int[]>> visibleSegments,
                       Map<String, String> labels,
                       Map<String, String> notes,
                       int counter,
                       int colorIdx, 
                       boolean corrMode,
                       String opDescription) {
            this.trackAnnotations = deepCopyTracks(tracks);
            this.trackColors = new HashMap<>(colors);
            this.trackAnchors = deepCopyAnchors(anchors);  // Changed method call
            this.trackOptimized = new HashMap<>(optimized);
            this.trackTotalTime = new HashMap<>(totalTime);
            this.trackStartTime = new HashMap<>(startTime);
            this.trackCompleted = new HashMap<>(completed);
            this.trackUntrimmedAnnotations = deepCopyTracks(untrimmedAnnotations);
            this.trackUntrimmedAnchors = deepCopyAnchors(untrimmedAnchors);
            this.trackTrimRange = deepCopyTrimRange(trimRange);
            this.trackVisibleSegments = deepCopyVisibleSegments(visibleSegments);
            this.trackLabels = new HashMap<>(labels);
            this.trackNotes = new HashMap<>(notes);
            this.trackCounter = counter;
            this.colorIndex = colorIdx;
            this.correctionMode = corrMode;
            this.operationDescription = opDescription;
        }

        private static Map<String, Map<Integer, Point>> deepCopyTracks(Map<String, Map<Integer, Point>> original) {
            // Pre-size the map for better performance
            Map<String, Map<Integer, Point>> copy = new LinkedHashMap<>(original.size());
            for (Map.Entry<String, Map<Integer, Point>> entry : original.entrySet()) {
                Map<Integer, Point> originalFrameMap = entry.getValue();
                Map<Integer, Point> frameCopy = new HashMap<>(originalFrameMap.size());
                for (Map.Entry<Integer, Point> frameEntry : originalFrameMap.entrySet()) {
                    frameCopy.put(frameEntry.getKey(), new Point(frameEntry.getValue()));
                }
                copy.put(entry.getKey(), frameCopy);
            }
            return copy;
        }
        
        private static Map<String, List<Anchor>> deepCopyAnchors(Map<String, List<Anchor>> original) {
            Map<String, List<Anchor>> copy = new LinkedHashMap<>();
            for (Map.Entry<String, List<Anchor>> entry : original.entrySet()) {
                List<Anchor> anchorsCopy = new ArrayList<>();
                for (Anchor a : entry.getValue()) {
                    anchorsCopy.add(new Anchor(a));
                }
                copy.put(entry.getKey(), anchorsCopy);
            }
            return copy;
        }
        
        private static Map<String, int[]> deepCopyTrimRange(Map<String, int[]> original) {
            Map<String, int[]> copy = new HashMap<>();
            for (Map.Entry<String, int[]> entry : original.entrySet()) {
                int[] range = entry.getValue();
                copy.put(entry.getKey(), new int[]{range[0], range[1]});
            }
            return copy;
        }
        
        private static Map<String, List<int[]>> deepCopyVisibleSegments(Map<String, List<int[]>> original) {
            Map<String, List<int[]>> copy = new HashMap<>();
            for (Map.Entry<String, List<int[]>> entry : original.entrySet()) {
                List<int[]> segmentsCopy = new ArrayList<>();
                for (int[] segment : entry.getValue()) {
                    // Handle both legacy int[2] and new int[3] (with type) arrays
                    segmentsCopy.add(java.util.Arrays.copyOf(segment, Math.max(segment.length, 3)));
                }
                copy.put(entry.getKey(), segmentsCopy);
            }
            return copy;
        }
    }

    /**
     * Save current state to undo stack with a description.
     * Call this BEFORE making any undoable changes.
     * @param description A brief description of the operation about to be performed
     */
    private void saveState(String description) {
        undoStack.push(new AnnotationState(trackAnnotations, trackColors, trackAnchors,
                                           trackOptimized,
                                           trackTotalTime, trackStartTime, trackCompleted,
                                           trackUntrimmedAnnotations, trackUntrimmedAnchors, trackTrimRange,
                                           trackVisibleSegments,
                                           trackLabels, trackNotes,
                                           trackCounter, colorIndex, correctionMode, description));
        while (undoStack.size() > MAX_UNDO_LEVELS) {
            undoStack.remove(0);
        }
        redoStack.clear();
        markAnnotationsDirty();
        updateUndoRedoMenuItems();
    }
    
    /**
     * Save current state to undo stack (legacy method without description).
     * Prefer using saveState(String description) for better debugging.
     */
    private void saveState() {
        saveState("Unknown operation");
    }

    private void undo() {
        if (undoStack.isEmpty()) return;
        
        // Exit trim mode if active (undo could change track state)
        if (trimModeActive) {
            cancelTrimMode();
        }
        
        // Pause any active track timer before restoring state
        // This ensures time is properly accumulated before we overwrite trackStartTime
        if (selectedTrackId != null) {
            pauseTrackTimer(selectedTrackId);
        }
        
        // Save current state to redo stack (for redo operation)
        redoStack.push(new AnnotationState(trackAnnotations, trackColors, trackAnchors,
                                           trackOptimized,
                                           trackTotalTime, trackStartTime, trackCompleted,
                                           trackUntrimmedAnnotations, trackUntrimmedAnchors, trackTrimRange,
                                           trackVisibleSegments,
                                           trackLabels, trackNotes,
                                           trackCounter, colorIndex, correctionMode, "Redo point"));
        
        AnnotationState state = undoStack.pop();
        
        // Restore data state (but NOT selection state - selection is UI navigation, not data)
        trackAnnotations.clear();
        trackAnnotations.putAll(state.trackAnnotations);
        trackColors.clear();
        trackColors.putAll(state.trackColors);
        trackAnchors.clear();
        trackAnchors.putAll(state.trackAnchors);
        trackOptimized.clear();
        trackOptimized.putAll(state.trackOptimized);
        // NOTE: trackSelected is NOT restored - selection changes are not undoable
        trackTotalTime.clear();
        trackTotalTime.putAll(state.trackTotalTime);
        trackStartTime.clear();
        trackStartTime.putAll(state.trackStartTime);
        trackCompleted.clear();
        trackCompleted.putAll(state.trackCompleted);
        trackUntrimmedAnnotations.clear();
        trackUntrimmedAnnotations.putAll(state.trackUntrimmedAnnotations);
        trackUntrimmedAnchors.clear();
        trackUntrimmedAnchors.putAll(state.trackUntrimmedAnchors);
        trackTrimRange.clear();
        trackTrimRange.putAll(state.trackTrimRange);
        trackVisibleSegments.clear();
        trackVisibleSegments.putAll(state.trackVisibleSegments);
        trackLabels.clear();
        trackLabels.putAll(state.trackLabels);
        trackNotes.clear();
        trackNotes.putAll(state.trackNotes);
        // NOTE: selectedTrackId is NOT restored - selection is not undoable
        // But if the selected track was deleted, we need to clear selection
        if (selectedTrackId != null && !trackAnnotations.containsKey(selectedTrackId)) {
            selectedTrackId = null;
            // Select first available track if any
            if (!trackAnnotations.isEmpty()) {
                selectedTrackId = getSortedTrackIds().get(0);
            }
        }
        trackCounter = state.trackCounter;
        colorIndex = state.colorIndex;
        correctionMode = state.correctionMode;
        
        // Show what was undone
        setStatus("Undo: " + state.operationDescription);
        events.emit(AnnotationEvents.Type.UNDO, "operation", state.operationDescription);
        markAnnotationsDirty();
        updateUndoRedoMenuItems();
        
        loadSliceImage();
        refreshAnnotationList();
        frameSlider.repaint(); // Update slider to show anchor points
    }

    private void redo() {
        if (redoStack.isEmpty()) return;
        
        // Exit trim mode if active (redo could change track state)
        if (trimModeActive) {
            cancelTrimMode();
        }
        
        // Pause any active track timer before restoring state
        // This ensures time is properly accumulated before we overwrite trackStartTime
        if (selectedTrackId != null) {
            pauseTrackTimer(selectedTrackId);
        }
        
        // Save current state to undo stack
        undoStack.push(new AnnotationState(trackAnnotations, trackColors, trackAnchors,
                                           trackOptimized,
                                           trackTotalTime, trackStartTime, trackCompleted,
                                           trackUntrimmedAnnotations, trackUntrimmedAnchors, trackTrimRange,
                                           trackVisibleSegments,
                                           trackLabels, trackNotes,
                                           trackCounter, colorIndex, correctionMode, "Undo point"));
        
        AnnotationState state = redoStack.pop();
        
        // Restore data state (but NOT selection state - selection is UI navigation, not data)
        trackAnnotations.clear();
        trackAnnotations.putAll(state.trackAnnotations);
        trackColors.clear();
        trackColors.putAll(state.trackColors);
        trackAnchors.clear();
        trackAnchors.putAll(state.trackAnchors);
        trackOptimized.clear();
        trackOptimized.putAll(state.trackOptimized);
        // NOTE: trackSelected is NOT restored - selection changes are not undoable
        trackTotalTime.clear();
        trackTotalTime.putAll(state.trackTotalTime);
        trackStartTime.clear();
        trackStartTime.putAll(state.trackStartTime);
        trackCompleted.clear();
        trackCompleted.putAll(state.trackCompleted);
        trackUntrimmedAnnotations.clear();
        trackUntrimmedAnnotations.putAll(state.trackUntrimmedAnnotations);
        trackUntrimmedAnchors.clear();
        trackUntrimmedAnchors.putAll(state.trackUntrimmedAnchors);
        trackTrimRange.clear();
        trackTrimRange.putAll(state.trackTrimRange);
        trackVisibleSegments.clear();
        trackVisibleSegments.putAll(state.trackVisibleSegments);
        trackLabels.clear();
        trackLabels.putAll(state.trackLabels);
        trackNotes.clear();
        trackNotes.putAll(state.trackNotes);
        // NOTE: selectedTrackId is NOT restored - selection is not undoable
        // But if the selected track was deleted, we need to handle it
        if (selectedTrackId != null && !trackAnnotations.containsKey(selectedTrackId)) {
            selectedTrackId = null;
            if (!trackAnnotations.isEmpty()) {
                selectedTrackId = getSortedTrackIds().get(0);
            }
        }
        trackCounter = state.trackCounter;
        colorIndex = state.colorIndex;
        correctionMode = state.correctionMode;
        
        // Show what was redone
        setStatus("Redo: " + state.operationDescription);
        events.emit(AnnotationEvents.Type.REDO, "operation", state.operationDescription);
        markAnnotationsDirty();
        updateUndoRedoMenuItems();
        
        loadSliceImage();
        refreshAnnotationList();
        frameSlider.repaint(); // Update slider to show anchor points
    }

    private void markAnnotationsDirty() {
        if (!annotationsDirty) {
            annotationsDirty = true;
            updateWindowTitle();
        }
    }

    private void markAnnotationsClean() {
        annotationsDirty = false;
        updateWindowTitle();
        deleteAutosaveFile();
    }

    private void updateWindowTitle() {
        if (frame == null) {
            return;
        }
        String title = "RIPPLE \u2014 Video Annotation Tool";
        if (currentVideoPath != null) {
            title = "RIPPLE \u2014 " + new File(currentVideoPath).getName();
        }
        if (annotationsDirty) {
            title += " *";
        }
        frame.setTitle(title);
    }

    private void updateUndoRedoMenuItems() {
        if (undoMenuItem != null) {
            if (undoStack.isEmpty()) {
                undoMenuItem.setText("  Undo");
                undoMenuItem.setEnabled(false);
            } else {
                undoMenuItem.setText("  Undo: " + undoStack.peek().operationDescription);
                undoMenuItem.setEnabled(true);
            }
        }
        if (redoMenuItem != null) {
            if (redoStack.isEmpty()) {
                redoMenuItem.setText("  Redo");
                redoMenuItem.setEnabled(false);
            } else {
                redoMenuItem.setText("  Redo: " + redoStack.peek().operationDescription);
                redoMenuItem.setEnabled(true);
            }
        }
    }

    private boolean isEditingTextComponent() {
        Component focus = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
        while (focus != null) {
            if (focus instanceof JTextField || focus instanceof JTextArea || focus instanceof JTextPane
                || focus instanceof JComboBox || focus instanceof JSpinner) {
                return true;
            }
            focus = focus.getParent();
        }
        return false;
    }

    private JMenu createStyledMenu(String label) {
        JMenu menu = new JMenu(label);
        menu.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        menu.setForeground(TEXT_PRIMARY);
        menu.setOpaque(false);
        return menu;
    }

    private JMenuItem createStyledMenuItem(String label) {
        JMenuItem item = new JMenuItem(label);
        item.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        item.setBackground(PANEL_DARK);
        item.setForeground(TEXT_PRIMARY);
        item.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        return item;
    }

    private void persistChooserDirectories() {
        UserSessionPreferences.writeDirectories(config,
            lastOpenedVideoDirectory, lastExportAnnotationsDirectory, lastImportAnnotationsDirectory);
        config.setProperty(UserSessionPreferences.KEY_RECENT, UserSessionPreferences.encodeRecent(recentVideoPaths));
        config.setProperty(UserSessionPreferences.KEY_FOLLOW_TRACK, String.valueOf(followTrackDuringPlayback));
        config.setProperty(UserSessionPreferences.KEY_ONION_SKIN, String.valueOf(onionSkinEnabled));
        saveConfig();
    }

    private void loadUiPreferences() {
        recentVideoPaths.clear();
        recentVideoPaths.addAll(UserSessionPreferences.parseRecent(
            config.getProperty(UserSessionPreferences.KEY_RECENT, "")));
        lastOpenedVideoDirectory = UserSessionPreferences.directoryOrNull(
            config.getProperty(UserSessionPreferences.KEY_LAST_DIR_VIDEO, ""));
        lastExportAnnotationsDirectory = UserSessionPreferences.directoryOrNull(
            config.getProperty(UserSessionPreferences.KEY_LAST_DIR_EXPORT, ""));
        lastImportAnnotationsDirectory = UserSessionPreferences.directoryOrNull(
            config.getProperty(UserSessionPreferences.KEY_LAST_DIR_IMPORT, ""));
        followTrackDuringPlayback = UserSessionPreferences.getBoolean(
            config, UserSessionPreferences.KEY_FOLLOW_TRACK, true);
        onionSkinEnabled = UserSessionPreferences.getBoolean(
            config, UserSessionPreferences.KEY_ONION_SKIN, false);
    }

    private void rememberRecentVideo(String path) {
        if (tutorial != null && tutorial.isSampleFile(path)) {
            return;  // the tutorial's practice copy
        }
        if (path == null || path.trim().isEmpty()) {
            return;
        }
        List<String> updated = UserSessionPreferences.addRecent(recentVideoPaths, path);
        recentVideoPaths.clear();
        recentVideoPaths.addAll(updated);
        persistChooserDirectories();
        refreshRecentMenu();
    }

    private void refreshRecentMenu() {
        if (recentMenu == null) {
            return;
        }
        recentMenu.removeAll();
        int added = 0;
        for (String path : recentVideoPaths) {
            File file = new File(path);
            if (!file.isFile()) {
                continue;
            }
            JMenuItem item = createStyledMenuItem("  " + file.getName() + "  ");
            item.setToolTipText(path);
            item.addActionListener(e -> openTiff(pageLabel, file));
            recentMenu.add(item);
            added++;
        }
        recentMenu.setEnabled(added > 0);
        if (added == 0) {
            JMenuItem empty = createStyledMenuItem("  No recent videos  ");
            empty.setEnabled(false);
            recentMenu.add(empty);
        }
    }

    /**
     * @return true if the caller may discard or replace the current session
     */
    private boolean confirmDiscardOrSave(String action) {
        if (!annotationsDirty || trackAnnotations.isEmpty()) {
            return true;
        }
        int choice = JOptionPane.showOptionDialog(
            frame,
            "Save annotations before " + action + "?\n\nUnsaved changes will be lost.",
            "Unsaved annotations",
            JOptionPane.YES_NO_CANCEL_OPTION,
            JOptionPane.WARNING_MESSAGE,
            null,
            new String[]{"Save", "Don't Save", "Cancel"},
            "Save");
        if (choice == 0) {
            exportAnnotations();
            return !annotationsDirty;
        }
        return choice == 1;
    }

    private File autosaveFile() {
        if (currentVideoPath == null) {
            return null;
        }
        return UserSessionPreferences.autosaveFile(new File(currentVideoPath));
    }

    private void deleteAutosaveFile() {
        File file = autosaveFile();
        if (file != null && file.exists()) {
            file.delete();
        }
    }

    private void startAutosaveTimer() {
        if (autosaveTimer != null) {
            autosaveTimer.stop();
        }
        autosaveTimer = new Timer(AUTOSAVE_INTERVAL_MS, e -> silentAutosave());
        autosaveTimer.setRepeats(true);
        autosaveTimer.start();
    }

    private void silentAutosave() {
        if (!annotationsDirty || imp == null || trackAnnotations.isEmpty()) {
            return;
        }
        File file = autosaveFile();
        if (file == null) {
            return;
        }
        try {
            if (batchCoordinator.isEnabled()) {
                if (!saveWorkingClipSilent()) {
                    throw new IOException("Could not save the current clip");
                }
            }
            exportToJson(file, ExportContent.RICH);
            java.time.LocalTime now = java.time.LocalTime.now();
            setStatus(String.format("Autosaved %02d:%02d", now.getHour(), now.getMinute()));
        } catch (Exception ex) {
            System.err.println("Autosave failed: " + ex.getMessage());
        }
    }

    private void offerAutosaveRestore() {
        File file = autosaveFile();
        if (file == null || !file.exists() || file.length() == 0) {
            return;
        }
        int choice = JOptionPane.showConfirmDialog(
            frame,
            "Found an autosave for this video:\n" + file.getName() + "\n\nRestore it?",
            "Restore autosave",
            JOptionPane.YES_NO_OPTION,
            JOptionPane.QUESTION_MESSAGE);
        if (choice != JOptionPane.YES_OPTION) {
            return;
        }
        try {
            String content = new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
            importFromJson(content, false, 0);
            ensureFirstTrackSelected();
            loadSliceImage();
            refreshAnnotationList();
            annotationsDirty = false;
            updateWindowTitle();
            setStatus("Restored autosave");
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(frame,
                "Could not restore autosave:\n" + ex.getMessage(),
                "Autosave",
                JOptionPane.ERROR_MESSAGE);
        }
    }

    private void togglePlayback() {
        if (playButton == null || trimModeActive || imp == null) {
            return;
        }
        for (ActionListener listener : playButton.getActionListeners()) {
            listener.actionPerformed(new ActionEvent(playButton, ActionEvent.ACTION_PERFORMED, "shortcut"));
        }
    }

    /** Store (or clear, when null) AnchorTrack's suggested frame for a track. Call on the EDT. */
    private void recordAnchorTrackSuggestion(String trackId, Integer frame) {
        if (trackId == null) {
            return;
        }
        if (frame == null) {
            anchorTrackSuggestions.remove(trackId);
        } else {
            anchorTrackSuggestions.put(trackId, new FrameSuggestion(currentVideoPath, frame));
            events.emit(AnnotationEvents.Type.SUGGESTION_SHOWN, "track", trackId, "target", frame);
        }
        if (frameSlider != null) {
            frameSlider.repaint();
        }
    }

    /** Same as recordAnchorTrackSuggestion, from a background thread. */
    private void recordAnchorTrackSuggestionLater(String trackId, Integer frame) {
        SwingUtilities.invokeLater(() -> recordAnchorTrackSuggestion(trackId, frame));
    }

    /**
     * 0-indexed frame AnchorTrack is least sure about on this track, or null.
     * A suggestion is dropped once it no longer applies: another video is open,
     * the track is gone, or the user already placed an anchor on that frame.
     */
    private Integer anchorTrackSuggestion(String trackId) {
        FrameSuggestion suggestion = trackId == null ? null : anchorTrackSuggestions.get(trackId);
        if (suggestion == null || !Objects.equals(suggestion.videoPath, currentVideoPath)
                || !trackAnnotations.containsKey(trackId)) {
            return null;
        }
        List<Anchor> anchors = trackAnchors.get(trackId);
        if (anchors != null) {
            for (Anchor anchor : anchors) {
                if (anchor.frame == suggestion.frame) {
                    return null;
                }
            }
        }
        return suggestion.frame;
    }

    /** Append AnchorTrack's suggestion (if any) to a status message. */
    private String withAnchorTrackSuggestion(String trackId, String status) {
        Integer frame = anchorTrackSuggestion(trackId);
        if (frame == null) {
            return status;
        }
        return status + " \u00b7 AnchorTrack: check frame " + (frame + 1) + " next (G)";
    }

    private void jumpToAnchorTrackSuggestion() {
        if (selectedTrackId == null) {
            setStatus("Select a track to jump to its suggested frame");
            return;
        }
        Integer frame = anchorTrackSuggestion(selectedTrackId);
        if (frame == null) {
            setStatus("No suggested frame for " + selectedTrackId);
            return;
        }
        navigateVia("suggestion");
        events.emit(AnnotationEvents.Type.SUGGESTION_FOLLOWED, "track", selectedTrackId, "target", frame);
        goToFrame(frame + 1);
        setStatus("AnchorTrack: check " + selectedTrackId + " at frame " + (frame + 1)
            + ". Click the object to correct the track, or move on if it is right.");
    }

    private void jumpToAnchor(boolean next) {
        if (selectedTrackId == null) {
            setStatus("Select a track to jump anchors");
            return;
        }
        List<Anchor> anchors = trackAnchors.get(selectedTrackId);
        if (anchors == null || anchors.isEmpty()) {
            setStatus("No anchors on " + selectedTrackId);
            return;
        }
        List<Anchor> sorted = new ArrayList<>(anchors);
        sorted.sort(Comparator.comparingInt(a -> a.frame));
        int current = currentSlice - 1;
        Integer target = null;
        if (next) {
            for (Anchor anchor : sorted) {
                if (anchor.frame > current) {
                    target = anchor.frame;
                    break;
                }
            }
            if (target == null) {
                target = sorted.get(0).frame;
            }
        } else {
            for (int i = sorted.size() - 1; i >= 0; i--) {
                if (sorted.get(i).frame < current) {
                    target = sorted.get(i).frame;
                    break;
                }
            }
            if (target == null) {
                target = sorted.get(sorted.size() - 1).frame;
            }
        }
        navigateVia("anchor");
        events.emit(AnnotationEvents.Type.REVIEW_JUMP, "kind", "anchor", "direction", next ? "next" : "previous",
            "track", selectedTrackId, "target", target);
        goToFrame(target + 1);
        if (followTrackDuringPlayback) {
            focusOnTrack(selectedTrackId);
        }
        refreshAnnotationList();
        setStatus((next ? "Next" : "Previous") + " anchor on " + selectedTrackId + " (frame " + (target + 1) + ")");
    }

    private void jumpToReviewIssue(boolean next) {
        List<ReviewNavigator.Issue> issues = ReviewNavigator.findIssues(
            trackAnnotations, trackOcclusionSegments, trackOptimized, selectedTrackId);
        if (issues.isEmpty()) {
            setStatus("No review issues" + (selectedTrackId != null ? " on " + selectedTrackId : ""));
            return;
        }
        ReviewNavigator.Issue issue = next
            ? ReviewNavigator.next(issues, currentSlice - 1)
            : ReviewNavigator.previous(issues, currentSlice - 1);
        if (issue == null) {
            return;
        }
        selectedTrackId = issue.trackId;
        navigateVia("review");
        events.emit(AnnotationEvents.Type.REVIEW_JUMP, "kind", issue.statusLabel(), "direction", next ? "next" : "previous",
            "track", issue.trackId, "target", issue.frame);
        goToFrame(issue.frame + 1);
        if (followTrackDuringPlayback) {
            focusOnTrack(issue.trackId);
        }
        refreshAnnotationList();
        int index = ReviewNavigator.indexOf(issues, issue);
        setStatus("Review: " + issue.statusLabel() + " (" + (index + 1) + " of " + issues.size() + ")");
    }

    private void refreshOnionSkin() {
        if (!onionSkinEnabled || imp == null || currentSlice <= navigationMinSlice()) {
            onionSkinImage = null;
            onionSkinSourceSlice = -1;
            return;
        }
        int prev = currentSlice - 1;
        if (onionSkinSourceSlice == prev && onionSkinImage != null) {
            return;
        }
        try {
            ImagePlus sourceImage = showingFlowViz && flowVisualization != null ? flowVisualization : imp;
            int saved = sourceImage.getCurrentSlice();
            sourceImage.setSlice(prev);
            ImageProcessor ip = sourceImage.getProcessor().duplicate();
            if (!showingFlowViz && viewMin != null && viewMax != null) {
                ip.setMinAndMax(viewMin, viewMax);
            }
            onionSkinImage = ip.getBufferedImage();
            onionSkinSourceSlice = prev;
            sourceImage.setSlice(saved);
        } catch (Exception ex) {
            onionSkinImage = null;
            onionSkinSourceSlice = -1;
        }
    }

    private Color getTrackColor(String trackId) {
        if (batchCoordinator.isPreview()) {
            Color preview = batchCoordinator.getPreviewColors().get(trackId);
            if (preview != null) {
                return preview;
            }
        } else if (batchCoordinator.isEntireVideo()) {
            Color stitched = batchCoordinator.getStitchedColors().get(trackId);
            if (stitched != null) {
                return stitched;
            }
        }
        return trackColors.getOrDefault(trackId, new Color(255, 0, 0, 200)); // Default to red if not found
    }
    
    
    
    
    
    
    
    
    
    
    
    
    

    /**
     * config.properties in the RIPPLE folder, wherever RIPPLE was started from; for an
     * installed copy (which may not write to its own folder), in the user's data folder.
     */
    private static File configFile() {
        return isInstalledApp() ? new File(AppDirs.dataDir(), CONFIG_FILE)
            : new File(getApplicationDirectory(), CONFIG_FILE);
    }

    /** True for RIPPLE installed with an installer (the launcher sets ripple.installed). */
    static boolean isInstalledApp() {
        return Boolean.getBoolean("ripple.installed");
    }

    /** The Python that comes with installed RIPPLE, or null (source installs use conda). */
    private static File bundledPython() {
        File dir = new File(getApplicationDirectory(), "python");
        boolean windows = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
        File exe = windows ? new File(dir, "python.exe") : new File(dir, "bin/python3");
        return exe.isFile() ? exe : null;
    }

    /** Where file dialogs start: the RIPPLE folder of a source install, else the home folder. */
    private static File defaultChooserDirectory() {
        return isInstalledApp() ? new File(System.getProperty("user.home", ".")) : getApplicationDirectory();
    }

    private void loadConfig() {
        File configFile = configFile();
        File bundledDefaults = new File(getApplicationDirectory(), CONFIG_FILE);
        boolean haveDefaults = false;
        if (isInstalledApp() && bundledDefaults.isFile()) {
            try (FileInputStream fis = new FileInputStream(bundledDefaults)) {
                config.load(fis);
                haveDefaults = true;
            } catch (IOException e) {
                System.err.println("Failed to load default settings: " + e.getMessage());
            }
        }
        if (!configFile.exists() && haveDefaults) {
            return;
        }
        if (configFile.exists()) {
            try (FileInputStream fis = new FileInputStream(configFile)) {
                config.load(fis);
                setStatus("Configuration loaded from " + CONFIG_FILE);
            } catch (IOException e) {
                System.err.println("Failed to load config: " + e.getMessage());
                loadDefaultConfig();
            }
        } else {
            loadDefaultConfig();
        }
    }

    private void loadDefaultConfig() {
        config.setProperty("bash.script.path", "scripts/run_persistent_tracking.sh");
        config.setProperty("local.conda.env", "ripple-env");
        config.setProperty("local.socket.path", "/tmp/ripple-env.sock");
        config.setProperty("output.directory", "{VIDEO_DIR}");
        config.setProperty("auto.compute.optical.flow", "true");
        config.setProperty("cache.flow.to.disk", "true");  // Cache optical flow files to disk by default (reuse across sessions)
        config.setProperty("tracking.mode", "single-seed");  // "single-seed" or "multi-seed"
        config.setProperty("correction.local.mode", "false");  // Local correction mode (affects only nearby frames)
        config.setProperty("correction.local.window", "11");  // Window size for local corrections (±5 frames)
        saveConfig();
    }

    private void saveConfig() {
        File file = configFile();
        if (file.getParentFile() != null) {
            file.getParentFile().mkdirs();
        }
        try (FileOutputStream fos = new FileOutputStream(file)) {
            config.store(fos, "RIPPLE settings");
        } catch (IOException e) {
            System.err.println("Failed to save config: " + e.getMessage());
        }
    }
    
    /**
     * Format milliseconds as a human-readable time string.
     * @param millis Time in milliseconds
     * @return Formatted string like "2d 1h 23m 45s" or "1h 23m 45s" or "5m 30s" or "45s"
     */
    private String formatTime(long millis) {
        // Handle negative values (shouldn't happen, but be defensive)
        if (millis < 0) {
            return "0s (invalid)";
        }
        if (millis < 1000) {
            return "< 1s";
        }
        long seconds = millis / 1000;
        long minutes = seconds / 60;
        long hours = minutes / 60;
        long days = hours / 24;
        seconds = seconds % 60;
        minutes = minutes % 60;
        hours = hours % 24;
        
        if (days > 0) {
            return String.format("%dd %dh %dm %ds", days, hours, minutes, seconds);
        } else if (hours > 0) {
            return String.format("%dh %dm %ds", hours, minutes, seconds);
        } else if (minutes > 0) {
            return String.format("%dm %ds", minutes, seconds);
        } else {
            return String.format("%ds", seconds);
        }
    }
    
    /**
     * Start timing for a track. Called when a track is created or resumed.
     * @param trackId The track ID
     */
    private void startTrackTimer(String trackId) {
        // Initialize session start time if this is the first track
        if (sessionStartTime == 0) {
            sessionStartTime = System.currentTimeMillis();
        }
        
        // Only start if not already running
        if (trackStartTime.getOrDefault(trackId, 0L) == 0L) {
            trackStartTime.put(trackId, System.currentTimeMillis());
            // Initialize total time if not present
            if (!trackTotalTime.containsKey(trackId)) {
                trackTotalTime.put(trackId, 0L);
            }
            // Start the live time update timer to refresh time badges
            startLiveTimeUpdateTimer();
        }
    }
    
    /**
     * Pause timing for a track. Called when marking complete or switching tracks.
     * Accumulates elapsed time to total.
     * @param trackId The track ID
     */
    private void pauseTrackTimer(String trackId) {
        Long startTime = trackStartTime.get(trackId);
        if (startTime != null && startTime > 0) {
            long now = System.currentTimeMillis();
            long elapsed = now - startTime;
            // Only accumulate positive elapsed time (handles clock skew edge case)
            if (elapsed > 0) {
                long currentTotal = trackTotalTime.getOrDefault(trackId, 0L);
                if (currentTotal < 0) currentTotal = 0;  // Ensure non-negative base
                
                // Cap elapsed time to prevent unreasonably large values (max 24 hours per session)
                final long MAX_ELAPSED_MS = 24L * 60 * 60 * 1000;
                if (elapsed > MAX_ELAPSED_MS) {
                    System.err.println("Warning: Elapsed time for track " + trackId + " (" + (elapsed / 1000 / 60) + 
                        " min) exceeds 24h, capping to 24h. Possible system clock change.");
                    elapsed = MAX_ELAPSED_MS;
                }
                
                // Overflow-safe addition
                long newTotal = currentTotal + elapsed;
                if (newTotal < currentTotal) {
                    // Overflow occurred
                    newTotal = Long.MAX_VALUE;
                    System.err.println("Warning: Time overflow for track " + trackId + ", capping to max value");
                }
                trackTotalTime.put(trackId, newTotal);
            } else if (elapsed < -60000) {
                // Only warn if clock went backwards by more than 1 minute (ignore minor drift)
                System.err.println("Warning: System clock may have moved backwards for track " + trackId + 
                    " (elapsed=" + elapsed + "ms). Discarding this timing segment.");
            }
            trackStartTime.put(trackId, 0L); // Mark as paused
        }
    }
    
    /**
     * Get the current total time for a track (including any active timing).
     * @param trackId The track ID
     * @return Total time in milliseconds (guaranteed non-negative, capped to reasonable max)
     */
    private long getTrackTotalTime(String trackId) {
        // Max reasonable time: 30 days in milliseconds
        final long MAX_REASONABLE_TIME_MS = 30L * 24 * 60 * 60 * 1000;
        
        long total = trackTotalTime.getOrDefault(trackId, 0L);
        if (total < 0) total = 0;  // Ensure non-negative base
        if (total > MAX_REASONABLE_TIME_MS) total = MAX_REASONABLE_TIME_MS;  // Cap to reasonable max
        
        Long startTime = trackStartTime.get(trackId);
        if (startTime != null && startTime > 0) {
            // Add currently running time (only if positive to handle clock skew)
            long elapsed = System.currentTimeMillis() - startTime;
            if (elapsed > 0) {
                // Cap elapsed to 24 hours max per session
                if (elapsed > 24L * 60 * 60 * 1000) {
                    elapsed = 24L * 60 * 60 * 1000;
                }
                // Overflow-safe addition
                if (total <= Long.MAX_VALUE - elapsed && total + elapsed <= MAX_REASONABLE_TIME_MS) {
                    total += elapsed;
                } else {
                    total = MAX_REASONABLE_TIME_MS;
                }
            }
        }
        return total;
    }
    
    /**
     * Mark a track as complete. Stops the timer and prompts for trimming.
     * @param trackId The track ID
     */
    private void markTrackComplete(String trackId) {
        pauseTrackTimer(trackId);
        
        // Get the track's frame range
        Map<Integer, Point> frameMap = trackAnnotations.get(trackId);
        if (frameMap == null || frameMap.isEmpty()) {
            trackCompleted.put(trackId, true);
            refreshAnnotationList();
            imageLabel.repaint();
            setStatus(trackId + " marked complete (no points)");
            return;
        }
        
        // Find min and max frames
        int minFrame = Integer.MAX_VALUE;
        int maxFrame = Integer.MIN_VALUE;
        for (int frame : frameMap.keySet()) {
            minFrame = Math.min(minFrame, frame);
            maxFrame = Math.max(maxFrame, frame);
        }
        
        // Ask user if they want to mark occlusion segments
        final int trackMinFrame = minFrame;
        final int trackMaxFrame = maxFrame;
        
        int choice = JOptionPane.showConfirmDialog(frame,
            "Would you like to mark occlusion segments for " + trackId + "?\n\n" +
            "Track range: Frame " + (minFrame + 1) + " to " + (maxFrame + 1) + "\n" +
            "(" + (maxFrame - minFrame + 1) + " frames total)\n\n" +
            "Occlusion segments mark frames where the object is temporarily\n" +
            "not visible (e.g., behind another object or out of frame),\n" +
            "or where tracking quality is too low to trust.\n\n" +
            "If the object is always visible and the track is reliable, click No to mark complete.",
            "Mark Occlusion Segments?",
            JOptionPane.YES_NO_CANCEL_OPTION,
            JOptionPane.QUESTION_MESSAGE);
        
        if (choice == JOptionPane.YES_OPTION) {
            // Enter occlusion mode to define segments
            enterOcclusionMode(trackId, trackMinFrame, trackMaxFrame);
        } else if (choice == JOptionPane.NO_OPTION) {
            // Mark complete without occlusions (object always visible)
            trackCompleted.put(trackId, true);
            events.emit(AnnotationEvents.Type.TRACK_COMPLETED, "track", trackId, "occluded_frames", 0,
                "time_ms", getTrackTotalTime(trackId));
            refreshAnnotationList();
            imageLabel.repaint();
            long totalTime = trackTotalTime.getOrDefault(trackId, 0L);
            setStatus(trackId + " marked complete - fully visible (" + formatTime(totalTime) + ")");
            
            // Process next pending track if doing batch completion
            SwingUtilities.invokeLater(() -> processNextPendingCompleteTrack());
        } else {
            // User cancelled (closed dialog or clicked Cancel) - skip this track and continue to next
            setStatus("Skipped " + trackId);
            // Process next pending track if doing batch completion
            SwingUtilities.invokeLater(() -> processNextPendingCompleteTrack());
        }
    }
    
    /**
     * Apply trim to a track - stores the original data and removes frames outside the trim range.
     * @param trackId The track ID to trim
     * @param trimStart The start frame (0-indexed, inclusive)
     * @param trimEnd The end frame (0-indexed, inclusive)
     */
    private void applyTrackTrim(String trackId, int trimStart, int trimEnd) {
        saveState("Trim " + trackId); // Save state for undo
        
        Map<Integer, Point> frameMap = trackAnnotations.get(trackId);
        List<Anchor> anchors = trackAnchors.get(trackId);
        
        if (frameMap == null) return;
        
        // Store the untrimmed data (only if not already trimmed, i.e., this is the first trim)
        if (!trackUntrimmedAnnotations.containsKey(trackId)) {
            // Deep copy the original annotations
            Map<Integer, Point> untrimmedCopy = new HashMap<>();
            for (Map.Entry<Integer, Point> entry : frameMap.entrySet()) {
                untrimmedCopy.put(entry.getKey(), new Point(entry.getValue()));
            }
            trackUntrimmedAnnotations.put(trackId, untrimmedCopy);
            
            // Deep copy the original anchors
            if (anchors != null) {
                List<Anchor> untrimmedAnchorsCopy = new ArrayList<>();
                for (Anchor a : anchors) {
                    untrimmedAnchorsCopy.add(new Anchor(a));
                }
                trackUntrimmedAnchors.put(trackId, untrimmedAnchorsCopy);
            }
        }
        
        // Store the trim range
        trackTrimRange.put(trackId, new int[]{trimStart, trimEnd});
        events.emit(AnnotationEvents.Type.TRIM_APPLIED, "track", trackId, "start", trimStart, "end", trimEnd);
        
        // Remove frames outside the trim range
        List<Integer> framesToRemove = new ArrayList<>();
        for (int frame : frameMap.keySet()) {
            if (frame < trimStart || frame > trimEnd) {
                framesToRemove.add(frame);
            }
        }
        for (int frame : framesToRemove) {
            frameMap.remove(frame);
        }
        
        // Remove anchors outside the trim range
        if (anchors != null) {
            anchors.removeIf(anchor -> anchor.frame < trimStart || anchor.frame > trimEnd);
        }
        
        // Adjust occlusion segments to fit within the new trim range
        adjustOcclusionSegmentsForTrim(trackId, trimStart, trimEnd);
        
        // Mark as complete
        trackCompleted.put(trackId, true);
        
        refreshAnnotationList();
        imageLabel.repaint();
        frameSlider.repaint();
        
        int keptFrames = trimEnd - trimStart + 1;
        long totalTime = trackTotalTime.getOrDefault(trackId, 0L);
        setStatus(trackId + " trimmed to frames " + (trimStart + 1) + "-" + (trimEnd + 1) + " and marked complete (" + formatTime(totalTime) + ")");
    }
    
    /**
     * Adjust occlusion segments when a track is trimmed.
     * Removes segments outside the trim range and clips segments that span the boundaries.
     */
    private void adjustOcclusionSegmentsForTrim(String trackId, int trimStart, int trimEnd) {
        List<int[]> segments = trackOcclusionSegments.get(trackId);
        if (segments == null || segments.isEmpty()) return;
        
        List<int[]> adjustedSegments = new ArrayList<>();
        
        for (int[] seg : segments) {
            // Skip segments entirely outside the trim range
            if (seg[1] < trimStart || seg[0] > trimEnd) {
                continue;
            }
            
            // Clip segment to fit within trim range, preserving type
            int newStart = Math.max(seg[0], trimStart);
            int newEnd = Math.min(seg[1], trimEnd);
            int type = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
            
            if (newStart <= newEnd) {
                adjustedSegments.add(new int[]{newStart, newEnd, type});
            }
        }
        
        if (adjustedSegments.isEmpty()) {
            // No occlusion segments remaining after trim - remove entirely
            trackOcclusionSegments.remove(trackId);
        } else {
            trackOcclusionSegments.put(trackId, adjustedSegments);
        }
    }
    
    /**
     * Resume editing a completed track. Restarts the timer and clears completion status.
     * Also clears occlusion segments so user can re-mark them when completing again.
     * @param trackId The track ID
     */
    private void resumeTrackEditing(String trackId) {
        saveState("Resume editing " + trackId); // Save state for undo
        
        // Pause timer for the previously selected track before switching
        if (selectedTrackId != null && !selectedTrackId.equals(trackId)) {
            pauseTrackTimer(selectedTrackId);
        }
        
        // Switch selection to the resumed track
        selectedTrackId = trackId;
        for (String tid : trackSelected.keySet()) {
            trackSelected.put(tid, false);
        }
        trackSelected.put(trackId, true);
        
        // Restore untrimmed data if this track was trimmed (legacy support)
        if (trackUntrimmedAnnotations.containsKey(trackId)) {
            Map<Integer, Point> untrimmed = trackUntrimmedAnnotations.get(trackId);
            Map<Integer, Point> currentFrameMap = trackAnnotations.get(trackId);
            
            if (currentFrameMap != null && untrimmed != null) {
                // Restore the original untrimmed annotations
                currentFrameMap.clear();
                for (Map.Entry<Integer, Point> entry : untrimmed.entrySet()) {
                    currentFrameMap.put(entry.getKey(), new Point(entry.getValue()));
                }
            }
            
            // Restore untrimmed anchors
            if (trackUntrimmedAnchors.containsKey(trackId)) {
                List<Anchor> untrimmedAnchors = trackUntrimmedAnchors.get(trackId);
                List<Anchor> currentAnchors = trackAnchors.get(trackId);
                
                if (currentAnchors != null && untrimmedAnchors != null) {
                    currentAnchors.clear();
                    for (Anchor a : untrimmedAnchors) {
                        currentAnchors.add(new Anchor(a));
                    }
                }
            }
            
            // Clear the untrimmed storage
            trackUntrimmedAnnotations.remove(trackId);
            trackUntrimmedAnchors.remove(trackId);
            trackTrimRange.remove(trackId);
        }
        
        // Clear occlusion segments - user will re-mark them when completing again
        boolean hadOcclusions = trackOcclusionSegments.containsKey(trackId);
        trackOcclusionSegments.remove(trackId);
        
        trackCompleted.put(trackId, false);
        events.emit(AnnotationEvents.Type.TRACK_RESUMED, "track", trackId, "had_occlusions", hadOcclusions);
        startTrackTimer(trackId);
        refreshAnnotationList();
        imageLabel.repaint();
        frameSlider.repaint();
        
        if (hadOcclusions) {
            setStatus(trackId + " resumed for editing (occlusion segments cleared)");
        } else {
            setStatus(trackId + " resumed for editing");
        }
    }
    
    /**
     * Update trim mode selection based on mouse position on the slider.
     * @param mouseX The x coordinate of the mouse on the slider
     * @param isStart True if updating start thumb, false for end thumb
     */
    private void updateTrimModeFromMouse(int mouseX, boolean isStart) {
        if (!trimModeActive || frameSlider == null) return;
        
        Insets insets = frameSlider.getInsets();
        int trackLeft = insets.left + 6;
        int trackRight = frameSlider.getWidth() - insets.right - 6;
        int trackWidth = trackRight - trackLeft;
        
        // Calculate frame from mouse position
        double ratio = (double)(mouseX - trackLeft) / Math.max(1, trackWidth);
        ratio = Math.max(0, Math.min(1, ratio));  // Clamp to [0, 1]
        
        int sliderValue = (int) Math.round(frameSlider.getMinimum() + ratio * (frameSlider.getMaximum() - frameSlider.getMinimum()));
        int frameIndex = sliderValue - 1;  // Convert to 0-indexed
        
        // Clamp to track range
        frameIndex = Math.max(trimModeMinFrame, Math.min(trimModeMaxFrame, frameIndex));
        
        if (isStart) {
            // Start can't exceed end
            trimModeStartValue = Math.min(frameIndex, trimModeEndValue);
            // Update the displayed frame to the start frame
            goToFrame(trimModeStartValue + 1);  // Convert to 1-indexed
        } else {
            // End can't be less than start
            trimModeEndValue = Math.max(frameIndex, trimModeStartValue);
            // Update the displayed frame to the end frame
            goToFrame(trimModeEndValue + 1);  // Convert to 1-indexed
        }
        
        updateTrimModeInfoLabel();
        frameSlider.repaint();
    }
    
    /**
     * Update the trim mode info label with current selection.
     */
    private void updateTrimModeInfoLabel() {
        if (trimModeInfoLabel == null) return;
        
        int keptFrames = trimModeEndValue - trimModeStartValue + 1;
        int totalFrames = trimModeMaxFrame - trimModeMinFrame + 1;
        int removedFrames = totalFrames - keptFrames;
        
        if (removedFrames == 0) {
            trimModeInfoLabel.setText("Keeping all " + totalFrames + " frames (no trimming)");
            trimModeInfoLabel.setForeground(TEXT_SECONDARY);
        } else {
            trimModeInfoLabel.setText("Keeping frames " + (trimModeStartValue + 1) + "-" + (trimModeEndValue + 1) + 
                " (" + keptFrames + " frames, removing " + removedFrames + ")");
            trimModeInfoLabel.setForeground(ACCENT_YELLOW);
        }
    }
    
    /**
     * Navigate to a specific frame.
     * @param frame The frame number (1-indexed)
     */
    private void goToFrame(int frame) {
        if (imp == null || totalSlices <= 0) return;
        
        int targetFrame = clampNavigationSlice(frame);
        if (targetFrame != currentSlice) {
            currentSlice = targetFrame;
            frameSlider.setValue(currentSlice);
            updateFrameStatus();
            loadSliceImageFast();
        }
    }
    
    /**
     * Zoom in the slider timeline, centered on the current frame.
     * Halves the visible range each time for finer navigation.
     */
    private void zoomSliderIn() {
        if (totalSlices <= 1) return;
        
        int navMin = navigationMinSlice();
        int navMax = navigationMaxSlice();
        int navSpan = Math.max(1, navMax - navMin);

        // Initialize zoom if not already zoomed
        if (!sliderZoomed) {
            sliderZoomStart = navMin;
            sliderZoomEnd = navMax;
        }
        
        int currentRange = sliderZoomEnd - sliderZoomStart;
        int minRange = Math.max(10, navSpan / 50);  // Minimum ~10 frames or 2% of the navigation span
        
        if (currentRange <= minRange) return;  // Already at max zoom
        
        // Calculate new range (half the current)
        int newRange = Math.max(minRange, currentRange / 2);
        int center = currentSlice;  // Center on current frame
        
        // Calculate new start and end
        int newStart = center - newRange / 2;
        int newEnd = newStart + newRange;
        
        // Clamp to the current navigation window (clip or entire video)
        if (newStart < navMin) {
            newStart = navMin;
            newEnd = Math.min(navMax, navMin + newRange);
        }
        if (newEnd > navMax) {
            newEnd = navMax;
            newStart = Math.max(navMin, navMax - newRange);
        }
        
        sliderZoomStart = newStart;
        sliderZoomEnd = newEnd;
        sliderZoomed = true;
        
        updateSliderZoomRange();
    }
    
    /**
     * Zoom out the slider timeline, doubling the visible range.
     */
    private void zoomSliderOut() {
        if (totalSlices <= 1 || !sliderZoomed) return;
        
        int navMin = navigationMinSlice();
        int navMax = navigationMaxSlice();
        int navSpan = Math.max(1, navMax - navMin);

        int currentRange = sliderZoomEnd - sliderZoomStart;
        int newRange = currentRange * 2;
        
        // If new range covers the navigation window, reset to that window
        if (newRange >= navSpan) {
            resetSliderZoom();
            return;
        }
        
        int center = (sliderZoomStart + sliderZoomEnd) / 2;
        
        // Calculate new start and end
        int newStart = center - newRange / 2;
        int newEnd = newStart + newRange;
        
        if (newStart < navMin) {
            newStart = navMin;
            newEnd = Math.min(navMax, navMin + newRange);
        }
        if (newEnd > navMax) {
            newEnd = navMax;
            newStart = Math.max(navMin, navMax - newRange);
        }
        
        sliderZoomStart = newStart;
        sliderZoomEnd = newEnd;
        
        updateSliderZoomRange();
    }
    
    /**
     * Reset slider zoom to show all frames.
     */
    private void resetSliderZoom() {
        sliderZoomed = false;
        sliderZoomStart = navigationMinSlice();
        sliderZoomEnd = navigationMaxSlice();
        
        if (frameSlider != null && totalSlices > 1) {
            frameSlider.setMinimum(sliderZoomStart);
            frameSlider.setMaximum(sliderZoomEnd);
            frameSlider.setValue(currentSlice);
            frameSlider.repaint();
        }
        
        if (sliderZoomLabel != null) {
            sliderZoomLabel.setVisible(false);
        }
    }
    
    /**
     * Update the slider to show the current zoom range.
     */
    private void updateSliderZoomRange() {
        if (frameSlider == null || totalSlices <= 1) return;
        
        if (sliderZoomed) {
            // Update slider range to zoom window
            frameSlider.setMinimum(sliderZoomStart);
            frameSlider.setMaximum(sliderZoomEnd);
            
            // Ensure current value is within range
            if (currentSlice < sliderZoomStart) {
                frameSlider.setValue(sliderZoomStart);
            } else if (currentSlice > sliderZoomEnd) {
                frameSlider.setValue(sliderZoomEnd);
            } else {
                frameSlider.setValue(currentSlice);
            }
            
            // Update zoom label
            if (sliderZoomLabel != null) {
                sliderZoomLabel.setText(String.format("[%d-%d]", sliderZoomStart, sliderZoomEnd));
                sliderZoomLabel.setVisible(true);
            }
        } else {
            frameSlider.setMinimum(navigationMinSlice());
            frameSlider.setMaximum(navigationMaxSlice());
            frameSlider.setValue(currentSlice);
            
            if (sliderZoomLabel != null) {
                sliderZoomLabel.setVisible(false);
            }
        }
        
        frameSlider.repaint();
    }
    
    /**
     * Enter trim mode for a track - shows range slider on the main frame slider.
     * @param trackId The track ID to trim
     * @param minFrame The minimum frame of the track (0-indexed)
     * @param maxFrame The maximum frame of the track (0-indexed)
     */
    private void enterTrimMode(String trackId, int minFrame, int maxFrame) {
        // Edge case: track with single frame - nothing to trim
        if (minFrame == maxFrame) {
            JOptionPane.showMessageDialog(frame,
                "This track only has a single frame and cannot be trimmed.\n" +
                "The track will be marked as complete.",
                "Cannot Trim",
                JOptionPane.INFORMATION_MESSAGE);
            trackCompleted.put(trackId, true);
            refreshAnnotationList();
            imageLabel.repaint();
            setStatus(trackId + " marked complete (single frame, no trim needed)");
            return;
        }
        
        // Save current state
        frameBeforeTrimMode = currentSlice;
        
        // Initialize trim mode state
        trimModeActive = true;
        trimModeTrackId = trackId;
        trimModeMinFrame = minFrame;
        trimModeMaxFrame = maxFrame;
        trimModeStartValue = minFrame;  // Default: keep all
        trimModeEndValue = maxFrame;
        trimModeDraggingStart = false;
        trimModeDraggingEnd = false;
        
        // Create trim mode control panel
        createTrimModeControlPanel();
        
        // Navigate to start frame
        goToFrame(minFrame + 1);
        
        // Update UI
        frameSlider.repaint();
        imageLabel.repaint();
        refreshAnnotationList();
        
        setStatus("Trim mode: Drag green thumb for start, red for end. Click Apply when done.");
    }
    
    /**
     * Create the trim mode control panel with buttons and info label.
     */
    private void createTrimModeControlPanel() {
        if (trimModeControlPanel != null) {
            frameNavPanel.remove(trimModeControlPanel);
        }
        
        trimModeControlPanel = new JPanel(new BorderLayout(10, 0));
        trimModeControlPanel.setOpaque(true);
        trimModeControlPanel.setBackground(PANEL_DARK);
        // Add bottom margin so text doesn't overlap with slider graphics
        trimModeControlPanel.setBorder(BorderFactory.createEmptyBorder(0, 0, 12, 0));
        
        // Info label on the left
        trimModeInfoLabel = new JLabel();
        trimModeInfoLabel.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        updateTrimModeInfoLabel();
        
        // Track info
        Color trackColor = getTrackColor(trimModeTrackId);
        JPanel trackIndicator = new JPanel();
        trackIndicator.setPreferredSize(new Dimension(16, 16));
        trackIndicator.setBackground(trackColor);
        trackIndicator.setBorder(BorderFactory.createLineBorder(trackColor.darker(), 1));
        trackIndicator.setOpaque(true);
        
        JLabel trackLabel = new JLabel("Trimming " + trimModeTrackId + ": ");
        trackLabel.setFont(new Font("Segoe UI", Font.BOLD, 12));
        trackLabel.setForeground(TEXT_PRIMARY);
        
        JPanel leftPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 5, 0));
        leftPanel.setOpaque(true);
        leftPanel.setBackground(PANEL_DARK);
        leftPanel.add(trackIndicator);
        leftPanel.add(trackLabel);
        leftPanel.add(trimModeInfoLabel);
        
        // Buttons on the right
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        buttonPanel.setOpaque(true);
        buttonPanel.setBackground(PANEL_DARK);
        
        JButton applyButton = new JButton("Apply Trim");
        applyButton.setBackground(ACCENT_GREEN);
        applyButton.setForeground(Color.WHITE);
        applyButton.setFocusPainted(false);
        applyButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        applyButton.setFont(new Font("Segoe UI", Font.BOLD, 11));
        applyButton.addActionListener(e -> applyTrimModeAndExit());
        
        JButton skipButton = new JButton("Skip");
        skipButton.setBackground(SURFACE_HOVER);
        skipButton.setForeground(TEXT_PRIMARY);
        skipButton.setFocusPainted(false);
        skipButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        skipButton.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        skipButton.setToolTipText("Mark complete without trimming");
        skipButton.addActionListener(e -> skipTrimModeAndComplete());
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setBackground(SURFACE_HOVER);
        cancelButton.setForeground(TEXT_SECONDARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        cancelButton.setToolTipText("Cancel and continue editing");
        cancelButton.addActionListener(e -> cancelTrimMode());
        
        buttonPanel.add(applyButton);
        buttonPanel.add(skipButton);
        buttonPanel.add(cancelButton);
        
        trimModeControlPanel.add(leftPanel, BorderLayout.CENTER);
        trimModeControlPanel.add(buttonPanel, BorderLayout.EAST);
        
        // Replace page label with trim control panel
        frameNavPanel.remove(pageLabel);
        frameNavPanel.add(trimModeControlPanel, BorderLayout.NORTH);
        frameNavPanel.revalidate();
        frameNavPanel.repaint();
    }
    
    /**
     * Apply the trim and exit trim mode.
     */
    private void applyTrimModeAndExit() {
        if (!trimModeActive) return;
        
        String trackId = trimModeTrackId;
        int trimStart = trimModeStartValue;
        int trimEnd = trimModeEndValue;
        int originalMin = trimModeMinFrame;
        int originalMax = trimModeMaxFrame;
        
        // Exit trim mode first
        exitTrimMode();
        
        // Apply the trim (only if something was actually trimmed)
        if (trimStart > originalMin || trimEnd < originalMax) {
            applyTrackTrim(trackId, trimStart, trimEnd);
        } else {
            // No trimming needed, just mark complete
            trackCompleted.put(trackId, true);
            refreshAnnotationList();
            imageLabel.repaint();
            long totalTime = trackTotalTime.getOrDefault(trackId, 0L);
            setStatus(trackId + " marked complete (no trimming applied) (" + formatTime(totalTime) + ")");
        }
    }
    
    /**
     * Skip trimming and mark track as complete.
     */
    private void skipTrimModeAndComplete() {
        if (!trimModeActive) return;
        
        String trackId = trimModeTrackId;
        
        // Exit trim mode
        exitTrimMode();
        
        // Mark complete without trimming
        trackCompleted.put(trackId, true);
        refreshAnnotationList();
        imageLabel.repaint();
        long totalTime = trackTotalTime.getOrDefault(trackId, 0L);
        setStatus(trackId + " marked complete (" + formatTime(totalTime) + ")");
    }
    
    /**
     * Cancel trim mode and resume editing.
     */
    private void cancelTrimMode() {
        if (!trimModeActive) return;
        
        String trackId = trimModeTrackId;
        
        // Exit trim mode
        exitTrimMode();
        
        // Resume editing (don't mark as complete)
        startTrackTimer(trackId);
        setStatus(trackId + " - trim cancelled, continuing edit");
    }
    
    /**
     * Exit trim mode and restore normal UI.
     */
    private void exitTrimMode() {
        if (!trimModeActive) return;
        
        // Reset state
        trimModeActive = false;
        trimModeTrackId = null;
        trimModeDraggingStart = false;
        trimModeDraggingEnd = false;
        
        // Remove trim control panel and restore page label
        if (trimModeControlPanel != null) {
            frameNavPanel.remove(trimModeControlPanel);
            trimModeControlPanel = null;
            trimModeInfoLabel = null;
        }
        frameNavPanel.add(pageLabel, BorderLayout.WEST);
        frameNavPanel.revalidate();
        frameNavPanel.repaint();
        
        // Restore frame
        goToFrame(frameBeforeTrimMode);
        
        // Update UI
        frameSlider.repaint();
        imageLabel.repaint();
        refreshAnnotationList();
    }
    
    // ====== OCCLUSION MODE ======
    // Unlike trim mode which specifies a single contiguous range, occlusion mode
    // allows marking multiple visible segments (object visible between frames X-Y, then again Z-W, etc.)
    // Frames outside visible segments are considered occluded (object not visible in frame)
    
    /**
     * Enter occlusion mode for a track - allows marking multiple visible segments.
     * 
     * @param trackId The track ID to edit occlusions for
     * @param minFrame The minimum frame of the track (0-indexed)
     * @param maxFrame The maximum frame of the track (0-indexed)
     */
    private void enterOcclusionMode(String trackId, int minFrame, int maxFrame) {
        // Edge case: track with single frame - nothing to mark
        if (minFrame == maxFrame) {
            JOptionPane.showMessageDialog(frame,
                "This track only has a single frame.\n" +
                "Single-frame tracks are assumed fully visible.",
                "Cannot Edit Occlusions",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        // Save current state
        frameBeforeOcclusionMode = currentSlice;
        
        // Initialize occlusion mode state
        occlusionModeActive = true;
        occlusionModeTrackId = trackId;
        occlusionModeMinFrame = minFrame;
        occlusionModeMaxFrame = maxFrame;
        occlusionModePendingStart = -1;  // No pending segment initially
        occlusionModeSelectedType = OCCLUSION_OUT_OF_PLANE;  // Default to out-of-plane
        occlusionModeDraggingSegmentIdx = -1;
        occlusionModeDraggingStart = false;
        occlusionModeDraggingEnd = false;
        
        // Load existing OCCLUSION segments (frames where object is hidden)
        // If no segments exist, default is empty list (object fully visible throughout)
        if (trackOcclusionSegments.containsKey(trackId)) {
            // Deep copy existing segments for editing (handle legacy int[2] and new int[3])
            occlusionModeSegments = new ArrayList<>();
            for (int[] seg : trackOcclusionSegments.get(trackId)) {
                int type = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
                occlusionModeSegments.add(new int[]{seg[0], seg[1], type});
            }
        } else {
            // Default: no occlusions (empty list = object is visible throughout)
            occlusionModeSegments = new ArrayList<>();
        }
        
        // Create occlusion mode control panel
        createOcclusionModeControlPanel();
        
        // Navigate to start frame
        goToFrame(minFrame + 1);
        
        // Update UI
        frameSlider.repaint();
        imageLabel.repaint();
        refreshAnnotationList();
        
        setStatus("Occlusion mode: Mark frames where object is occluded or tracking is unreliable. Green = visible, Red = out-of-plane, Orange = object occlusion, Yellow = low-quality tracking.");
    }
    
    /**
     * Create the occlusion mode control panel with buttons and info label.
     * Layout is similar to trim mode for consistency.
     */
    private void createOcclusionModeControlPanel() {
        if (occlusionModeControlPanel != null) {
            frameNavPanel.remove(occlusionModeControlPanel);
        }
        
        occlusionModeControlPanel = new JPanel(new BorderLayout(10, 0));
        occlusionModeControlPanel.setOpaque(true);
        occlusionModeControlPanel.setBackground(PANEL_DARK);
        occlusionModeControlPanel.setPreferredSize(new Dimension(0, 45));  // Fixed height to fit text
        // Add bottom margin so text doesn't overlap with slider graphics
        occlusionModeControlPanel.setBorder(BorderFactory.createEmptyBorder(0, 0, 12, 0));
        
        // Info label
        occlusionModeInfoLabel = new JLabel();
        occlusionModeInfoLabel.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        updateOcclusionModeInfoLabel();
        
        // Track info
        Color trackColor = getTrackColor(occlusionModeTrackId);
        JPanel trackIndicator = new JPanel();
        trackIndicator.setPreferredSize(new Dimension(16, 16));
        trackIndicator.setBackground(trackColor);
        trackIndicator.setBorder(BorderFactory.createLineBorder(trackColor.darker(), 1));
        trackIndicator.setOpaque(true);
        
        JLabel trackLabel = new JLabel("Occlusions for " + occlusionModeTrackId + ": ");
        trackLabel.setFont(new Font("Segoe UI", Font.BOLD, 12));
        trackLabel.setForeground(TEXT_PRIMARY);
        
        // Occlusion type dropdown
        occlusionModeTypeCombo = new JComboBox<>(new String[]{"Out of Plane", "Object Occlusion", "Low-Quality Tracking"});
        occlusionModeTypeCombo.setSelectedIndex(occlusionModeSelectedType);
        occlusionModeTypeCombo.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        occlusionModeTypeCombo.setBackground(PANEL_DARK);
        occlusionModeTypeCombo.setForeground(TEXT_PRIMARY);
        occlusionModeTypeCombo.setFocusable(false);
        occlusionModeTypeCombo.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        occlusionModeTypeCombo.setToolTipText("Select occlusion type: Out of Plane (no trajectory guess possible), Object Occlusion (overlapping objects), or Low-Quality Tracking (unreliable track to exclude from analysis)");
        occlusionModeTypeCombo.setPreferredSize(new Dimension(190, 24));
        occlusionModeTypeCombo.addActionListener(e -> {
            occlusionModeSelectedType = occlusionModeTypeCombo.getSelectedIndex();
            // Update Start button color to match selected type
            if (occlusionModePendingStart < 0 && occlusionModeAddButton != null) {
                occlusionModeAddButton.setBackground(occlusionTypeButtonColor(occlusionModeSelectedType));
            }
        });

        JPanel leftPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 5, 0));
        leftPanel.setOpaque(true);
        leftPanel.setBackground(PANEL_DARK);
        leftPanel.add(trackIndicator);
        leftPanel.add(trackLabel);
        leftPanel.add(occlusionModeTypeCombo);
        leftPanel.add(occlusionModeInfoLabel);
        
        // Buttons on the right
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        buttonPanel.setOpaque(true);
        buttonPanel.setBackground(PANEL_DARK);
        
        // Start/End Occlusion Segment button - changes state based on pending segment
        occlusionModeAddButton = new JButton("Start Occlusion");
        occlusionModeAddButton.setBackground(occlusionTypeButtonColor(occlusionModeSelectedType));  // Color matches type
        occlusionModeAddButton.setForeground(Color.WHITE);
        occlusionModeAddButton.setFocusPainted(false);
        occlusionModeAddButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        occlusionModeAddButton.setFont(new Font("Segoe UI", Font.BOLD, 11));
        occlusionModeAddButton.setToolTipText("Mark current frame as start of occlusion (object disappears)");
        occlusionModeAddButton.addActionListener(e -> toggleOcclusionSegment());
        
        JButton removeSegmentButton = new JButton("Remove Segment");
        removeSegmentButton.setBackground(new Color(100, 100, 100));
        removeSegmentButton.setForeground(Color.WHITE);
        removeSegmentButton.setFocusPainted(false);
        removeSegmentButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        removeSegmentButton.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        removeSegmentButton.setToolTipText("Remove the occlusion segment at current frame");
        removeSegmentButton.addActionListener(e -> removeOcclusionSegmentAtCurrentFrame());
        
        JButton applyButton = new JButton("Apply");
        applyButton.setBackground(ACCENT_GREEN);
        applyButton.setForeground(Color.WHITE);
        applyButton.setFocusPainted(false);
        applyButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        applyButton.setFont(new Font("Segoe UI", Font.BOLD, 11));
        applyButton.addActionListener(e -> applyOcclusionModeAndExit());
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setBackground(SURFACE_HOVER);
        cancelButton.setForeground(TEXT_SECONDARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        cancelButton.addActionListener(e -> cancelOcclusionMode());
        
        buttonPanel.add(occlusionModeAddButton);
        buttonPanel.add(removeSegmentButton);
        buttonPanel.add(applyButton);
        buttonPanel.add(cancelButton);
        
        occlusionModeControlPanel.add(leftPanel, BorderLayout.CENTER);
        occlusionModeControlPanel.add(buttonPanel, BorderLayout.EAST);
        
        // Replace page label with occlusion control panel
        frameNavPanel.remove(pageLabel);
        frameNavPanel.add(occlusionModeControlPanel, BorderLayout.NORTH);
        frameNavPanel.revalidate();
        frameNavPanel.repaint();
    }
    
    /**
     * Toggle occlusion segment: Start a new occlusion or end the pending one.
     */
    private void toggleOcclusionSegment() {
        if (!occlusionModeActive || occlusionModeSegments == null) return;
        
        int currentFrame = currentSlice - 1;  // Convert to 0-indexed
        
        if (occlusionModePendingStart < 0) {
            // No pending segment - start a new occlusion
            // Check if current frame is already in an occlusion segment
            for (int[] seg : occlusionModeSegments) {
                if (currentFrame >= seg[0] && currentFrame <= seg[1]) {
                    JOptionPane.showMessageDialog(frame,
                        "Current frame is already inside an occlusion segment.\n\n" +
                        "To modify an existing segment, remove it first and create a new one.",
                        "Frame Already Occluded",
                        JOptionPane.WARNING_MESSAGE);
                    return;
                }
            }
            
            // Start the pending occlusion at current frame
            occlusionModePendingStart = currentFrame;
            
            // Disable type combo while segment is pending
            if (occlusionModeTypeCombo != null) occlusionModeTypeCombo.setEnabled(false);
            
            // Update button appearance
            occlusionModeAddButton.setText("End Occlusion");
            occlusionModeAddButton.setBackground(ACCENT_GREEN);
            occlusionModeAddButton.setToolTipText("Mark current frame as end of occlusion (object reappears)");
            
            updateOcclusionModeInfoLabel();
            frameSlider.repaint();
            setStatus("Occlusion started at frame " + (currentFrame + 1) + ". Navigate to where object reappears and click 'End Occlusion'.");
        } else {
            // We have a pending start - end the occlusion segment
            int startFrame = occlusionModePendingStart;
            int endFrame = currentFrame;
            
            // Validate: end must be >= start
            if (endFrame < startFrame) {
                // Swap if user went backwards
                int temp = startFrame;
                startFrame = endFrame;
                endFrame = temp;
            }
            
            // Check for overlaps with existing segments
            for (int[] seg : occlusionModeSegments) {
                // Check if new segment overlaps with existing
                if (!(endFrame < seg[0] || startFrame > seg[1])) {
                    JOptionPane.showMessageDialog(frame,
                        "Occlusion segments cannot overlap.\n\n" +
                        "The segment you're trying to create (frames " + (startFrame + 1) + "-" + (endFrame + 1) + ")\n" +
                        "overlaps with an existing segment (frames " + (seg[0] + 1) + "-" + (seg[1] + 1) + ").\n\n" +
                        "Please remove the existing segment first, or choose different frames.",
                        "Segments Overlap",
                        JOptionPane.WARNING_MESSAGE);
                    return;
                }
            }
            
            // Add the new occlusion segment with selected type
            occlusionModeSegments.add(new int[]{startFrame, endFrame, occlusionModeSelectedType});
            
            // Sort segments by start frame
            occlusionModeSegments.sort((a, b) -> Integer.compare(a[0], b[0]));
            
            // Reset pending state
            occlusionModePendingStart = -1;
            
            // Re-enable type combo
            if (occlusionModeTypeCombo != null) occlusionModeTypeCombo.setEnabled(true);
            
            // Update button appearance
            occlusionModeAddButton.setText("Start Occlusion");
            occlusionModeAddButton.setBackground(occlusionTypeButtonColor(occlusionModeSelectedType));
            occlusionModeAddButton.setToolTipText("Mark current frame as start of occlusion (object disappears)");
            
            updateOcclusionModeInfoLabel();
            frameSlider.repaint();
            setStatus("Occlusion segment added: frames " + (startFrame + 1) + "-" + (endFrame + 1) + 
                      " (" + (endFrame - startFrame + 1) + " frames marked as occluded)");
        }
    }
    
    /**
     * Update the occlusion mode info label with current segment information.
     */
    private void updateOcclusionModeInfoLabel() {
        if (occlusionModeInfoLabel == null || occlusionModeSegments == null) return;
        
        int totalFrames = occlusionModeMaxFrame - occlusionModeMinFrame + 1;
        int occludedFrames = 0;
        int oopFrames = 0;
        int objFrames = 0;
        int lqFrames = 0;
        for (int[] seg : occlusionModeSegments) {
            int segFrames = seg[1] - seg[0] + 1;
            occludedFrames += segFrames;
            int segType = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
            if (segType == OCCLUSION_OBJECT) {
                objFrames += segFrames;
            } else if (segType == OCCLUSION_LOW_QUALITY) {
                lqFrames += segFrames;
            } else {
                oopFrames += segFrames;
            }
        }
        int visibleFrames = totalFrames - occludedFrames;
        
        StringBuilder text = new StringBuilder();
        
        // Show pending segment info if applicable
        if (occlusionModePendingStart >= 0) {
            text.append("Pending from frame ").append(occlusionModePendingStart + 1).append(" | ");
        }
        
        if (occlusionModeSegments.isEmpty()) {
            text.append("No occlusions (fully visible)");
            occlusionModeInfoLabel.setText(text.toString());
            occlusionModeInfoLabel.setForeground(ACCENT_GREEN);
        } else {
            text.append(occlusionModeSegments.size()).append(" segment(s): ");
            boolean needComma = false;
            if (oopFrames > 0) {
                text.append(oopFrames).append(" ").append(occlusionTypeShortLabel(OCCLUSION_OUT_OF_PLANE));
                needComma = true;
            }
            if (objFrames > 0) {
                if (needComma) text.append(", ");
                text.append(objFrames).append(" ").append(occlusionTypeShortLabel(OCCLUSION_OBJECT));
                needComma = true;
            }
            if (lqFrames > 0) {
                if (needComma) text.append(", ");
                text.append(lqFrames).append(" ").append(occlusionTypeShortLabel(OCCLUSION_LOW_QUALITY));
            }
            text.append(" hidden, ").append(visibleFrames).append(" visible");
            occlusionModeInfoLabel.setText(text.toString());
            occlusionModeInfoLabel.setForeground(ACCENT_YELLOW);
        }
    }
    
    /**
     * Remove the occlusion segment that contains the current frame.
     */
    private void removeOcclusionSegmentAtCurrentFrame() {
        if (!occlusionModeActive || occlusionModeSegments == null) return;
        
        int currentFrame = currentSlice - 1;  // Convert to 0-indexed
        
        // Find the segment containing current frame
        int foundIdx = -1;
        for (int i = 0; i < occlusionModeSegments.size(); i++) {
            int[] seg = occlusionModeSegments.get(i);
            if (currentFrame >= seg[0] && currentFrame <= seg[1]) {
                foundIdx = i;
                break;
            }
        }
        
        if (foundIdx < 0) {
            JOptionPane.showMessageDialog(frame,
                "Current frame is not inside an occlusion segment.\n\n" +
                "Navigate to a frame within an occlusion segment (shown in red, orange, or yellow) to remove it.",
                "No Segment at Current Frame",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        // Remove the segment
        int[] removed = occlusionModeSegments.remove(foundIdx);
        
        updateOcclusionModeInfoLabel();
        frameSlider.repaint();
        setStatus("Removed occlusion segment: frames " + (removed[0] + 1) + "-" + (removed[1] + 1));
    }
    
    /**
     * Apply the occlusion segments and exit occlusion mode.
     * Also marks the track as complete.
     */
    private void applyOcclusionModeAndExit() {
        if (!occlusionModeActive) return;
        
        // Warn if there's a pending segment
        if (occlusionModePendingStart >= 0) {
            int choice = JOptionPane.showConfirmDialog(frame,
                "You have a pending occlusion segment starting at frame " + (occlusionModePendingStart + 1) + ".\n\n" +
                "This segment has not been completed and will be discarded.\n" +
                "Do you want to apply changes anyway?",
                "Pending Segment",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.WARNING_MESSAGE);
            if (choice != JOptionPane.YES_OPTION) {
                return;
            }
        }
        
        String trackId = occlusionModeTrackId;
        
        // Save state for undo
        saveState("Mark occlusions for " + trackId);
        
        // Store the segments (now these are OCCLUSION segments with type, not visible segments)
        if (occlusionModeSegments.isEmpty()) {
            // No occlusions - remove from map entirely
            trackOcclusionSegments.remove(trackId);
        } else {
            List<int[]> segments = new ArrayList<>();
            for (int[] seg : occlusionModeSegments) {
                int type = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
                segments.add(new int[]{seg[0], seg[1], type});
            }
            trackOcclusionSegments.put(trackId, segments);
        }
        JSONArray loggedSegments = new JSONArray();
        for (int[] seg : trackOcclusionSegments.getOrDefault(trackId, Collections.emptyList())) {
            loggedSegments.put(new JSONArray(new int[]{seg[0], seg[1], seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE}));
        }
        events.emit(AnnotationEvents.Type.OCCLUSION_SAVED, "track", trackId, "segments", loggedSegments);
        
        // Mark track as complete
        trackCompleted.put(trackId, true);
        events.emit(AnnotationEvents.Type.TRACK_COMPLETED, "track", trackId,
            "occluded_frames", calculateOccludedFrames(trackId), "time_ms", getTrackTotalTime(trackId));
        
        // Exit occlusion mode
        exitOcclusionMode();
        
        // Update status
        int occludedFrames = calculateOccludedFrames(trackId);
        long totalTime = trackTotalTime.getOrDefault(trackId, 0L);
        if (occludedFrames > 0) {
            setStatus(trackId + " marked complete with " + occludedFrames + " occluded frames (" + formatTime(totalTime) + ")");
        } else {
            setStatus(trackId + " marked complete - fully visible (" + formatTime(totalTime) + ")");
        }
        
        // Process next pending track if doing batch completion
        SwingUtilities.invokeLater(() -> processNextPendingCompleteTrack());
    }
    
    /**
     * Calculate the number of occluded frames for a track.
     */
    private int calculateOccludedFrames(String trackId) {
        List<int[]> segments = trackOcclusionSegments.get(trackId);
        if (segments == null || segments.isEmpty()) return 0;
        
        int occludedFrames = 0;
        for (int[] seg : segments) {
            occludedFrames += (seg[1] - seg[0] + 1);
        }
        
        return occludedFrames;
    }

    /**
     * Calculate the number of occluded frames of a specific type for a track.
     * @param trackId The track ID
     * @param type OCCLUSION_OUT_OF_PLANE, OCCLUSION_OBJECT, or OCCLUSION_LOW_QUALITY
     * @return number of frames with the given occlusion type
     */
    private int calculateOccludedFramesByType(String trackId, int type) {
        List<int[]> segments = trackOcclusionSegments.get(trackId);
        if (segments == null || segments.isEmpty()) return 0;
        
        int count = 0;
        for (int[] seg : segments) {
            int segType = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
            if (segType == type) {
                count += (seg[1] - seg[0] + 1);
            }
        }
        return count;
    }
    
    /**
     * Cancel occlusion mode without saving changes.
     */
    private void cancelOcclusionMode() {
        if (!occlusionModeActive) return;
        
        // Exit occlusion mode without saving
        exitOcclusionMode();
        
        setStatus("Occlusion editing cancelled");
        
        // Process next pending track if doing batch completion
        SwingUtilities.invokeLater(() -> processNextPendingCompleteTrack());
    }
    
    /**
     * Exit occlusion mode and restore normal UI.
     */
    private void exitOcclusionMode() {
        if (!occlusionModeActive) return;
        
        // Reset state
        occlusionModeActive = false;
        occlusionModeTrackId = null;
        occlusionModeSegments = null;
        occlusionModePendingStart = -1;
        occlusionModeSelectedType = OCCLUSION_OUT_OF_PLANE;
        occlusionModeDraggingSegmentIdx = -1;
        occlusionModeDraggingStart = false;
        occlusionModeDraggingEnd = false;
        
        // Remove occlusion control panel and restore page label
        if (occlusionModeControlPanel != null) {
            frameNavPanel.remove(occlusionModeControlPanel);
            occlusionModeControlPanel = null;
            occlusionModeInfoLabel = null;
            occlusionModeAddButton = null;
            occlusionModeTypeCombo = null;
        }
        frameNavPanel.add(pageLabel, BorderLayout.WEST);
        frameNavPanel.revalidate();
        frameNavPanel.repaint();
        
        // Restore frame
        goToFrame(frameBeforeOcclusionMode);
        
        // Update UI
        frameSlider.repaint();
        imageLabel.repaint();
        refreshAnnotationList();
    }
    
    /**
     * Check if a frame is marked as occluded for a track.
     * A frame is occluded if it's INSIDE any of the occlusion segments.
     * 
     * @param trackId The track ID
     * @param frame The frame number (0-indexed)
     * @return true if the frame is occluded, false if visible
     */
    private boolean isFrameOccluded(String trackId, int frame) {
        return getOcclusionType(trackId, frame) >= 0;
    }

    /**
     * Get the occlusion type for a frame of a track.
     * 
     * @param trackId The track ID
     * @param frame The frame number (0-indexed)
     * @return OCCLUSION_OUT_OF_PLANE (0), OCCLUSION_OBJECT (1), OCCLUSION_LOW_QUALITY (2), or -1 if not occluded
     */
    private int getOcclusionType(String trackId, int frame) {
        List<int[]> segments = trackOcclusionSegments.get(trackId);
        if (segments == null || segments.isEmpty()) {
            return -1;  // Not occluded
        }
        
        for (int[] seg : segments) {
            if (frame >= seg[0] && frame <= seg[1]) {
                return seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
            }
        }
        return -1;  // Frame is outside all occlusion segments (visible)
    }

    /** JSON type string for an occlusion constant. Unknown ints serialize as out_of_plane. */
    private static String occlusionTypeToJson(int type) {
        if (type == OCCLUSION_OBJECT) return "object";
        if (type == OCCLUSION_LOW_QUALITY) return "low_quality";
        return "out_of_plane";
    }

    /**
     * Parse a JSON occlusion type string.
     * Missing/unknown values default to out_of_plane for backward compatibility.
     */
    private static int occlusionTypeFromJson(String typeStr) {
        if (typeStr != null && "object".equalsIgnoreCase(typeStr)) return OCCLUSION_OBJECT;
        if (typeStr != null && "low_quality".equalsIgnoreCase(typeStr)) return OCCLUSION_LOW_QUALITY;
        return OCCLUSION_OUT_OF_PLANE;
    }

    /** Slider / indicator color for an occlusion type. */
    private static Color occlusionTypeColor(int type) {
        if (type == OCCLUSION_OBJECT) return ACCENT_ORANGE;
        if (type == OCCLUSION_LOW_QUALITY) return ACCENT_YELLOW;
        return ACCENT_RED;
    }

    /** Start-button fill that keeps white label text readable. */
    private static Color occlusionTypeButtonColor(int type) {
        if (type == OCCLUSION_OBJECT) return ACCENT_ORANGE;
        if (type == OCCLUSION_LOW_QUALITY) return new Color(190, 140, 10);
        return new Color(180, 80, 80);
    }

    private static String occlusionTypeShortLabel(int type) {
        if (type == OCCLUSION_OBJECT) return "Obj";
        if (type == OCCLUSION_LOW_QUALITY) return "LQ";
        return "OoP";
    }

    private static Color occlusionTypeBadgeColor(int type) {
        if (type == OCCLUSION_OBJECT) return new Color(160, 110, 40);
        if (type == OCCLUSION_LOW_QUALITY) return new Color(160, 130, 30);
        return new Color(150, 60, 50);
    }

    /** X = out-of-plane, + = object occlusion, circle = low-quality tracking. */
    private static void drawOcclusionMarkerShape(Graphics2D g2d, int occMarkerType,
                                                int xLeft, int xRight, int xTop, int xBottom,
                                                int xMidX, int xMidY) {
        if (occMarkerType == OCCLUSION_OBJECT) {
            g2d.drawLine(xMidX, xTop, xMidX, xBottom);
            g2d.drawLine(xLeft, xMidY, xRight, xMidY);
        } else if (occMarkerType == OCCLUSION_LOW_QUALITY) {
            int w = Math.max(4, xRight - xLeft);
            int h = Math.max(4, xBottom - xTop);
            g2d.drawOval(xLeft, xTop, w, h);
        } else {
            g2d.drawLine(xLeft, xTop, xRight, xBottom);
            g2d.drawLine(xLeft, xBottom, xRight, xTop);
        }
    }

    

    private void setStatus(String message) {
        lastStatusMessage = message;
        if (statusLabel != null) {
            // Add status icon based on message type
            String icon = "● ";
            Color color = ACCENT_GREEN;
            
            String lowerMsg = message.toLowerCase();
            if (lowerMsg.contains("error") || lowerMsg.contains("failed")) {
                icon = "● ";
                color = ACCENT_RED;
            } else if (lowerMsg.contains("computing") || lowerMsg.contains("loading") || 
                       lowerMsg.contains("optimizing") || lowerMsg.contains("propagating")) {
                icon = "◦ ";
                color = ACCENT_YELLOW;
            }
            
            statusLabel.setText("  " + icon + message);
            statusLabel.setForeground(color);
        }
        System.out.println("[STATUS] " + message);
    }
    
    
    
    

    
    private boolean isMultiSeedMode() {
        return "multi-seed".equalsIgnoreCase(config.getProperty("tracking.mode", "single-seed"));
    }
    
    private void handleTrackingModeChange(String oldMode, String newMode) {
        if (oldMode.equals(newMode)) {
            return; // No change
        }
        
        if ("single-seed".equalsIgnoreCase(newMode)) {
            // Switching from multi-seed to single-seed
            
            // First, clean up uninitialized tracks (tracks with only a seed point, no propagation)
            // These are tracks that were created but never had rough track computed
            List<String> uninitializedTracks = new ArrayList<>();
            for (String trackId : trackAnnotations.keySet()) {
                Map<Integer, Point> points = trackAnnotations.get(trackId);
                List<Anchor> anchors = trackAnchors.get(trackId);
                
                // An uninitialized track in multi-seed mode is one that:
                // 1. Has no points at all, OR
                // 2. Has only 1 anchor and only 1 annotation point (just the seed, never propagated)
                if (points == null || points.isEmpty()) {
                    uninitializedTracks.add(trackId);
                } else if (anchors != null && anchors.size() == 1 && points.size() == 1) {
                    // Only one anchor and one point - this is just a seed, never propagated
                    uninitializedTracks.add(trackId);
                }
            }
            
            // Remove uninitialized tracks silently
            for (String trackId : uninitializedTracks) {
                if (trackId.equals(selectedTrackId)) {
                    pauseTrackTimer(selectedTrackId);
                    selectedTrackId = null;
                }
                trackAnnotations.remove(trackId);
                trackColors.remove(trackId);
                trackAnchors.remove(trackId);
                trackOptimized.remove(trackId);
                trackSelected.remove(trackId);
                trackTotalTime.remove(trackId);
                trackStartTime.remove(trackId);
                trackCompleted.remove(trackId);
                trackUntrimmedAnnotations.remove(trackId);
                trackUntrimmedAnchors.remove(trackId);
                trackTrimRange.remove(trackId);
                trackOcclusionSegments.remove(trackId);
                trackLabels.remove(trackId);
                trackNotes.remove(trackId);
            }
            
            if (!uninitializedTracks.isEmpty()) {
                System.out.println("Cleaned up " + uninitializedTracks.size() + " uninitialized track(s) during mode switch");
            }
            
            // Count remaining unoptimized tracks (tracks with points but not yet optimized)
            long unoptimizedCount = trackAnnotations.keySet().stream()
                .filter(trackId -> !trackOptimized.getOrDefault(trackId, false))
                .count();
            
            if (unoptimizedCount > 0 && !trackAnnotations.isEmpty()) {
                String[] options = {"Keep All Tracks", "Remove Unoptimized", "Cancel"};
                int choice = JOptionPane.showOptionDialog(
                    frame,
                    String.format(
                        "You are switching from multi-seed to single-seed mode.\n" +
                        "You have %d unoptimized track(s).\n\n" +
                        "What would you like to do?\n\n" +
                        "Keep All Tracks: Keep all tracks (you can optimize them individually)\n" +
                        "Remove Unoptimized: Remove unoptimized tracks\n" +
                        "Cancel: Stay in multi-seed mode",
                        unoptimizedCount
                    ),
                    "Mode Switch Warning",
                    JOptionPane.YES_NO_CANCEL_OPTION,
                    JOptionPane.WARNING_MESSAGE,
                    null,
                    options,
                    options[0]
                );
                
                if (choice == 1) { // Remove Unoptimized
                    saveState("Remove unoptimized tracks");
                    List<String> toRemove = trackAnnotations.keySet().stream()
                        .filter(trackId -> !trackOptimized.getOrDefault(trackId, false))
                        .collect(java.util.stream.Collectors.toList());
                    
                    // Pause timer for the selected track if it will be removed
                    if (toRemove.contains(selectedTrackId)) {
                        pauseTrackTimer(selectedTrackId);
                    }
                    
                    for (String trackId : toRemove) {
                        trackAnnotations.remove(trackId);
                        trackColors.remove(trackId);
                        trackAnchors.remove(trackId);
                        trackOptimized.remove(trackId);
                        trackSelected.remove(trackId);
                        // Clean up time tracking data
                        trackTotalTime.remove(trackId);
                        trackStartTime.remove(trackId);
                        trackCompleted.remove(trackId);
                        // Clean up trim data
                        trackUntrimmedAnnotations.remove(trackId);
                        trackUntrimmedAnchors.remove(trackId);
                        trackTrimRange.remove(trackId);
                        // Clean up occlusion data
                        trackOcclusionSegments.remove(trackId);
                        trackLabels.remove(trackId);
                        trackNotes.remove(trackId);
                    }
                    
                    if (toRemove.contains(selectedTrackId)) {
                        selectedTrackId = null;
                    }
                    
                    refreshAnnotationList();
                    imageLabel.repaint();
                } else if (choice == 2 || choice == JOptionPane.CLOSED_OPTION) { // Cancel
                    // Revert the config change
                    config.setProperty("tracking.mode", oldMode);
                    return;
                }
            }
            // Note: trackOptimized is preserved to carry over when switching back to multi-seed
        } else if ("multi-seed".equalsIgnoreCase(newMode)) {
            // Switching from single-seed to multi-seed
            // Mark all existing tracks as optimized (they come from single-seed mode)
            for (String trackId : trackAnnotations.keySet()) {
                if (!trackOptimized.containsKey(trackId)) {
                    trackOptimized.put(trackId, true);
                }
            }
        }
        
        // Update UI visibility based on mode
        updateUIForTrackingMode();
    }
    
    private void updateUIForTrackingMode() {
        // Find and update the optimization button panel visibility
        Component[] components = frame.getContentPane().getComponents();
        for (Component comp : components) {
            searchAndUpdateOptimizationButton(comp);
        }
        
        refreshAnnotationList();
    }
    
    private void searchAndUpdateOptimizationButton(Component comp) {
        if (comp instanceof JPanel) {
            JPanel panel = (JPanel) comp;
            // Check if this panel contains the optimization button
            for (Component child : panel.getComponents()) {
                if (child instanceof JButton) {
                    JButton btn = (JButton) child;
                    if (btn.getText() != null && btn.getText().contains("Run Track Optimization")) {
                        // Found the optimization panel - update its visibility
                        panel.setVisible(isMultiSeedMode());
                        return;
                    }
                }
            }
            // Recursively search child components
            for (Component child : panel.getComponents()) {
                searchAndUpdateOptimizationButton(child);
            }
        } else if (comp instanceof JSplitPane) {
            // Handle split panes - search both sides
            JSplitPane splitPane = (JSplitPane) comp;
            searchAndUpdateOptimizationButton(splitPane.getLeftComponent());
            searchAndUpdateOptimizationButton(splitPane.getRightComponent());
        } else if (comp instanceof Container) {
            // Handle other containers
            Container container = (Container) comp;
            for (Component child : container.getComponents()) {
                searchAndUpdateOptimizationButton(child);
            }
        }
    }
    
    // Apply theme to UIManager defaults
    private void applyUIManagerTheme() {
        UIDefaults defaults = UIManager.getDefaults();
        
        // ====== CORE COLORS ======
        defaults.put("control", SECONDARY_DARK);
        defaults.put("controlDkShadow", BORDER_DARK);
        defaults.put("controlHighlight", SURFACE_HOVER);
        defaults.put("controlLtHighlight", SURFACE_HOVER);
        defaults.put("controlShadow", BORDER_DARK);
        defaults.put("controlText", TEXT_PRIMARY);
        defaults.put("desktop", PRIMARY_DARK);
        defaults.put("menu", PANEL_DARK);
        defaults.put("menuText", TEXT_PRIMARY);
        defaults.put("scrollbar", SECONDARY_DARK);
        defaults.put("text", PANEL_DARK);
        defaults.put("textHighlight", ACCENT_BLUE);
        defaults.put("textHighlightText", Color.WHITE);
        defaults.put("textInactiveText", TEXT_DISABLED);
        defaults.put("textText", TEXT_PRIMARY);
        defaults.put("window", SECONDARY_DARK);
        defaults.put("windowBorder", BORDER_DARK);
        defaults.put("windowText", TEXT_PRIMARY);
        defaults.put("info", PANEL_DARK);
        defaults.put("infoText", TEXT_PRIMARY);
        
        // ====== PANEL ======
        defaults.put("Panel.background", SECONDARY_DARK);
        defaults.put("Panel.foreground", TEXT_PRIMARY);
        
        // ====== VIEWPORT ======
        defaults.put("Viewport.background", PRIMARY_DARK);
        defaults.put("Viewport.foreground", TEXT_PRIMARY);
        
        // ====== LABEL ======
        defaults.put("Label.background", SECONDARY_DARK);
        defaults.put("Label.foreground", TEXT_PRIMARY);
        defaults.put("Label.disabledForeground", TEXT_DISABLED);
        
        // ====== BUTTON ======
        defaults.put("Button.background", PANEL_DARK);
        defaults.put("Button.foreground", TEXT_PRIMARY);
        defaults.put("Button.select", SURFACE_HOVER);
        defaults.put("Button.focus", ACCENT_BLUE);
        defaults.put("Button.darkShadow", BORDER_DARK);
        defaults.put("Button.shadow", BORDER_DARK);
        defaults.put("Button.highlight", SURFACE_HOVER);
        defaults.put("Button.light", SURFACE_HOVER);
        defaults.put("Button.disabledText", TEXT_DISABLED);
        
        // ====== TOGGLE BUTTON ======
        defaults.put("ToggleButton.background", PANEL_DARK);
        defaults.put("ToggleButton.foreground", TEXT_PRIMARY);
        defaults.put("ToggleButton.select", ACCENT_BLUE);
        defaults.put("ToggleButton.focus", ACCENT_BLUE);
        
        // ====== TEXT FIELD ======
        defaults.put("TextField.background", PANEL_DARK);
        defaults.put("TextField.foreground", TEXT_PRIMARY);
        defaults.put("TextField.caretForeground", TEXT_PRIMARY);
        defaults.put("TextField.selectionBackground", ACCENT_BLUE);
        defaults.put("TextField.selectionForeground", Color.WHITE);
        defaults.put("TextField.inactiveBackground", PANEL_DARK);
        defaults.put("TextField.inactiveForeground", TEXT_SECONDARY);
        defaults.put("TextField.shadow", BORDER_DARK);
        defaults.put("TextField.darkShadow", BORDER_DARK);
        defaults.put("TextField.light", SURFACE_HOVER);
        defaults.put("TextField.highlight", SURFACE_HOVER);
        
        // ====== TEXT AREA ======
        defaults.put("TextArea.background", PANEL_DARK);
        defaults.put("TextArea.foreground", TEXT_PRIMARY);
        defaults.put("TextArea.caretForeground", TEXT_PRIMARY);
        defaults.put("TextArea.selectionBackground", ACCENT_BLUE);
        defaults.put("TextArea.selectionForeground", Color.WHITE);
        
        // ====== COMBO BOX ======
        defaults.put("ComboBox.background", PANEL_DARK);
        defaults.put("ComboBox.foreground", TEXT_PRIMARY);
        defaults.put("ComboBox.selectionBackground", ACCENT_BLUE);
        defaults.put("ComboBox.selectionForeground", Color.WHITE);
        defaults.put("ComboBox.disabledBackground", SECONDARY_DARK);
        defaults.put("ComboBox.disabledForeground", TEXT_DISABLED);
        defaults.put("ComboBox.buttonBackground", PANEL_DARK);
        
        // ====== LIST ======
        defaults.put("List.background", PANEL_DARK);
        defaults.put("List.foreground", TEXT_PRIMARY);
        defaults.put("List.selectionBackground", ACCENT_BLUE);
        defaults.put("List.selectionForeground", Color.WHITE);
        
        // ====== SCROLL PANE / BAR ======
        defaults.put("ScrollPane.background", PRIMARY_DARK);
        defaults.put("ScrollPane.foreground", TEXT_PRIMARY);
        defaults.put("ScrollBar.background", SECONDARY_DARK);
        defaults.put("ScrollBar.foreground", TEXT_SECONDARY);
        defaults.put("ScrollBar.thumb", BORDER_DARK);
        defaults.put("ScrollBar.track", SECONDARY_DARK);
        
        // ====== MENU ======
        defaults.put("MenuBar.background", PRIMARY_DARK);
        defaults.put("MenuBar.foreground", TEXT_PRIMARY);
        defaults.put("Menu.background", PANEL_DARK);
        defaults.put("Menu.foreground", TEXT_PRIMARY);
        defaults.put("Menu.selectionBackground", ACCENT_BLUE);
        defaults.put("Menu.selectionForeground", Color.WHITE);
        defaults.put("MenuItem.background", PANEL_DARK);
        defaults.put("MenuItem.foreground", TEXT_PRIMARY);
        defaults.put("MenuItem.selectionBackground", ACCENT_BLUE);
        defaults.put("MenuItem.selectionForeground", Color.WHITE);
        defaults.put("PopupMenu.background", PANEL_DARK);
        defaults.put("PopupMenu.foreground", TEXT_PRIMARY);
        defaults.put("PopupMenu.border", BorderFactory.createLineBorder(BORDER_DARK, 1));
        
        // ====== CHECK BOX / RADIO ======
        defaults.put("CheckBox.background", SECONDARY_DARK);
        defaults.put("CheckBox.foreground", TEXT_PRIMARY);
        defaults.put("RadioButton.background", SECONDARY_DARK);
        defaults.put("RadioButton.foreground", TEXT_PRIMARY);
        
        // ====== SLIDER ======
        defaults.put("Slider.background", SECONDARY_DARK);
        defaults.put("Slider.foreground", TEXT_PRIMARY);
        
        // ====== PROGRESS BAR ======
        defaults.put("ProgressBar.background", PANEL_DARK);
        defaults.put("ProgressBar.foreground", ACCENT_BLUE);
        
        // ====== TABBED PANE ======
        defaults.put("TabbedPane.background", SECONDARY_DARK);
        defaults.put("TabbedPane.foreground", TEXT_PRIMARY);
        defaults.put("TabbedPane.selected", PANEL_DARK);
        
        // ====== TABLE ======
        defaults.put("Table.background", PANEL_DARK);
        defaults.put("Table.foreground", TEXT_PRIMARY);
        defaults.put("Table.selectionBackground", ACCENT_BLUE);
        defaults.put("Table.selectionForeground", Color.WHITE);
        defaults.put("Table.gridColor", BORDER_DARK);
        defaults.put("TableHeader.background", SECONDARY_DARK);
        defaults.put("TableHeader.foreground", TEXT_PRIMARY);
        
        // ====== TREE ======
        defaults.put("Tree.background", PANEL_DARK);
        defaults.put("Tree.foreground", TEXT_PRIMARY);
        defaults.put("Tree.selectionBackground", ACCENT_BLUE);
        defaults.put("Tree.selectionForeground", Color.WHITE);
        defaults.put("Tree.textBackground", PANEL_DARK);
        defaults.put("Tree.textForeground", TEXT_PRIMARY);
        
        // ====== FILE CHOOSER ======
        defaults.put("FileChooser.background", SECONDARY_DARK);
        defaults.put("FileChooser.foreground", TEXT_PRIMARY);
        defaults.put("FileChooser.listViewBackground", PANEL_DARK);
        
        // ====== OPTION PANE ======
        defaults.put("OptionPane.background", PANEL_DARK);
        defaults.put("OptionPane.foreground", TEXT_PRIMARY);
        defaults.put("OptionPane.messageForeground", TEXT_PRIMARY);
        
        // ====== TOOL TIP ======
        defaults.put("ToolTip.background", PANEL_DARK);
        defaults.put("ToolTip.foreground", TEXT_PRIMARY);
        defaults.put("ToolTip.border", BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(4, 6, 4, 6)
        ));
        
        // ====== SPLIT PANE ======
        defaults.put("SplitPane.background", SECONDARY_DARK);
        defaults.put("SplitPane.dividerFocusColor", ACCENT_BLUE);
        
        // ====== SEPARATOR ======
        defaults.put("Separator.foreground", BORDER_DARK);
        defaults.put("Separator.background", SECONDARY_DARK);
        
        // ====== INTERNAL FRAME ======
        defaults.put("InternalFrame.background", SECONDARY_DARK);
        defaults.put("InternalFrame.foreground", TEXT_PRIMARY);
        
        // ====== TITLED BORDER ======
        defaults.put("TitledBorder.titleColor", TEXT_PRIMARY);
        defaults.put("TitledBorder.border", BorderFactory.createLineBorder(BORDER_DARK));
    }

    private void initUI() {
        loadConfig();
        loadUiPreferences();
        events.setStateProvider(this::eventState);
        startActivityLog("app_started");
        
        // Set theme Look and Feel
        try {
            // Use Metal L&F as base - it's more controllable than system L&F
            UIManager.setLookAndFeel("javax.swing.plaf.metal.MetalLookAndFeel");
            
            // Apply theme colors to UIManager
            applyUIManagerTheme();
            
            // Set default fonts
            Font defaultFont = new Font("Segoe UI", Font.PLAIN, 12);
            Font boldFont = new Font("Segoe UI", Font.BOLD, 12);
            UIDefaults defaults = UIManager.getDefaults();
            defaults.put("defaultFont", defaultFont);
            defaults.put("Button.font", defaultFont);
            defaults.put("ToggleButton.font", defaultFont);
            defaults.put("RadioButton.font", defaultFont);
            defaults.put("CheckBox.font", defaultFont);
            defaults.put("ColorChooser.font", defaultFont);
            defaults.put("ComboBox.font", defaultFont);
            defaults.put("Label.font", defaultFont);
            defaults.put("List.font", defaultFont);
            defaults.put("MenuBar.font", defaultFont);
            defaults.put("MenuItem.font", defaultFont);
            defaults.put("RadioButtonMenuItem.font", defaultFont);
            defaults.put("CheckBoxMenuItem.font", defaultFont);
            defaults.put("Menu.font", defaultFont);
            defaults.put("PopupMenu.font", defaultFont);
            defaults.put("OptionPane.font", defaultFont);
            defaults.put("Panel.font", defaultFont);
            defaults.put("ProgressBar.font", defaultFont);
            defaults.put("ScrollPane.font", defaultFont);
            defaults.put("Viewport.font", defaultFont);
            defaults.put("TabbedPane.font", defaultFont);
            defaults.put("Table.font", defaultFont);
            defaults.put("TableHeader.font", boldFont);
            defaults.put("TextField.font", defaultFont);
            defaults.put("PasswordField.font", defaultFont);
            defaults.put("TextArea.font", defaultFont);
            defaults.put("TextPane.font", defaultFont);
            defaults.put("EditorPane.font", defaultFont);
            defaults.put("TitledBorder.font", boldFont);
            defaults.put("ToolBar.font", defaultFont);
            defaults.put("ToolTip.font", defaultFont);
            defaults.put("Tree.font", defaultFont);
            defaults.put("Spinner.font", defaultFont);
            defaults.put("Slider.font", defaultFont);
            defaults.put("FileChooser.font", defaultFont);
            defaults.put("InternalFrame.titleFont", boldFont);
            
        } catch (Exception e) {
            e.printStackTrace();
        }
        
        // Set tooltip delay to 400ms for all buttons
        javax.swing.ToolTipManager.sharedInstance().setInitialDelay(400);
        
        frame = new JFrame("RIPPLE \u2014 Video Annotation Tool");
        frame.setDefaultCloseOperation(JFrame.DO_NOTHING_ON_CLOSE);  // Handle closing manually with confirmation
        frame.setLayout(new BorderLayout());
        frame.getContentPane().setBackground(PRIMARY_DARK);
        
        // Application icon (title bar and taskbar), matching the desktop shortcut
        frame.setIconImages(loadAppIcons());

        // Menu bar with professional styling and branding
        JMenuBar menuBar = new JMenuBar() {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g;
                g2d.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
                // Dark mode gradient
                Color gradientStart = PRIMARY_DARK;
                Color gradientEnd = new Color(22, 25, 30);
                GradientPaint gradient = new GradientPaint(0, 0, gradientStart, 0, getHeight(), gradientEnd);
                g2d.setPaint(gradient);
                g2d.fillRect(0, 0, getWidth(), getHeight());
            }
        };
        menuBar.setBorder(BorderFactory.createMatteBorder(0, 0, 1, 0, BORDER_DARK));
        menuBar.setOpaque(false);
        
        // Add RIPPLE branding to menu bar
        JLabel brandLabel = new JLabel("  RIPPLE  ");
        brandLabel.setFont(new Font("Segoe UI Black", Font.BOLD, 15));
        brandLabel.setForeground(ACCENT_BLUE);
        menuBar.add(brandLabel);
        menuBar.add(Box.createHorizontalStrut(10));

        JMenu fileMenu = createStyledMenu("  File  ");
        JMenuItem openMenuItem = createStyledMenuItem("  Open...          Ctrl+O  ");
        openMenuItem.addActionListener(e -> openTiff(pageLabel));
        fileMenu.add(openMenuItem);
        recentMenu = createStyledMenu("  Recent  ");
        fileMenu.add(recentMenu);
        refreshRecentMenu();
        fileMenu.addSeparator();
        JMenuItem saveMenuItem = createStyledMenuItem("  Save annotations...          Ctrl+S  ");
        saveMenuItem.addActionListener(e -> exportAnnotations());
        fileMenu.add(saveMenuItem);
        JMenuItem importMenuItem = createStyledMenuItem("  Import annotations...          Ctrl+I  ");
        importMenuItem.addActionListener(e -> importAnnotations());
        fileMenu.add(importMenuItem);
        JMenuItem exportVideoMenuItem = createStyledMenuItem("  Export video...  ");
        exportVideoMenuItem.addActionListener(e -> showExportVideoDialog());
        fileMenu.add(exportVideoMenuItem);
        JMenuItem trackMateMenuItem = createStyledMenuItem("  Export tracks for Fiji (TrackMate)...  ");
        trackMateMenuItem.setToolTipText("TrackMate XML: open in Fiji with Plugins > Tracking > Load a TrackMate file");
        trackMateMenuItem.addActionListener(e -> exportTrackMateXml());
        fileMenu.add(trackMateMenuItem);
        JMenuItem npzMenuItem = createStyledMenuItem("  Export tracks as NumPy arrays (.npz)...  ");
        npzMenuItem.setToolTipText("Point-tracking arrays for Python: tracks (N, T, 2), occluded (N, T), track_ids");
        npzMenuItem.addActionListener(e -> exportNpz());
        fileMenu.add(npzMenuItem);
        JMenuItem snapshotMenuItem = createStyledMenuItem("  Save view as image...  ");
        snapshotMenuItem.addActionListener(e -> saveViewAsImage());
        fileMenu.add(snapshotMenuItem);
        fileMenu.addSeparator();
        JMenuItem quitMenuItem = createStyledMenuItem("  Quit  ");
        quitMenuItem.addActionListener(e -> frame.dispatchEvent(new WindowEvent(frame, WindowEvent.WINDOW_CLOSING)));
        fileMenu.add(quitMenuItem);
        menuBar.add(fileMenu);

        JMenu editMenu = createStyledMenu("  Edit  ");
        undoMenuItem = createStyledMenuItem("  Undo");
        undoMenuItem.addActionListener(e -> undo());
        editMenu.add(undoMenuItem);
        redoMenuItem = createStyledMenuItem("  Redo");
        redoMenuItem.addActionListener(e -> redo());
        editMenu.add(redoMenuItem);
        editMenu.addSeparator();
        JMenuItem selectAllMenuItem = createStyledMenuItem("  Select all tracks          Ctrl+A  ");
        selectAllMenuItem.addActionListener(e -> selectAllTracks());
        editMenu.add(selectAllMenuItem);
        updateUndoRedoMenuItems();
        menuBar.add(editMenu);
        
        JMenu optionsMenu = createStyledMenu("  View  ");
        
        // Toggle configuration panel
        JMenuItem toggleConfigPanelItem = new JMenuItem("  Toggle Config Panel  ", Icons.of(Icons.Kind.MENU, 14, null));
        toggleConfigPanelItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        toggleConfigPanelItem.setBackground(PANEL_DARK);
        toggleConfigPanelItem.setForeground(TEXT_PRIMARY);
        toggleConfigPanelItem.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        toggleConfigPanelItem.addActionListener(e -> toggleConfigPanel());
        optionsMenu.add(toggleConfigPanelItem);

        followTrackMenuItem = new JCheckBoxMenuItem("  Follow selected track during playback  ");
        followTrackMenuItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        followTrackMenuItem.setBackground(PANEL_DARK);
        followTrackMenuItem.setForeground(TEXT_PRIMARY);
        followTrackMenuItem.setSelected(followTrackDuringPlayback);
        followTrackMenuItem.addActionListener(e -> {
            followTrackDuringPlayback = followTrackMenuItem.isSelected();
            persistChooserDirectories();
        });
        optionsMenu.add(followTrackMenuItem);

        onionSkinMenuItem = new JCheckBoxMenuItem("  Onion-skin previous frame  ");
        onionSkinMenuItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        onionSkinMenuItem.setBackground(PANEL_DARK);
        onionSkinMenuItem.setForeground(TEXT_PRIMARY);
        onionSkinMenuItem.setSelected(onionSkinEnabled);
        onionSkinMenuItem.addActionListener(e -> {
            onionSkinEnabled = onionSkinMenuItem.isSelected();
            onionSkinImage = null;
            onionSkinSourceSlice = -1;
            refreshOnionSkin();
            if (imageLabel != null) {
                imageLabel.repaint();
            }
            persistChooserDirectories();
        });
        optionsMenu.add(onionSkinMenuItem);
        
        optionsMenu.addSeparator();
        
        // Legacy access to old config dialog (for detailed editing)
        JMenuItem advancedConfigItem = new JMenuItem("  Advanced Configuration...  ", Icons.of(Icons.Kind.GEAR, 14, null));
        advancedConfigItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        advancedConfigItem.setBackground(PANEL_DARK);
        advancedConfigItem.setForeground(TEXT_PRIMARY);
        advancedConfigItem.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        advancedConfigItem.addActionListener(e -> editConfiguration());
        optionsMenu.add(advancedConfigItem);
        
        menuBar.add(optionsMenu);
        
        // Tools menu for advanced operations
        JMenu toolsMenu = new JMenu("  Tools  ");
        toolsMenu.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        toolsMenu.setForeground(TEXT_PRIMARY);
        toolsMenu.setOpaque(false);

        for (Object[] entry : new Object[][]{
                {"  Track statistics...  ", "Length, speed and straightness of every track, in calibrated units",
                    (Runnable) this::showTrackStatistics},
                {"  Check tracks for problems...  ", "Find sudden jumps, tracks that touch, and tracks at the image edge",
                    (Runnable) this::showQualityCheck},
                {"  Set scale and frame interval...  ", "Pixel size and time between frames, for statistics and exports",
                    (Runnable) this::showCalibrationDialog},
                {"  Annotation activity...  ", "How you annotated: time, clicks, the order you went through the video; "
                    + "recording settings", (Runnable) this::showActivityDialog}}) {
            JMenuItem item = new JMenuItem((String) entry[0]);
            item.setFont(new Font("Segoe UI", Font.PLAIN, 13));
            item.setBackground(PANEL_DARK);
            item.setForeground(TEXT_PRIMARY);
            item.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
            item.setToolTipText((String) entry[1]);
            Runnable action = (Runnable) entry[2];
            item.addActionListener(e -> action.run());
            toolsMenu.add(item);
        }
        toolsMenu.addSeparator();

        splitClipsMenuItem = new JMenuItem("  Split video into clips...");
        splitClipsMenuItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        splitClipsMenuItem.setBackground(PANEL_DARK);
        splitClipsMenuItem.setForeground(TEXT_PRIMARY);
        splitClipsMenuItem.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        splitClipsMenuItem.setToolTipText("Break a long video into RAM-safe clips");
        splitClipsMenuItem.addActionListener(e -> showSplitClipsDialog(false));
        toolsMenu.add(splitClipsMenuItem);

        fillClipsMenuItem = new JMenuItem("  Fill remaining clips...");
        fillClipsMenuItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        fillClipsMenuItem.setBackground(PANEL_DARK);
        fillClipsMenuItem.setForeground(TEXT_PRIMARY);
        fillClipsMenuItem.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        fillClipsMenuItem.setToolTipText("Propagate tracks through unvisited clips one at a time");
        fillClipsMenuItem.addActionListener(e -> fillRemainingClips());
        fillClipsMenuItem.setEnabled(false);
        toolsMenu.add(fillClipsMenuItem);

        toolsMenu.addSeparator();
        JMenuItem restartEngineItem = new JMenuItem("  Restart tracking engine  ");
        restartEngineItem.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        restartEngineItem.setBackground(PANEL_DARK);
        restartEngineItem.setForeground(TEXT_PRIMARY);
        restartEngineItem.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        restartEngineItem.setToolTipText("Stop and start the background tracking engine (use if tracking stops responding)");
        restartEngineItem.addActionListener(e -> {
            if (!blockIfServerBusy("Restart tracking engine")) {
                restartServer();
            }
        });
        toolsMenu.add(restartEngineItem);
        
        menuBar.add(toolsMenu);

        JMenu helpMenu = createStyledMenu("  Help  ");
        JMenuItem tutorialItem = createStyledMenuItem("  Interactive tutorial...  ");
        tutorialItem.setToolTipText("Track a neuron in a short jellyfish recording, step by step (about 5 minutes)");
        tutorialItem.addActionListener(e -> startTutorial());
        helpMenu.add(tutorialItem);
        JMenuItem helpTopicsItem = createStyledMenuItem("  Help topics...  ");
        helpTopicsItem.addActionListener(e -> showInstructions());
        helpMenu.add(helpTopicsItem);
        menuBar.add(helpMenu);
        
        frame.setJMenuBar(menuBar);

        // Center panel with professional dark canvas styling
        JPanel centerPanel = new JPanel(new BorderLayout());
        centerPanel.setBackground(PRIMARY_DARK);
        centerPanel.setBorder(BorderFactory.createEmptyBorder(0, 0, 0, 0));
        centerPanel.setMinimumSize(new Dimension(400, 200)); // Prevent center from collapsing too small

        // Image canvas - optimized like ImageJ's Canvas
        imageLabel = new JLabel() {
            @Override
            public void update(Graphics g) {
                // Skip background clear - go straight to paint (like ImageJ)
                paint(g);
            }
            
            @Override
            protected void paintComponent(Graphics g) {
                try {
                    paintComponentImpl(g);
                } catch (OutOfMemoryError e) {
                    // Handle OOM gracefully like ImageJ
                    System.gc();
                    g.setColor(getBackground());
                    g.fillRect(0, 0, getWidth(), getHeight());
                    g.setColor(Color.RED);
                    g.drawString("Out of memory - try zooming out", 10, 20);
                }
            }
            
            private void paintComponentImpl(Graphics g) {
                // Fill background first
                g.setColor(getBackground());
                g.fillRect(0, 0, getWidth(), getHeight());
                
                if (currentImage == null) return;
                
                int imgW = currentImage.getWidth();
                int imgH = currentImage.getHeight();
                int panelW = getWidth();
                int panelH = getHeight();
                
                // Calculate the full destination rectangle for the entire image
                // This is where the image would be if fully visible
                int dstX = (int) Math.floor(imageOffsetX);
                int dstY = (int) Math.floor(imageOffsetY);
                int dstW = (int) Math.ceil(imgW * zoomFactor);
                int dstH = (int) Math.ceil(imgH * zoomFactor);
                
                // Use nearest neighbor for zoomed-in to keep pixels sharp
                Graphics2D g2d = (Graphics2D) g;
                if (zoomFactor >= 1.0) {
                    g2d.setRenderingHint(RenderingHints.KEY_INTERPOLATION, 
                                         RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
                } else {
                    g2d.setRenderingHint(RenderingHints.KEY_INTERPOLATION, 
                                         RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                }
                
                // Draw the image scaled to the destination rectangle
                // drawImage will clip automatically to the panel bounds
                if (onionSkinEnabled && onionSkinImage != null) {
                    g2d.drawImage(onionSkinImage, dstX, dstY, dstX + dstW, dstY + dstH,
                                  0, 0, onionSkinImage.getWidth(), onionSkinImage.getHeight(), null);
                    g2d.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, 0.65f));
                    g2d.drawImage(currentImage, dstX, dstY, dstX + dstW, dstY + dstH,
                                  0, 0, imgW, imgH, null);
                    g2d.setComposite(AlphaComposite.SrcOver);
                } else {
                    g2d.drawImage(currentImage, dstX, dstY, dstX + dstW, dstY + dstH,
                                  0, 0, imgW, imgH, null);
                }
                
                // ====== OVERLAY COORDINATE CALCULATION ======
                // To match drawImage exactly, we use the same destination rectangle.
                // For an image pixel at (imgX, imgY), its screen position is:
                //   screenX = dstX + imgX * dstW / imgW
                //   screenY = dstY + imgY * dstH / imgH
                // The pixel occupies a rectangle of size (dstW/imgW) x (dstH/imgH)
                
                double pixelWidth = (double) dstW / imgW;
                double pixelHeight = (double) dstH / imgH;
                
                if (tutorial != null && tutorial.isActive()) {
                    tutorial.paintOverlay(g2d, currentSlice - 1, dstX, dstY, pixelWidth, pixelHeight);
                }

                // Draw hover preview (on all frames) - pixel-aligned cursor (square or circle)
                if (hoverPoint != null && selectedTrackId != null) {
                    Color trackColor = getTrackColor(selectedTrackId);
                    g2d.setColor(new Color(trackColor.getRed(), trackColor.getGreen(), 
                                        trackColor.getBlue(), 150));
                    
                    // Calculate cursor bounds in image coordinates
                    int halfB = (hoverCursorSize - 1) / 2;
                    int halfA = hoverCursorSize / 2;
                    int px1 = hoverPoint.x - halfB;
                    int py1 = hoverPoint.y - halfB;
                    int px2 = hoverPoint.x + halfA + 1;  // +1 because we want to include the last pixel
                    int py2 = hoverPoint.y + halfA + 1;
                    
                    // Convert to screen coordinates
                    int sx1 = dstX + (int) Math.floor(px1 * pixelWidth);
                    int sy1 = dstY + (int) Math.floor(py1 * pixelHeight);
                    int sx2 = dstX + (int) Math.floor(px2 * pixelWidth);
                    int sy2 = dstY + (int) Math.floor(py2 * pixelHeight);
                    int sw = sx2 - sx1;
                    int sh = sy2 - sy1;
                    
                    g2d.setStroke(new BasicStroke(Math.max(1.0f, (float)(pixelWidth / 3.0))));
                    
                    // Calculate center pixel screen coordinates
                    int screenX = dstX + (int) Math.floor(hoverPoint.x * pixelWidth);
                    int screenY = dstY + (int) Math.floor(hoverPoint.y * pixelHeight);
                    int screenW = (int) Math.ceil(pixelWidth);
                    int screenH = (int) Math.ceil(pixelHeight);
                    
                    if (cursorCircleMode) {
                        // Draw circle/ellipse
                        if (cursorOpaqueMode) {
                            g2d.fillOval(sx1, sy1, sw, sh);
                        } else {
                            // Draw center pixel filled + circle outline
                            g2d.fillRect(screenX, screenY, screenW, screenH);
                            g2d.drawOval(sx1, sy1, sw, sh);
                        }
                    } else {
                        // Draw square/rectangle
                        if (cursorOpaqueMode) {
                            g2d.fillRect(sx1, sy1, sw, sh);
                        } else {
                            // Draw center pixel filled + square outline
                            g2d.fillRect(screenX, screenY, screenW, screenH);
                            g2d.drawRect(sx1, sy1, sw, sh);
                        }
                    }
                }

                // Draw annotations
                int screenPixelW = (int) Math.ceil(pixelWidth);
                int screenPixelH = (int) Math.ceil(pixelHeight);
                
                for (Map.Entry<String, Map<Integer, Point>> trackEntry : annotationMapsForDisplay().entrySet()) {
                    String trackId = trackEntry.getKey();
                    Point p = trackEntry.getValue().get(currentSlice - 1);
                    if (p != null) {
                        Color color = getTrackColor(trackId);
                        g2d.setColor(color);
                        
                        int screenX = dstX + (int) Math.floor(p.x * pixelWidth);
                        int screenY = dstY + (int) Math.floor(p.y * pixelHeight);
                        
                        // Determine if this track should use cursor shape styling
                        boolean useShape = cursorPersistentMode || trackId.equals(selectedTrackId);
                        
                        // Check if this track is being trimmed
                        boolean isBeingTrimmed = trimModeActive && trackId.equals(trimModeTrackId);
                        
                        // Check if this track is being hovered in switch mode (Shift held)
                        boolean isHoveredForSwitch = trackSwitchModeActive && trackId.equals(hoveredTrackId);
                        
                        // Check if this is the currently selected track in switch mode (to show which track user is on)
                        boolean isCurrentTrackInSwitchMode = trackSwitchModeActive && trackId.equals(selectedTrackId);
                        
                        // Check if this track is being hovered in multi-select mode (Ctrl held)
                        boolean isHoveredForMultiSelect = multiSelectModeActive && trackId.equals(hoveredTrackId);
                        
                        // Check if this track is multi-selected for batch operations (Ctrl+click)
                        // Only show persistent ring when Ctrl is held (to avoid obstructing view)
                        boolean isMultiSelected = multiSelectModeActive && trackSelected.getOrDefault(trackId, false);
                        
                        if (useShape) {
                            // Calculate cursor bounds in image coordinates
                            int halfB = (hoverCursorSize - 1) / 2;
                            int halfA = hoverCursorSize / 2;
                            int px1 = p.x - halfB;
                            int py1 = p.y - halfB;
                            int px2 = p.x + halfA + 1;
                            int py2 = p.y + halfA + 1;
                            
                            int sx1 = dstX + (int) Math.floor(px1 * pixelWidth);
                            int sy1 = dstY + (int) Math.floor(py1 * pixelHeight);
                            int sx2 = dstX + (int) Math.floor(px2 * pixelWidth);
                            int sy2 = dstY + (int) Math.floor(py2 * pixelHeight);
                            int sw = sx2 - sx1;
                            int sh = sy2 - sy1;
                            
                            g2d.setStroke(new BasicStroke(Math.max(1.0f, (float)(pixelWidth / 3.0))));
                            
                            if (cursorCircleMode) {
                                // Draw circle/ellipse
                                if (cursorOpaqueMode) {
                                    g2d.fillOval(sx1, sy1, sw, sh);
                                } else {
                                    // Draw center pixel + circle outline
                                    g2d.fillRect(screenX, screenY, screenPixelW, screenPixelH);
                                    g2d.drawOval(sx1, sy1, sw, sh);
                                }
                            } else {
                                // Draw square/rectangle
                                if (cursorOpaqueMode) {
                                    g2d.fillRect(sx1, sy1, sw, sh);
                                } else {
                                    // Draw center pixel + square outline
                                    g2d.fillRect(screenX, screenY, screenPixelW, screenPixelH);
                                    g2d.drawRect(sx1, sy1, sw, sh);
                                }
                            }
                            
                            // Draw occlusion marker for occluded frames
                            // X = out-of-plane, + = object occlusion, circle = low-quality tracking
                            {
                                int occMarkerType = getOcclusionType(trackId, currentSlice - 1);
                                if (occMarkerType >= 0) {
                                    g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                                    int xInset = Math.max(2, (int)(sw * 0.15));
                                    int xLeft = sx1 + xInset;
                                    int xRight = sx1 + sw - xInset;
                                    int xTop = sy1 + xInset;
                                    int xBottom = sy1 + sh - xInset;
                                    int xMidX = sx1 + sw / 2;
                                    int xMidY = sy1 + sh / 2;
                                    // Draw dark outline first for contrast
                                    g2d.setColor(new Color(0, 0, 0, 180));
                                    g2d.setStroke(new BasicStroke(Math.max(4.0f, (float)(pixelWidth / 1.5)), 
                                                                   BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                                    drawOcclusionMarkerShape(g2d, occMarkerType, xLeft, xRight, xTop, xBottom, xMidX, xMidY);
                                    // Draw marker in track color on top
                                    g2d.setColor(color);
                                    g2d.setStroke(new BasicStroke(Math.max(2.0f, (float)(pixelWidth / 2.0)), 
                                                                   BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                                    drawOcclusionMarkerShape(g2d, occMarkerType, xLeft, xRight, xTop, xBottom, xMidX, xMidY);
                                }
                            }
                        } else {
                            // Non-selected track without persistent mode: just draw single pixel point
                            g2d.fillRect(screenX, screenY, screenPixelW, screenPixelH);
                            
                            // Draw occlusion marker for non-selected tracks (scaled to cursor size)
                            // X = out-of-plane, + = object occlusion, circle = low-quality tracking
                            {
                                int occMarkerType = getOcclusionType(trackId, currentSlice - 1);
                                if (occMarkerType >= 0) {
                                    g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                                    // Calculate marker size based on cursor size setting (for consistency)
                                    int halfB = (hoverCursorSize - 1) / 2;
                                    int halfA = hoverCursorSize / 2;
                                    int px1 = p.x - halfB;
                                    int py1 = p.y - halfB;
                                    int px2 = p.x + halfA + 1;
                                    int py2 = p.y + halfA + 1;
                                    
                                    int sx1 = dstX + (int) Math.floor(px1 * pixelWidth);
                                    int sy1 = dstY + (int) Math.floor(py1 * pixelHeight);
                                    int sx2 = dstX + (int) Math.floor(px2 * pixelWidth);
                                    int sy2 = dstY + (int) Math.floor(py2 * pixelHeight);
                                    int sw = sx2 - sx1;
                                    int sh = sy2 - sy1;
                                    
                                    int xInset = Math.max(2, (int)(sw * 0.15));
                                    int xLeft = sx1 + xInset;
                                    int xRight = sx1 + sw - xInset;
                                    int xTop = sy1 + xInset;
                                    int xBottom = sy1 + sh - xInset;
                                    int xMidX = sx1 + sw / 2;
                                    int xMidY = sy1 + sh / 2;
                                    // Draw dark outline first
                                    g2d.setColor(new Color(0, 0, 0, 180));
                                    g2d.setStroke(new BasicStroke(Math.max(3.0f, (float)(pixelWidth / 2.0)), 
                                                                   BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                                    drawOcclusionMarkerShape(g2d, occMarkerType, xLeft, xRight, xTop, xBottom, xMidX, xMidY);
                                    // Draw marker in track color
                                    g2d.setColor(color);
                                    g2d.setStroke(new BasicStroke(Math.max(1.5f, (float)(pixelWidth / 3.0)), 
                                                                   BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                                    drawOcclusionMarkerShape(g2d, occMarkerType, xLeft, xRight, xTop, xBottom, xMidX, xMidY);
                                }
                            }
                        }
                        
                        // Draw switch mode highlight ring (Shift held):
                        // 1. Hovered track - white ring for track user is about to switch to
                        // 2. Current track - shows which track user is currently on
                        if (isHoveredForSwitch || isCurrentTrackInSwitchMode) {
                            g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                            
                            // Calculate highlight ring size (larger than cursor)
                            int highlightRadius = Math.max(8, hoverCursorSize + 4);
                            int halfB = (highlightRadius - 1) / 2;
                            int halfA = highlightRadius / 2;
                            int px1 = p.x - halfB;
                            int py1 = p.y - halfB;
                            int px2 = p.x + halfA + 1;
                            int py2 = p.y + halfA + 1;
                            
                            int hx1 = dstX + (int) Math.floor(px1 * pixelWidth);
                            int hy1 = dstY + (int) Math.floor(py1 * pixelHeight);
                            int hx2 = dstX + (int) Math.floor(px2 * pixelWidth);
                            int hy2 = dstY + (int) Math.floor(py2 * pixelHeight);
                            int hw = hx2 - hx1;
                            int hh = hy2 - hy1;
                            
                            // Draw pulsing white highlight ring with track color glow
                            g2d.setStroke(new BasicStroke(Math.max(3.0f, (float)(pixelWidth / 2.0))));
                            g2d.setColor(new Color(255, 255, 255, 200));
                            g2d.drawOval(hx1 - 2, hy1 - 2, hw + 4, hh + 4);
                            
                            // Draw track color inner ring
                            g2d.setStroke(new BasicStroke(Math.max(2.0f, (float)(pixelWidth / 3.0))));
                            g2d.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), 255));
                            g2d.drawOval(hx1, hy1, hw, hh);
                            
                            // Draw track name label near the point
                            g2d.setFont(new Font("SansSerif", Font.BOLD, 11));
                            FontMetrics fm = g2d.getFontMetrics();
                            String label = trackId;
                            int labelWidth = fm.stringWidth(label);
                            int labelX = screenX + screenPixelW + 5;
                            int labelY = screenY + screenPixelH / 2 + fm.getAscent() / 2;
                            
                            // Background for label
                            g2d.setColor(new Color(0, 0, 0, 180));
                            g2d.fillRoundRect(labelX - 3, labelY - fm.getAscent(), labelWidth + 6, fm.getHeight(), 4, 4);
                            
                            // Label text
                            g2d.setColor(Color.WHITE);
                            g2d.drawString(label, labelX, labelY);
                        }
                        
                        // Draw highlight ring for multi-select mode:
                        // 1. Hovering over a track in multi-select mode (Ctrl held) - preview ring
                        // 2. Already multi-selected tracks (when Ctrl is held) - persistent ring
                        // Only draw if not already showing switch mode highlight (avoid duplicate rings)
                        if ((isHoveredForMultiSelect || isMultiSelected) && !isHoveredForSwitch && !isCurrentTrackInSwitchMode) {
                            g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                            
                            // Calculate highlight ring size (larger than cursor)
                            int highlightRadius = Math.max(8, hoverCursorSize + 4);
                            int halfB = (highlightRadius - 1) / 2;
                            int halfA = highlightRadius / 2;
                            int px1 = p.x - halfB;
                            int py1 = p.y - halfB;
                            int px2 = p.x + halfA + 1;
                            int py2 = p.y + halfA + 1;
                            
                            int hx1 = dstX + (int) Math.floor(px1 * pixelWidth);
                            int hy1 = dstY + (int) Math.floor(py1 * pixelHeight);
                            int hx2 = dstX + (int) Math.floor(px2 * pixelWidth);
                            int hy2 = dstY + (int) Math.floor(py2 * pixelHeight);
                            int hw = hx2 - hx1;
                            int hh = hy2 - hy1;
                            
                            // Draw cyan/teal highlight ring to distinguish from shift-hover (white ring)
                            // Using a distinct color helps users differentiate multi-select from track-switch
                            g2d.setStroke(new BasicStroke(Math.max(2.5f, (float)(pixelWidth / 2.5))));
                            g2d.setColor(new Color(0, 220, 220, 200));  // Cyan for multi-select
                            g2d.drawOval(hx1 - 2, hy1 - 2, hw + 4, hh + 4);
                            
                            // Draw track color inner ring
                            g2d.setStroke(new BasicStroke(Math.max(1.5f, (float)(pixelWidth / 4.0))));
                            g2d.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), 230));
                            g2d.drawOval(hx1, hy1, hw, hh);
                            
                            // Draw track name label near the point
                            g2d.setFont(new Font("SansSerif", Font.BOLD, 11));
                            FontMetrics fm = g2d.getFontMetrics();
                            String label = trackId;
                            int labelWidth = fm.stringWidth(label);
                            int labelX = screenX + screenPixelW + 5;
                            int labelY = screenY + screenPixelH / 2 + fm.getAscent() / 2;
                            
                            // Background for label (cyan tint to match selection ring)
                            g2d.setColor(new Color(0, 60, 60, 200));
                            g2d.fillRoundRect(labelX - 3, labelY - fm.getAscent(), labelWidth + 6, fm.getHeight(), 4, 4);
                            
                            // Label text (cyan tint)
                            g2d.setColor(new Color(180, 255, 255));
                            g2d.drawString(label, labelX, labelY);
                        }
                        
                        // Draw highlight ring for track being trimmed
                        if (isBeingTrimmed) {
                            g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                            
                            // Calculate highlight ring size (larger than cursor)
                            int highlightRadius = Math.max(10, hoverCursorSize + 6);
                            int halfB = (highlightRadius - 1) / 2;
                            int halfA = highlightRadius / 2;
                            int px1 = p.x - halfB;
                            int py1 = p.y - halfB;
                            int px2 = p.x + halfA + 1;
                            int py2 = p.y + halfA + 1;
                            
                            int hx1 = dstX + (int) Math.floor(px1 * pixelWidth);
                            int hy1 = dstY + (int) Math.floor(py1 * pixelHeight);
                            int hx2 = dstX + (int) Math.floor(px2 * pixelWidth);
                            int hy2 = dstY + (int) Math.floor(py2 * pixelHeight);
                            int hw = hx2 - hx1;
                            int hh = hy2 - hy1;
                            
                            // Draw animated trim indicator - alternating green/red for start/end
                            g2d.setStroke(new BasicStroke(Math.max(3.0f, (float)(pixelWidth / 2.0)), 
                                BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 0f, new float[]{8f, 4f}, 0f));
                            g2d.setColor(new Color(ACCENT_GREEN.getRed(), ACCENT_GREEN.getGreen(), ACCENT_GREEN.getBlue(), 220));
                            g2d.drawOval(hx1 - 3, hy1 - 3, hw + 6, hh + 6);
                            
                            // Draw inner track color ring
                            g2d.setStroke(new BasicStroke(Math.max(2.0f, (float)(pixelWidth / 3.0))));
                            g2d.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), 255));
                            g2d.drawOval(hx1, hy1, hw, hh);
                            
                            // Draw "TRIMMING" label
                            g2d.setFont(new Font("SansSerif", Font.BOLD, 11));
                            FontMetrics fm = g2d.getFontMetrics();
                            String label = "Trimming " + trackId;
                            int labelWidth = fm.stringWidth(label);
                            int labelX = screenX + screenPixelW + 5;
                            int labelY = screenY + screenPixelH / 2 + fm.getAscent() / 2;
                            
                            // Background for label (green tint)
                            g2d.setColor(new Color(30, 80, 30, 200));
                            g2d.fillRoundRect(labelX - 3, labelY - fm.getAscent(), labelWidth + 6, fm.getHeight(), 4, 4);
                            
                            // Label text
                            g2d.setColor(new Color(150, 255, 150));
                            g2d.drawString(label, labelX, labelY);
                        }
                    }
                }
                
            }
        };
        imageLabel.setHorizontalAlignment(JLabel.LEFT);
        imageLabel.setOpaque(true);
        imageLabel.setBackground(PRIMARY_DARK);
        imageLabel.setDoubleBuffered(true);  // Ensure double buffering for smooth rendering

        JScrollPane scrollPane = new JScrollPane(imageLabel);
        scrollPane.setBorder(BorderFactory.createEmptyBorder());
        scrollPane.getViewport().setBackground(PRIMARY_DARK);
        scrollPane.setBackground(PRIMARY_DARK);
        styleScrollPane(scrollPane);
        
        // Create video overlay panel using JLayeredPane for non-intrusive controls
        JLayeredPane videoLayeredPane = new JLayeredPane();
        videoLayeredPane.setLayout(null); // Manual positioning for overlay controls
        
        // Add scroll pane as the base layer
        scrollPane.setBounds(0, 0, 800, 600);
        videoLayeredPane.add(scrollPane, JLayeredPane.DEFAULT_LAYER);
        
        // Create cursor controls overlay (top-left, semi-transparent)
        cursorOverlayPanel = createCursorOverlayPanel();
        cursorOverlayPanel.setBounds(8, 8, cursorOverlayPanel.getPreferredSize().width, cursorOverlayPanel.getPreferredSize().height);
        videoLayeredPane.add(cursorOverlayPanel, JLayeredPane.PALETTE_LAYER);
        
        // Create zoom controls overlay (bottom-right, semi-transparent)
        zoomOverlayPanel = createZoomOverlayPanel();
        zoomOverlayPanel.setBounds(600, 500, zoomOverlayPanel.getPreferredSize().width, zoomOverlayPanel.getPreferredSize().height);
        videoLayeredPane.add(zoomOverlayPanel, JLayeredPane.PALETTE_LAYER);
        
        // Handle resize to reposition overlay panels
        videoLayeredPane.addComponentListener(new ComponentAdapter() {
            @Override
            public void componentResized(ComponentEvent e) {
                int w = videoLayeredPane.getWidth();
                int h = videoLayeredPane.getHeight();
                scrollPane.setBounds(0, 0, w, h);
                // Keep cursor controls at top-left with margin
                cursorOverlayPanel.setBounds(8, 8, cursorOverlayPanel.getPreferredSize().width, cursorOverlayPanel.getPreferredSize().height);
                // Keep zoom controls at bottom-right with margin
                int zoomW = zoomOverlayPanel.getPreferredSize().width;
                int zoomH = zoomOverlayPanel.getPreferredSize().height;
                zoomOverlayPanel.setBounds(w - zoomW - 8, h - zoomH - 8, zoomW, zoomH);
            }
        });
        
        centerPanel.add(videoLayeredPane, BorderLayout.CENTER);
        
        // Frame navigation panel with professional styling
        frameNavPanel = new JPanel(new BorderLayout(12, 0)) {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g;
                g2d.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
                // Solid background color based on theme
                g2d.setColor(PANEL_DARK);
                g2d.fillRect(0, 0, getWidth(), getHeight());
            }
        };
        frameNavPanel.setOpaque(false);
        frameNavPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createMatteBorder(1, 0, 0, 0, BORDER_DARK),
            BorderFactory.createEmptyBorder(10, 20, 10, 20)
        ));
        
        pageLabel = new JLabel("Frame: 0 / 0", SwingConstants.CENTER);
        pageLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        pageLabel.setForeground(ACCENT_BLUE);
        pageLabel.setOpaque(false);
        
        frameSlider = new JSlider(1, 1, 1) {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2 = (Graphics2D) g.create();
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                
                // Clip to prevent drawing outside slider bounds
                g2.setClip(0, 0, getWidth(), getHeight());
                
                // Calculate the track area bounds
                Insets insets = getInsets();
                int trackLeft = insets.left + 6;  // Account for thumb width
                int trackRight = getWidth() - insets.right - 6;
                int trackWidth = trackRight - trackLeft;
                int trackY = getHeight() / 2;
                
                // Paint trim mode range indicators if active
                if (trimModeActive && totalSlices > 1) {
                    int rangeMin = trimModeMinFrame + 1;  // Convert to 1-indexed
                    int rangeMax = trimModeMaxFrame + 1;
                    int startVal = trimModeStartValue + 1;
                    int endVal = trimModeEndValue + 1;
                    
                    // Calculate positions
                    double rangeMinRatio = (double)(rangeMin - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    double rangeMaxRatio = (double)(rangeMax - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    double startRatio = (double)(startVal - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    double endRatio = (double)(endVal - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    
                    int rangeMinX = trackLeft + (int)(rangeMinRatio * trackWidth);
                    int rangeMaxX = trackLeft + (int)(rangeMaxRatio * trackWidth);
                    int startX = trackLeft + (int)(startRatio * trackWidth);
                    int endX = trackLeft + (int)(endRatio * trackWidth);
                    
                    // Draw track range background (frames the track spans)
                    g2.setColor(new Color(80, 80, 80, 150));
                    g2.fillRoundRect(rangeMinX, trackY - 4, rangeMaxX - rangeMinX, 8, 4, 4);
                    
                    // Draw selected range (what will be kept)
                    Color trackColor = getTrackColor(trimModeTrackId);
                    g2.setColor(new Color(trackColor.getRed(), trackColor.getGreen(), trackColor.getBlue(), 180));
                    g2.fillRoundRect(startX, trackY - 6, endX - startX, 12, 6, 6);
                    
                    // Draw trimmed areas (what will be removed) with hatching pattern
                    g2.setColor(new Color(ACCENT_RED.getRed(), ACCENT_RED.getGreen(), ACCENT_RED.getBlue(), 100));
                    if (startX > rangeMinX) {
                        g2.fillRoundRect(rangeMinX, trackY - 4, startX - rangeMinX, 8, 4, 4);
                    }
                    if (endX < rangeMaxX) {
                        g2.fillRoundRect(endX, trackY - 4, rangeMaxX - endX, 8, 4, 4);
                    }
                    
                    // Draw start thumb
                    g2.setColor(ACCENT_GREEN);
                    g2.fillOval(startX - 8, trackY - 10, 16, 20);
                    g2.setColor(Color.WHITE);
                    g2.setStroke(new BasicStroke(2));
                    g2.drawLine(startX - 2, trackY - 4, startX - 2, trackY + 4);
                    g2.drawLine(startX + 2, trackY - 4, startX + 2, trackY + 4);
                    
                    // Draw end thumb
                    g2.setColor(ACCENT_RED);
                    g2.fillOval(endX - 8, trackY - 10, 16, 20);
                    g2.setColor(Color.WHITE);
                    g2.drawLine(endX - 2, trackY - 4, endX - 2, trackY + 4);
                    g2.drawLine(endX + 2, trackY - 4, endX + 2, trackY + 4);
                    
                    // Draw frame numbers at thumbs
                    g2.setColor(TEXT_PRIMARY);
                    g2.setFont(new Font("Segoe UI", Font.BOLD, 10));
                    FontMetrics fm = g2.getFontMetrics();
                    String startStr = String.valueOf(startVal);
                    String endStr = String.valueOf(endVal);
                    g2.drawString(startStr, startX - fm.stringWidth(startStr) / 2, trackY - 14);
                    g2.drawString(endStr, endX - fm.stringWidth(endStr) / 2, trackY + 22);
                }
                // Paint occlusion mode segment indicators if active
                else if (occlusionModeActive && occlusionModeSegments != null && totalSlices > 1) {
                    int rangeMin = occlusionModeMinFrame + 1;  // Convert to 1-indexed
                    int rangeMax = occlusionModeMaxFrame + 1;
                    
                    double rangeMinRatio = (double)(rangeMin - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    double rangeMaxRatio = (double)(rangeMax - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    int rangeMinX = trackLeft + (int)(rangeMinRatio * trackWidth);
                    int rangeMaxX = trackLeft + (int)(rangeMaxRatio * trackWidth);
                    
                    // Draw track range background (default: GREEN for visible)
                    g2.setColor(new Color(ACCENT_GREEN.getRed(), ACCENT_GREEN.getGreen(), ACCENT_GREEN.getBlue(), 120));
                    g2.fillRoundRect(rangeMinX, trackY - 6, rangeMaxX - rangeMinX, 12, 6, 6);
                    
                    // Draw occlusion segments (RED out-of-plane, ORANGE object, YELLOW low-quality)
                    for (int[] seg : occlusionModeSegments) {
                        int segStart = seg[0] + 1;  // Convert to 1-indexed
                        int segEnd = seg[1] + 1;
                        int segType = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
                        Color segColor = occlusionTypeColor(segType);
                        
                        double segStartRatio = (double)(segStart - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                        double segEndRatio = (double)(segEnd - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                        int segStartX = trackLeft + (int)(segStartRatio * trackWidth);
                        int segEndX = trackLeft + (int)(segEndRatio * trackWidth);
                        
                        // Draw occlusion segment in type-appropriate color
                        g2.setColor(new Color(segColor.getRed(), segColor.getGreen(), segColor.getBlue(), 200));
                        g2.fillRoundRect(segStartX, trackY - 7, Math.max(4, segEndX - segStartX), 14, 6, 6);
                        
                        // Draw segment boundary markers
                        g2.setColor(Color.WHITE);
                        g2.setStroke(new BasicStroke(2, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                        g2.drawLine(segStartX, trackY - 9, segStartX, trackY + 9);
                        g2.drawLine(segEndX, trackY - 9, segEndX, trackY + 9);
                    }
                    
                    // Draw pending occlusion segment indicator (dashed line from start to current)
                    if (occlusionModePendingStart >= 0) {
                        int pendingStart = occlusionModePendingStart + 1;  // Convert to 1-indexed
                        int currentFrame = getValue();
                        Color pendingColor = occlusionTypeColor(occlusionModeSelectedType);
                        
                        double pendingStartRatio = (double)(pendingStart - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                        double currentRatio = (double)(currentFrame - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                        
                        int pendingStartX = trackLeft + (int)(pendingStartRatio * trackWidth);
                        int currentX = trackLeft + (int)(currentRatio * trackWidth);
                        
                        // Draw pending region with dashed border
                        int leftX = Math.min(pendingStartX, currentX);
                        int rightX = Math.max(pendingStartX, currentX);
                        
                        g2.setColor(new Color(pendingColor.getRed(), pendingColor.getGreen(), pendingColor.getBlue(), 100));
                        g2.fillRoundRect(leftX, trackY - 6, rightX - leftX, 12, 4, 4);
                        
                        // Dashed border
                        g2.setColor(pendingColor);
                        g2.setStroke(new BasicStroke(2, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND, 
                                                      1.0f, new float[]{4.0f, 4.0f}, 0.0f));
                        g2.drawRoundRect(leftX, trackY - 6, rightX - leftX, 12, 4, 4);
                        
                        // Draw start marker
                        g2.setStroke(new BasicStroke(3));
                        g2.drawLine(pendingStartX, trackY - 10, pendingStartX, trackY + 10);
                    }
                    
                    // Draw current frame indicator
                    int currentFrame = getValue();
                    double currentRatio = (double)(currentFrame - getMinimum()) / Math.max(1, getMaximum() - getMinimum());
                    int currentX = trackLeft + (int)(currentRatio * trackWidth);
                    
                    // Check if current frame is visible or occluded (and which type)
                    int occType = -1;  // -1 = visible
                    for (int[] seg : occlusionModeSegments) {
                        if (currentFrame - 1 >= seg[0] && currentFrame - 1 <= seg[1]) {
                            occType = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
                            break;
                        }
                    }
                    
                    // Draw current frame indicator (green if visible, otherwise type color)
                    Color indicatorColor = occType < 0 ? ACCENT_GREEN : occlusionTypeColor(occType);
                    g2.setColor(indicatorColor);
                    g2.setStroke(new BasicStroke(1));
                    g2.fillOval(currentX - 7, trackY - 9, 14, 18);
                    g2.setColor(Color.WHITE);
                    g2.setStroke(new BasicStroke(2));
                    g2.drawOval(currentX - 7, trackY - 9, 14, 18);
                    
                    // Draw frame number below
                    g2.setFont(new Font("Segoe UI", Font.BOLD, 10));
                    FontMetrics fm = g2.getFontMetrics();
                    String frameStr = String.valueOf(currentFrame);
                    g2.setColor(TEXT_PRIMARY);
                    g2.drawString(frameStr, currentX - fm.stringWidth(frameStr) / 2, trackY + 24);
                }
                // Paint anchor point indicators only for the selected track (when not in trim/occlusion mode)
                else if (totalSlices > 1 && selectedTrackId != null && trackAnchors.containsKey(selectedTrackId)) {
                    // Draw anchor indicators only for the selected track
                    List<Anchor> anchors = trackAnchors.get(selectedTrackId);
                    Color trackColor = getTrackColor(selectedTrackId);
                    
                    for (Anchor anchor : anchors) {
                        // Convert 0-indexed frame to 1-indexed slider position
                        int sliderFrame = anchor.frame + 1;
                        if (sliderFrame >= getMinimum() && sliderFrame <= getMaximum()) {
                            // Calculate x position
                            double ratio = (double)(sliderFrame - getMinimum()) / (getMaximum() - getMinimum());
                            int x = trackLeft + (int)(ratio * trackWidth);
                            
                            // Draw vertical line
                            g2.setColor(new Color(trackColor.getRed(), trackColor.getGreen(), trackColor.getBlue(), 180));
                            g2.setStroke(new BasicStroke(3, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                            g2.drawLine(x, trackY - 8, x, trackY + 8);
                            
                            // Draw small circle at top
                            g2.fillOval(x - 3, trackY - 11, 6, 6);
                        }
                    }

                    // AnchorTrack's suggested frame: amber triangle under the track
                    Integer suggested = anchorTrackSuggestion(selectedTrackId);
                    if (suggested != null) {
                        int sliderFrame = suggested + 1;
                        if (sliderFrame >= getMinimum() && sliderFrame <= getMaximum()) {
                            double ratio = (double) (sliderFrame - getMinimum()) / (getMaximum() - getMinimum());
                            int x = trackLeft + (int) (ratio * trackWidth);
                            int[] xs = {x, x - 5, x + 5};
                            int[] ys = {trackY + 6, trackY + 14, trackY + 14};
                            g2.setColor(new Color(255, 184, 0, 230));
                            g2.fillPolygon(xs, ys, 3);
                            g2.setColor(new Color(0, 0, 0, 140));
                            g2.setStroke(new BasicStroke(1f));
                            g2.drawPolygon(xs, ys, 3);
                        }
                    }
                }
                
                g2.dispose();
            }
        };
        
        // Add mouse listeners for trim mode thumb dragging
        frameSlider.addMouseListener(new MouseAdapter() {
            @Override
            public void mousePressed(MouseEvent e) {
                if (!trimModeActive) return;
                
                // Calculate which thumb was clicked
                Insets insets = frameSlider.getInsets();
                int trackLeft = insets.left + 6;
                int trackRight = frameSlider.getWidth() - insets.right - 6;
                int trackWidth = trackRight - trackLeft;
                
                int startVal = trimModeStartValue + 1;
                int endVal = trimModeEndValue + 1;
                double startRatio = (double)(startVal - frameSlider.getMinimum()) / Math.max(1, frameSlider.getMaximum() - frameSlider.getMinimum());
                double endRatio = (double)(endVal - frameSlider.getMinimum()) / Math.max(1, frameSlider.getMaximum() - frameSlider.getMinimum());
                int startX = trackLeft + (int)(startRatio * trackWidth);
                int endX = trackLeft + (int)(endRatio * trackWidth);
                
                int mouseX = e.getX();
                int distToStart = Math.abs(mouseX - startX);
                int distToEnd = Math.abs(mouseX - endX);
                
                // Click on start thumb
                if (distToStart < 15 && distToStart <= distToEnd) {
                    trimModeDraggingStart = true;
                    trimModeDraggingEnd = false;
                }
                // Click on end thumb
                else if (distToEnd < 15) {
                    trimModeDraggingStart = false;
                    trimModeDraggingEnd = true;
                }
                // Click somewhere else - move the closer thumb
                else {
                    if (distToStart < distToEnd) {
                        trimModeDraggingStart = true;
                        updateTrimModeFromMouse(e.getX(), true);
                    } else {
                        trimModeDraggingEnd = true;
                        updateTrimModeFromMouse(e.getX(), false);
                    }
                }
            }
            
            @Override
            public void mouseReleased(MouseEvent e) {
                trimModeDraggingStart = false;
                trimModeDraggingEnd = false;
            }
        });
        
        frameSlider.addMouseMotionListener(new MouseMotionAdapter() {
            @Override
            public void mouseDragged(MouseEvent e) {
                if (!trimModeActive) return;
                
                if (trimModeDraggingStart) {
                    updateTrimModeFromMouse(e.getX(), true);
                } else if (trimModeDraggingEnd) {
                    updateTrimModeFromMouse(e.getX(), false);
                }
            }
        });
        
        frameSlider.setEnabled(false);
        frameSlider.setMajorTickSpacing(10);
        frameSlider.setMinorTickSpacing(1);
        frameSlider.setPaintTicks(false);
        frameSlider.setPaintLabels(false);
        frameSlider.setBackground(SECONDARY_DARK);
        frameSlider.setForeground(ACCENT_BLUE);
        frameSlider.setOpaque(false);
        // Set preferred height to accommodate custom graphics (track markers, frame numbers)
        frameSlider.setPreferredSize(new Dimension(100, 50));
        
        // Add mouse wheel zoom support to slider
        frameSlider.addMouseWheelListener(e -> {
            if (totalSlices <= 1) return;
            
            if (e.isControlDown()) {
                // Ctrl+wheel = zoom in/out centered on current frame
                int rotation = e.getWheelRotation();
                if (rotation < 0) {
                    zoomSliderIn();
                } else {
                    zoomSliderOut();
                }
                e.consume();
            } else if (sliderZoomed) {
                // If zoomed, wheel without Ctrl scrolls the zoom window
                int rotation = e.getWheelRotation();
                int range = sliderZoomEnd - sliderZoomStart;
                int shift = Math.max(1, range / 10) * rotation;
                
                int newStart = sliderZoomStart + shift;
                int newEnd = sliderZoomEnd + shift;
                
                // Clamp to valid range
                if (newStart < 1) {
                    newStart = 1;
                    newEnd = 1 + range;
                }
                if (newEnd > totalSlices) {
                    newEnd = totalSlices;
                    newStart = Math.max(1, totalSlices - range);
                }
                
                sliderZoomStart = newStart;
                sliderZoomEnd = newEnd;
                updateSliderZoomRange();
                e.consume();
            }
        });
        
        // Create zoom controls panel (right side of slider)
        JPanel sliderZoomPanel = new JPanel();
        sliderZoomPanel.setLayout(new BoxLayout(sliderZoomPanel, BoxLayout.X_AXIS));
        sliderZoomPanel.setOpaque(false);
        
        sliderZoomLabel = new JLabel("");
        sliderZoomLabel.setFont(new Font("Segoe UI", Font.PLAIN, 10));
        sliderZoomLabel.setForeground(TEXT_SECONDARY);
        sliderZoomLabel.setVisible(false);
        
        sliderZoomInButton = new JButton("+") {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                if (getModel().isPressed()) {
                    g2d.setColor(ACCENT_BLUE.darker());
                } else if (getModel().isRollover()) {
                    g2d.setColor(ACCENT_BLUE);
                } else {
                    g2d.setColor(new Color(60, 60, 65));
                }
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 6, 6);
                g2d.dispose();
                super.paintComponent(g);
            }
        };
        sliderZoomInButton.setFont(new Font("Segoe UI", Font.BOLD, 14));
        sliderZoomInButton.setForeground(TEXT_PRIMARY);
        sliderZoomInButton.setPreferredSize(new Dimension(28, 28));
        sliderZoomInButton.setMinimumSize(new Dimension(28, 28));
        sliderZoomInButton.setMaximumSize(new Dimension(28, 28));
        sliderZoomInButton.setBorder(BorderFactory.createEmptyBorder());
        sliderZoomInButton.setFocusPainted(false);
        sliderZoomInButton.setContentAreaFilled(false);
        sliderZoomInButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        sliderZoomInButton.setToolTipText("Zoom in timeline (Ctrl+Scroll)");
        sliderZoomInButton.addActionListener(e -> zoomSliderIn());
        
        sliderZoomOutButton = new JButton("−") {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                if (getModel().isPressed()) {
                    g2d.setColor(ACCENT_BLUE.darker());
                } else if (getModel().isRollover()) {
                    g2d.setColor(ACCENT_BLUE);
                } else {
                    g2d.setColor(new Color(60, 60, 65));
                }
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 6, 6);
                g2d.dispose();
                super.paintComponent(g);
            }
        };
        sliderZoomOutButton.setFont(new Font("Segoe UI", Font.BOLD, 14));
        sliderZoomOutButton.setForeground(TEXT_PRIMARY);
        sliderZoomOutButton.setPreferredSize(new Dimension(28, 28));
        sliderZoomOutButton.setMinimumSize(new Dimension(28, 28));
        sliderZoomOutButton.setMaximumSize(new Dimension(28, 28));
        sliderZoomOutButton.setBorder(BorderFactory.createEmptyBorder());
        sliderZoomOutButton.setFocusPainted(false);
        sliderZoomOutButton.setContentAreaFilled(false);
        sliderZoomOutButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        sliderZoomOutButton.setToolTipText("Zoom out timeline (Ctrl+Scroll)");
        sliderZoomOutButton.addActionListener(e -> zoomSliderOut());
        
        sliderZoomPanel.add(Box.createHorizontalStrut(6));
        sliderZoomPanel.add(sliderZoomLabel);
        sliderZoomPanel.add(Box.createHorizontalStrut(4));
        sliderZoomPanel.add(sliderZoomOutButton);
        sliderZoomPanel.add(Box.createHorizontalStrut(2));
        sliderZoomPanel.add(sliderZoomInButton);
        
        frameNavPanel.add(pageLabel, BorderLayout.WEST);
        frameNavPanel.add(frameSlider, BorderLayout.CENTER);
        frameNavPanel.add(sliderZoomPanel, BorderLayout.EAST);

        batchUiListener = batchListener();
        batchStrip = VideoBatchPanel.createStrip(batchCoordinator, batchUiListener);
        batchBanner = VideoBatchPanel.createBanner(batchCoordinator, batchUiListener);
        JPanel southStack = new JPanel(new BorderLayout());
        southStack.setOpaque(false);
        JPanel clipChrome = new JPanel(new BorderLayout());
        clipChrome.setOpaque(false);
        clipChrome.add(batchBanner, BorderLayout.NORTH);
        clipChrome.add(batchStrip, BorderLayout.CENTER);
        southStack.add(clipChrome, BorderLayout.NORTH);
        southStack.add(frameNavPanel, BorderLayout.CENTER);
        centerPanel.add(southStack, BorderLayout.SOUTH);
        
        // Create left configuration panel
        JPanel leftConfigPanel = createConfigurationPanel();
        
        // Create right annotation panel
        JPanel rightAnnotationPanel = createAnnotationPanel();
        
        JViewport viewport = scrollPane.getViewport();
        
        // Frame slider listener - minimal updates during drag (like ImageJ)
        frameSlider.setName("slider");  // the tutorial points at it
        frameSlider.addChangeListener(e -> {
            // In trim mode, slider changes are handled by our custom mouse handlers
            if (trimModeActive) return;
            
            int newSlice = frameSlider.getValue();
            if (newSlice != currentSlice && imp != null) {
                navigateVia("slider");
                currentSlice = clampNavigationSlice(newSlice);
                updateFrameStatus();
                
                if (frameSlider.getValueIsAdjusting()) {
                    // While dragging: update image and coordinate display
                    loadSliceImageFast();
                    refreshAnnotationList(); // Update coordinates while dragging
                } else {
                    // On release: do full update including annotation list
                    loadSliceImage();
                    refreshAnnotationList();
                }
            }
        });
        
        // Use JSplitPane to make panels resizable
        // Create nested split panes: left panel | (center | right panel)
        rightSplitPane = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, centerPanel, rightAnnotationPanel);
        rightSplitPane.setDividerLocation(0.75); // Center panel gets 75% of space initially
        rightSplitPane.setResizeWeight(1.0); // Center panel grows/shrinks
        rightSplitPane.setContinuousLayout(true);
        rightSplitPane.setOneTouchExpandable(true); // Add one-touch expand buttons on divider
        styleSplitPane(rightSplitPane);
        
        leftSplitPane = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, leftConfigPanel, rightSplitPane);
        leftSplitPane.setDividerLocation(configPanelWidth);
        leftSplitPane.setResizeWeight(0.0); // Left panel stays fixed size
        leftSplitPane.setContinuousLayout(true);
        leftSplitPane.setOneTouchExpandable(true); // Add one-touch expand buttons on divider
        styleSplitPane(leftSplitPane);
        
        // Enforce maximum size for left config panel (can only shrink, not expand beyond default)
        leftSplitPane.addPropertyChangeListener(JSplitPane.DIVIDER_LOCATION_PROPERTY, evt -> {
            int location = (Integer) evt.getNewValue();
            if (location > configPanelWidth) {
                SwingUtilities.invokeLater(() -> leftSplitPane.setDividerLocation(configPanelWidth));
            }
        });
        
        // Enforce maximum size for right annotation panel (can only shrink, not expand beyond default)
        rightSplitPane.addPropertyChangeListener(JSplitPane.DIVIDER_LOCATION_PROPERTY, evt -> {
            int location = (Integer) evt.getNewValue();
            int minLocation = rightSplitPane.getWidth() - annotationPanelWidth - rightSplitPane.getDividerSize();
            if (rightSplitPane.getWidth() > 0 && location < minLocation) {
                SwingUtilities.invokeLater(() -> rightSplitPane.setDividerLocation(minLocation));
            }
        });
        
        frame.add(leftSplitPane, BorderLayout.CENTER);

        // Mouse Events - KEEPING ALL ORIGINAL MOUSE HANDLERS
        imageLabel.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseClicked(MouseEvent e) {
                if (SwingUtilities.isLeftMouseButton(e)) handleImageClick(e);
            }
            @Override
            public void mousePressed(MouseEvent e) {
                if (SwingUtilities.isRightMouseButton(e)) {
                    dragStartMouse = e.getPoint();
                    dragStartOffsetX = imageOffsetX;
                    dragStartOffsetY = imageOffsetY;
                    imageLabel.setCursor(Cursor.getPredefinedCursor(Cursor.MOVE_CURSOR));
                }
            }
            @Override
            public void mouseReleased(MouseEvent e) {
                if (SwingUtilities.isRightMouseButton(e)) {
                    if (dragStartMouse != null && imp != null
                            && (imageOffsetX != dragStartOffsetX || imageOffsetY != dragStartOffsetY)) {
                        events.emit(AnnotationEvents.Type.VIEW_CHANGED, "action", "pan");
                    }
                    dragStartMouse = null;
                    // Restore appropriate cursor based on switch mode
                    if (trackSwitchModeActive) {
                        imageLabel.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
                    } else {
                        imageLabel.setCursor(Cursor.getDefaultCursor());
                    }
                }
            }
            @Override
            public void mouseEntered(MouseEvent e) {
                // Set cursor based on Shift key state when entering the image area
                if (e.isShiftDown()) {
                    trackSwitchModeActive = true;
                    imageLabel.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
                }
            }
            @Override
            public void mouseExited(MouseEvent e) {
                hoverPoint = null;
                hoveredTrackId = null;  // Clear track selection highlight
                pixelValueLabel.setText("Pixel: N/A");
                imageLabel.repaint();
            }
        });

        imageLabel.addMouseMotionListener(new MouseMotionAdapter() {
            @Override
            public void mouseDragged(MouseEvent e) {
                if (SwingUtilities.isRightMouseButton(e) && dragStartMouse != null) {
                    // Simple offset update like ImageJ's scroll() method
                    imageOffsetX = dragStartOffsetX + (e.getX() - dragStartMouse.x);
                    imageOffsetY = dragStartOffsetY + (e.getY() - dragStartMouse.y);
                    // Keep hover preview stable under panning by recomputing hovered pixel
                    updateHoverPointFromScreen(e.getX(), e.getY());
                    imageLabel.repaint();
                }
            }
            
            @Override
            public void mouseMoved(MouseEvent e) {
                Point oldHoverPoint = hoverPoint;
                updateHoverPointFromScreen(e.getX(), e.getY());
                
                // Track switch mode: detect which track is under the cursor
                if (trackSwitchModeActive && hoverPoint != null) {
                    String oldHoveredTrack = hoveredTrackId;
                    hoveredTrackId = findTrackAtPoint(hoverPoint.x, hoverPoint.y);
                    
                    // Update status with hovered track info
                    if (hoveredTrackId != null) {
                        String completedNote = trackCompleted.getOrDefault(hoveredTrackId, false) ? " (completed)" : "";
                        setStatus("Click to switch: " + hoveredTrackId + completedNote);
                    } else {
                        setStatus("Track Switch Mode: Shift+click on a track point to switch to it");
                    }
                    
                    // Repaint if hovered track changed
                    if ((oldHoveredTrack == null) != (hoveredTrackId == null) ||
                        (oldHoveredTrack != null && !oldHoveredTrack.equals(hoveredTrackId))) {
                        imageLabel.repaint();
                        return;  // Already repainted
                    }
                }
                
                // Multi-select mode: detect which track is under the cursor for preview
                if (multiSelectModeActive && hoverPoint != null) {
                    String oldHoveredTrack = hoveredTrackId;
                    hoveredTrackId = findTrackAtPoint(hoverPoint.x, hoverPoint.y);
                    
                    // Update status with hovered track info and selection state
                    if (hoveredTrackId != null) {
                        boolean isSelected = trackSelected.getOrDefault(hoveredTrackId, false);
                        String action = isSelected ? "Deselect" : "Select";
                        String completedNote = trackCompleted.getOrDefault(hoveredTrackId, false) ? " (completed)" : "";
                        int selectedCount = (int) trackSelected.values().stream().filter(v -> v).count();
                        setStatus("Click to " + action.toLowerCase() + ": " + hoveredTrackId + completedNote + " (" + selectedCount + " selected)");
                    } else {
                        int selectedCount = (int) trackSelected.values().stream().filter(v -> v).count();
                        setStatus("Multi-Select Mode: Ctrl+click to toggle track selection (" + selectedCount + " selected)");
                    }
                    
                    // Repaint if hovered track changed
                    if ((oldHoveredTrack == null) != (hoveredTrackId == null) ||
                        (oldHoveredTrack != null && !oldHoveredTrack.equals(hoveredTrackId))) {
                        imageLabel.repaint();
                        return;  // Already repainted
                    }
                }
                
                // Normal hover feedback (track selected)
                // This avoids constant repaints during simple mouse movement
                if (selectedTrackId != null || trackSwitchModeActive || multiSelectModeActive) {
                    boolean needsRepaint = (oldHoverPoint == null) != (hoverPoint == null);
                    if (!needsRepaint && oldHoverPoint != null && hoverPoint != null) {
                        needsRepaint = oldHoverPoint.x != hoverPoint.x || oldHoverPoint.y != hoverPoint.y;
                    }
                    if (needsRepaint) {
                        imageLabel.repaint();
                    }
                }
            }
        });
        
        // Mouse Wheel - KEEPING ALL ORIGINAL
        imageLabel.addMouseWheelListener(e -> {
            if (currentImage == null) return;
            
            // Block frame navigation in trim mode (only allow zoom)
            if (trimModeActive) {
                if (e.isControlDown()) {
                    // Zoom is still allowed in trim mode
                    Point mousePos = e.getPoint();
                    if (e.getWheelRotation() < 0) {
                        zoomCenteredAt(mousePos, 1.25);
                    } else {
                        zoomCenteredAt(mousePos, 0.8);
                    }
                    updateZoomLabel();
                }
                // All other scroll actions blocked in preview/trim mode
                return;
            }

            if (e.isControlDown()) {
                // Zoom centered at mouse position
                Point mousePos = e.getPoint();
                if (e.getWheelRotation() < 0) {
                    zoomCenteredAt(mousePos, 1.25);
                } else {
                    zoomCenteredAt(mousePos, 0.8);
                }
                updateZoomLabel();
            } else if (e.isAltDown()) {
                if (e.getWheelRotation() < 0) {
                    changeSlice(FRAME_JUMP_AMOUNT, pageLabel);
                } else {
                    changeSlice(-FRAME_JUMP_AMOUNT, pageLabel);
                }
                imageLabel.requestFocusInWindow();
            } else {
                if (e.getWheelRotation() < 0) {
                    changeSlice(1, pageLabel);
                } else {
                    changeSlice(-1, pageLabel);
                }
            }
        });

        // Keyboard Shortcuts and Track Switch Mode (Shift key handling)
        KeyboardFocusManager.getCurrentKeyboardFocusManager().addKeyEventDispatcher(e -> {
            // Handle Shift key press/release for track switch mode visual feedback
            if (e.getKeyCode() == KeyEvent.VK_SHIFT) {
                if (e.getID() == KeyEvent.KEY_PRESSED && !trackSwitchModeActive) {
                    trackSwitchModeActive = true;
                    // Update cursor to indicate switch mode
                    if (imageLabel != null && dragStartMouse == null) {  // Don't change cursor during pan
                        imageLabel.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
                    }
                    // Update status bar
                    setStatus("Track Switch Mode: Shift+click on a track point to switch to it");
                    // Update hovered track if mouse is over a point
                    if (hoverPoint != null) {
                        hoveredTrackId = findTrackAtPoint(hoverPoint.x, hoverPoint.y);
                        imageLabel.repaint();
                    }
                } else if (e.getID() == KeyEvent.KEY_RELEASED) {
                    trackSwitchModeActive = false;
                    // Only clear hoveredTrackId if multi-select mode is also not active
                    if (!multiSelectModeActive) {
                        hoveredTrackId = null;
                    }
                    // Restore default cursor (unless Ctrl is still held)
                    if (imageLabel != null && dragStartMouse == null && !multiSelectModeActive) {
                        imageLabel.setCursor(Cursor.getDefaultCursor());
                    }
                    // Clear status
                    if (statusLabel != null && !multiSelectModeActive) {
                        setStatus("Ready");
                    }
                    imageLabel.repaint();
                }
                // Don't consume the event - allow other handlers to see Shift
            }
            
            // Handle Ctrl key press/release for multi-select mode visual feedback
            if (e.getKeyCode() == KeyEvent.VK_CONTROL) {
                if (e.getID() == KeyEvent.KEY_PRESSED && !multiSelectModeActive) {
                    multiSelectModeActive = true;
                    // Update cursor to indicate multi-select mode
                    if (imageLabel != null && dragStartMouse == null) {  // Don't change cursor during pan
                        imageLabel.setCursor(Cursor.getPredefinedCursor(Cursor.CROSSHAIR_CURSOR));
                    }
                    // Update status bar with selection count
                    int selectedCount = (int) trackSelected.values().stream().filter(v -> v).count();
                    setStatus("Multi-Select Mode: Ctrl+click to toggle track selection (" + selectedCount + " selected)");
                    // Update hovered track if mouse is over a point
                    if (hoverPoint != null) {
                        hoveredTrackId = findTrackAtPoint(hoverPoint.x, hoverPoint.y);
                        imageLabel.repaint();
                    }
                } else if (e.getID() == KeyEvent.KEY_RELEASED) {
                    multiSelectModeActive = false;
                    // Only clear hoveredTrackId if switch mode is also not active
                    if (!trackSwitchModeActive) {
                        hoveredTrackId = null;
                    }
                    // Restore default cursor (unless Shift is still held)
                    if (imageLabel != null && dragStartMouse == null && !trackSwitchModeActive) {
                        imageLabel.setCursor(Cursor.getDefaultCursor());
                    }
                    // Clear status
                    if (statusLabel != null && !trackSwitchModeActive) {
                        setStatus("Ready");
                    }
                    imageLabel.repaint();
                }
                // Don't consume the event - allow other handlers to see Ctrl
            }
            
            // Only process KEY_PRESSED for shortcuts
            if (e.getID() != KeyEvent.KEY_PRESSED) return false;
            
            // Handle ESC key to cancel trim mode
            if (e.getKeyCode() == KeyEvent.VK_ESCAPE && trimModeActive) {
                cancelTrimMode();
                return true;
            }
            
            if (e.isControlDown() && e.getKeyCode() == KeyEvent.VK_Z && !e.isShiftDown()) {
                undo();
                return true;
            }
            
            if ((e.isControlDown() && e.isShiftDown() && e.getKeyCode() == KeyEvent.VK_Z) ||
                (e.isControlDown() && e.getKeyCode() == KeyEvent.VK_Y)) {
                redo();
                return true;
            }

            if (e.isControlDown() && e.getKeyCode() == KeyEvent.VK_O) {
                openTiff(pageLabel);
                return true;
            }
            if (e.isControlDown() && e.getKeyCode() == KeyEvent.VK_S) {
                exportAnnotations();
                return true;
            }
            if (e.isControlDown() && e.getKeyCode() == KeyEvent.VK_I) {
                importAnnotations();
                return true;
            }
            
            // Ctrl+A: Select all tracks (do not steal from text fields)
            if (e.isControlDown() && e.getKeyCode() == KeyEvent.VK_A) {
                if (isEditingTextComponent()) {
                    return false;
                }
                selectAllTracks();
                return true;
            }

            if (isEditingTextComponent()) {
                return false;
            }

            if (e.getKeyCode() == KeyEvent.VK_SPACE) {
                togglePlayback();
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_LEFT) {
                changeSlice(e.isAltDown() ? -FRAME_JUMP_AMOUNT : -1, pageLabel);
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_RIGHT) {
                changeSlice(e.isAltDown() ? FRAME_JUMP_AMOUNT : 1, pageLabel);
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_HOME) {
                goToFrame(navigationMinSlice());
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_END) {
                goToFrame(navigationMaxSlice());
                return true;
            }
            if ((e.getKeyCode() == KeyEvent.VK_DELETE || e.getKeyCode() == KeyEvent.VK_BACK_SPACE)
                && e.isShiftDown()) {
                deleteSelectedTrack();
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_DELETE || e.getKeyCode() == KeyEvent.VK_BACK_SPACE) {
                deleteSelectedPoint();
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_OPEN_BRACKET) {
                jumpToAnchor(false);
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_CLOSE_BRACKET) {
                jumpToAnchor(true);
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_N) {
                jumpToReviewIssue(true);
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_P) {
                jumpToReviewIssue(false);
                return true;
            }
            if (e.getKeyCode() == KeyEvent.VK_G && !e.isControlDown() && !e.isAltDown() && !e.isMetaDown()) {
                jumpToAnchorTrackSuggestion();
                return true;
            }
            
            return false;
        });

        // Controls - Redesigned modern toolbar with grouped sections
        JPanel controlPanel = new JPanel() {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                // Subtle gradient background
                GradientPaint gradient = new GradientPaint(0, 0, new Color(35, 35, 40), 0, getHeight(), new Color(28, 28, 32));
                g2d.setPaint(gradient);
                g2d.fillRect(0, 0, getWidth(), getHeight());
                // Top highlight line
                g2d.setColor(new Color(60, 60, 65));
                g2d.drawLine(0, 0, getWidth(), 0);
                g2d.dispose();
            }
            
            @Override
            public Dimension getPreferredSize() {
                Dimension pref = super.getPreferredSize();
                return new Dimension(pref.width, 48);
            }
        };
        controlPanel.setLayout(new BoxLayout(controlPanel, BoxLayout.X_AXIS));
        controlPanel.setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));
        controlPanel.setOpaque(false);
        
        // Create styled buttons with new grouped style
        openButton = createToolbarButton("Open", "open", "Open video file (Ctrl+O)");
        exportVideoButton = createToolbarButton("Export", "export", "Export video with track overlays");
        JButton adjustButton = createToolbarButton("Brightness", "brightness", "Adjust brightness & contrast");
        importButton = createToolbarButton("Import", "import", "Import annotations from JSON");
        exportButton = createToolbarButton("Save", "export", "Save annotations to JSON");
        exportButton.setName("save");  // the tutorial points at it
        helpButton = createToolbarButton("?", null, "Help & keyboard shortcuts");
        helpButton.setFont(new Font("Segoe UI", Font.BOLD, 14));
        updateButton = createToolbarButton("Update", "update", "Check GitHub for software updates");
        
        // Frame navigation controls - compact text field
        gotoFrameField = createCompactTextField("1", 3);
        gotoFrameButton = createToolbarButton("Go", null, "Jump to frame");

        // Playback controls - compact text field
        fpsField = createCompactTextField("1", 2);
        playButton = createToolbarButton("", null, "Play/Pause (Space)");
        playButton.setIcon(Icons.of(Icons.Kind.PLAY, 14, null));
        playButton.setFont(new Font("Dialog", Font.BOLD, 14));
        // Wide enough for the play and pause icons
        Dimension playSize = new Dimension(60, 28);
        playButton.setMinimumSize(playSize);
        playButton.setPreferredSize(playSize);
        playButton.setMaximumSize(playSize);

        // Flow visualization
        flowVizToggle = createToolbarButton("Flow", "flow", "Toggle optical flow visualization");
        flowVizToggle.setEnabled(false);

        // === BUILD TOOLBAR WITH GROUPED SECTIONS ===
        
        // File operations group
        JPanel fileGroup = createToolbarGroup("FILE");
        fileGroup.add(openButton);
        fileGroup.add(Box.createHorizontalStrut(2));
        fileGroup.add(exportVideoButton);
        fileGroup.add(Box.createHorizontalStrut(2));
        fileGroup.add(adjustButton);
        controlPanel.add(fileGroup);
        controlPanel.add(Box.createHorizontalStrut(6));
        controlPanel.add(createToolbarDivider());
        controlPanel.add(Box.createHorizontalStrut(6));
        
        // Data I/O group
        JPanel dataGroup = createToolbarGroup("DATA");
        dataGroup.add(importButton);
        dataGroup.add(Box.createHorizontalStrut(2));
        dataGroup.add(exportButton);
        controlPanel.add(dataGroup);
        controlPanel.add(Box.createHorizontalStrut(6));
        controlPanel.add(createToolbarDivider());
        controlPanel.add(Box.createHorizontalStrut(6));
        
        // Navigation group
        JPanel navGroup = createToolbarGroup("FRAME");
        navGroup.add(gotoFrameField);
        navGroup.add(Box.createHorizontalStrut(2));
        navGroup.add(gotoFrameButton);
        controlPanel.add(navGroup);
        controlPanel.add(Box.createHorizontalStrut(6));
        controlPanel.add(createToolbarDivider());
        controlPanel.add(Box.createHorizontalStrut(6));
        
        // Playback group
        JPanel playGroup = createToolbarGroup("PLAY");
        JLabel fpsLabel = new JLabel("FPS");
        fpsLabel.setFont(new Font("Segoe UI", Font.PLAIN, 9));
        fpsLabel.setForeground(TEXT_SECONDARY);
        playGroup.add(fpsLabel);
        playGroup.add(Box.createHorizontalStrut(2));
        playGroup.add(fpsField);
        playGroup.add(Box.createHorizontalStrut(3));
        playGroup.add(playButton);
        controlPanel.add(playGroup);
        controlPanel.add(Box.createHorizontalStrut(6));
        controlPanel.add(createToolbarDivider());
        controlPanel.add(Box.createHorizontalStrut(6));
        
        // Analysis group
        JPanel analysisGroup = createToolbarGroup("ANALYSIS");
        analysisGroup.add(flowVizToggle);
        
        controlPanel.add(analysisGroup);
        
        // Spacer to push help to the right
        controlPanel.add(Box.createHorizontalGlue());
        
        // Update + Help (right-aligned)
        controlPanel.add(updateButton);
        controlPanel.add(Box.createHorizontalStrut(4));
        controlPanel.add(helpButton);
        controlPanel.add(Box.createHorizontalStrut(4));
        
        // Status indicator (compact, right-aligned)
        statusLabel = new JLabel("● Ready");
        statusLabel.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        statusLabel.setForeground(ACCENT_GREEN);
        statusLabel.setBorder(BorderFactory.createEmptyBorder(0, 8, 0, 4));
        controlPanel.add(statusLabel);
        
        // Wrap control panel in a scroll pane for horizontal scrolling when window is narrow
        JScrollPane controlScrollPane = new JScrollPane(controlPanel);
        controlScrollPane.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_AS_NEEDED);
        controlScrollPane.setVerticalScrollBarPolicy(JScrollPane.VERTICAL_SCROLLBAR_NEVER);
        controlScrollPane.setBorder(null);
        controlScrollPane.setBackground(PANEL_DARK);
        controlScrollPane.getViewport().setBackground(PANEL_DARK);
        controlScrollPane.setPreferredSize(new Dimension(100, 50));
        controlScrollPane.setMinimumSize(new Dimension(100, 50));
        styleScrollPane(controlScrollPane);
        
        JPanel bottomPanel = new JPanel(new BorderLayout());
        bottomPanel.setBackground(PRIMARY_DARK);
        bottomPanel.add(controlScrollPane, BorderLayout.CENTER);
        frame.add(bottomPanel, BorderLayout.SOUTH);

        rowHeight = openButton.getPreferredSize().height;

        // Listeners
        openButton.addActionListener(e -> openTiff(pageLabel));
        exportVideoButton.addActionListener(e -> showExportVideoDialog());
        adjustButton.addActionListener(e -> adjustBrightness());
        importButton.addActionListener(e -> importAnnotations());
        exportButton.addActionListener(e -> exportAnnotations());
        helpButton.addActionListener(e -> showInstructions());
        updateButton.addActionListener(e -> startSoftwareUpdate());
        
        flowVizToggle.addActionListener(e -> toggleFlowVisualization(flowVizToggle));
        
        gotoFrameButton.addActionListener(e -> {
            // Block frame navigation during trim mode
            if (trimModeActive) {
                setStatus("Complete or cancel trim mode before navigating to a different frame");
                return;
            }
            
            try {
                int frameNum = Integer.parseInt(gotoFrameField.getText().trim());
                if (frameNum < 1 || frameNum > totalSlices) {
                    JOptionPane.showMessageDialog(frame, "Frame number should be between 1 and " + totalSlices,
                        "Invalid Frame Number", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                if (!offerPreviewForOutOfClipFrame(frameNum)) {
                    return;
                }
                navigateVia("goto");
                currentSlice = clampNavigationSlice(frameNum);
                loadSliceImage();
                refreshAnnotationList();
                updateFrameStatus();
                frameSlider.setValue(currentSlice); // Update slider position
            } catch (NumberFormatException ex) {
                JOptionPane.showMessageDialog(frame, "Invalid frame number", "Error", JOptionPane.ERROR_MESSAGE);
            }
        });

        playButton.addActionListener(e -> {
            // Block playback during trim mode
            if (trimModeActive) {
                setStatus("Complete or cancel trim mode before playing video");
                return;
            }
            
            int max_fps = 50;
            try {
                int fps = Integer.parseInt(fpsField.getText().trim());
                if (fps < 1 || fps > max_fps) {
                    JOptionPane.showMessageDialog(frame, "FPS value should be between 1 and " + max_fps,
                        "Invalid FPS", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                
                int delay = 1000 / fps;

                if (!playing) {
                    if (playTimer != null && playTimer.isRunning()) {
                        playTimer.stop();
                    }

                    playTimer = new Timer(delay, new ActionListener() {
                        private int slice = currentSlice;

                        @Override
                        public void actionPerformed(ActionEvent evt) {
                            int playEnd = navigationMaxSlice();
                            if (slice >= playEnd) {
                                ((Timer) evt.getSource()).stop();
                                setPlaying(false);
                                events.emit(AnnotationEvents.Type.PLAYBACK, "state", "ended");
                                return;
                            }
                            slice++;
                            navigateVia("playback");
                            currentSlice = clampNavigationSlice(slice);
                            loadSliceImage();
                            if (followTrackDuringPlayback && selectedTrackId != null) {
                                focusOnTrack(selectedTrackId);
                            }
                            refreshAnnotationList();
                            updateFrameStatus();
                            frameSlider.setValue(currentSlice); // Update slider during playback
                        }
                    });
                    playTimer.start();
                    setPlaying(true);
                    events.emit(AnnotationEvents.Type.PLAYBACK, "state", "started", "fps", fps);
                } else { 
                    if (playTimer != null && playTimer.isRunning()) {
                        playTimer.stop();
                    }
                    setPlaying(false);
                    events.emit(AnnotationEvents.Type.PLAYBACK, "state", "stopped");
                }
            } catch (NumberFormatException ex) {
                JOptionPane.showMessageDialog(frame, "Invalid FPS value", "Error", JOptionPane.ERROR_MESSAGE);
            }
        });

        // Add window listener for exit prompt
        frame.addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosing(WindowEvent e) {
                exitApplication();
            }
        });
        // macOS: Cmd+Q and the app menu's Quit skip windowClosing; route them through
        // the same save prompt and engine shutdown.
        if (Desktop.isDesktopSupported() && Desktop.getDesktop().isSupported(Desktop.Action.APP_QUIT_HANDLER)) {
            Desktop.getDesktop().setQuitHandler((event, response) -> {
                if (!exitApplication()) {
                    response.cancelQuit();
                }
            });
        }
        // Closing the terminal or console RIPPLE runs in ends the JVM without either
        // path; stop the engine then too so it does not keep gigabytes of flow in RAM.
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            if (!engineStoppedForExit) {
                try {
                    requestServer(new JSONObject().put("command", "stop"), false, 3_000);
                } catch (Exception ignored) {
                    // Not running, or already gone.
                }
            }
        }, "ripple-stop-engine"));

        // Pack the frame first to get the preferred size of all components
        frame.pack();
        
        // Set minimum and default size
        // Minimum calculated from: collapsed panels (40+40) + center min (400) + dividers (16) + margin
        frame.setMinimumSize(new Dimension(600, 400));
        frame.setSize(1600, 800);
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
        
        // Set split pane divider locations after frame is visible (proportional doesn't work before sizing)
        SwingUtilities.invokeLater(() -> {
            if (leftSplitPane != null) {
                leftSplitPane.setDividerLocation(configPanelWidth);
            }
            if (rightSplitPane != null) {
                // Set right split pane to show annotation panel at its configured width
                int rightPanelLocation = rightSplitPane.getWidth() - annotationPanelWidth - rightSplitPane.getDividerSize();
                if (rightPanelLocation > 0) {
                    rightSplitPane.setDividerLocation(rightPanelLocation);
                }
            }
        });
        
        // Check server status on startup and prompt for restart if needed
        startAutosaveTimer();
        updateWindowTitle();

        installActivityHooks();

        SwingUtilities.invokeLater(() -> {
            // Starting the engine shows a modal progress dialog and returns when the
            // engine is up (or has failed and said so).
            checkServerOnStartup();
            // First launch: offer the interactive tutorial once RIPPLE is ready to use.
            SwingUtilities.invokeLater(this::maybeOfferTutorial);
        });

        SwingUtilities.invokeLater(() -> {
            if (currentImage != null) {
                fitImageToPanel(scrollPane);
            }
        });
    }

    // KEEPING ALL ORIGINAL HELPER METHODS
    private void fitImageToPanel(JScrollPane scrollPane) {
        if (currentImage == null) return;
        
        Dimension viewSize = scrollPane.getViewport().getExtentSize();
        double scaleX = (double) viewSize.width / currentImage.getWidth();
        double scaleY = (double) viewSize.height / currentImage.getHeight();
        zoomFactor = Math.min(scaleX, scaleY);
        zoomFactor = Math.max(MIN_ZOOM, Math.min(zoomFactor, MAX_ZOOM));
        
        centerImage();
        updateZoomLabel();
        imageLabel.repaint();
    }
    
    private void centerImage() {
        if (currentImage == null || imageLabel.getParent() == null) return;
        
        // Get the visible area size
        JScrollPane scrollPane = (JScrollPane) imageLabel.getParent().getParent();
        Dimension viewSize = scrollPane.getViewport().getExtentSize();
        
        // Calculate offset to center the image
        double imageWidth = currentImage.getWidth() * zoomFactor;
        double imageHeight = currentImage.getHeight() * zoomFactor;
        
        imageOffsetX = (viewSize.width - imageWidth) / 2.0;
        imageOffsetY = (viewSize.height - imageHeight) / 2.0;
    }

    /** Installed copy: is there a newer release? Offers the download page if so. */
    private void checkForNewRelease() {
        if (updateButton != null) {
            updateButton.setEnabled(false);
        }
        setStatus("Checking for a new version...");
        new SwingWorker<ReleaseChecker.Release, Void>() {
            @Override
            protected ReleaseChecker.Release doInBackground() throws Exception {
                return ReleaseChecker.latest();
            }

            @Override
            protected void done() {
                if (updateButton != null) {
                    updateButton.setEnabled(true);
                }
                String current = ReleaseChecker.currentVersion();
                ReleaseChecker.Release latest;
                try {
                    latest = get();
                } catch (Exception e) {
                    setStatus("Could not check for updates");
                    JOptionPane.showMessageDialog(frame, "Could not reach GitHub to check for a new version.\n\n"
                        + "Downloads: " + ReleaseChecker.DOWNLOAD_PAGE, "Update", JOptionPane.WARNING_MESSAGE);
                    return;
                }
                if (latest == null || ReleaseChecker.compare(latest.version, current) <= 0) {
                    setStatus("RIPPLE is up to date");
                    JOptionPane.showMessageDialog(frame, "You have the newest version of RIPPLE (" + current + ").",
                        "Update", JOptionPane.INFORMATION_MESSAGE);
                    return;
                }
                setStatus("RIPPLE " + latest.version + " is available");
                Object[] options = {"Open the download page", "Later"};
                int choice = JOptionPane.showOptionDialog(frame, "<html><body style='width:380px'>RIPPLE "
                        + escapeHtml(latest.version) + " is available (you have " + escapeHtml(current) + ").<br><br>"
                        + "Download the installer and run it: it replaces this version and keeps your settings, "
                        + "tracks and activity logs.</body></html>", "Update",
                    JOptionPane.DEFAULT_OPTION, JOptionPane.INFORMATION_MESSAGE, null, options, options[0]);
                if (choice == 0) {
                    try {
                        Desktop.getDesktop().browse(java.net.URI.create(ReleaseChecker.DOWNLOAD_PAGE));
                    } catch (Exception e) {
                        JTextField link = new JTextField(ReleaseChecker.DOWNLOAD_PAGE, 40);
                        link.setEditable(false);
                        JOptionPane.showMessageDialog(frame, link, "Download page", JOptionPane.INFORMATION_MESSAGE);
                    }
                }
            }
        }.execute();
    }

    private boolean playing;

    /** Shows the pause icon while the video plays, the play icon otherwise. */
    private void setPlaying(boolean nowPlaying) {
        playing = nowPlaying;
        playButton.setIcon(Icons.of(nowPlaying ? Icons.Kind.PAUSE : Icons.Kind.PLAY, 14, null));
    }

    private void startSoftwareUpdate() {
        if (isInstalledApp()) {
            checkForNewRelease();
            return;
        }
        if (!confirmDiscardOrSave("updating RIPPLE")) {
            return;
        }
        if (updateButton != null) {
            updateButton.setEnabled(false);
        }
        setStatus("Checking for updates...");
        SoftwareUpdater.checkForUpdates(frame, () -> {
            for (String trackId : trackAnnotations.keySet()) {
                pauseTrackTimer(trackId);
            }
            cleanupTempVideoFile();
            promptServerShutdownOnExit();
            if (frame != null) {
                frame.dispose();
            }
        }, () -> {
            if (updateButton != null) {
                updateButton.setEnabled(true);
            }
            setStatus("Ready");
        });
    }

    private static final String GITHUB_PAGE_URL = "https://github.com/Le0nZim/ripple";
    private static final String GITHUB_ISSUES_URL = "https://github.com/Le0nZim/ripple/issues";

    private void showInstructions() {
        showInstructions(null);
    }

    /**
     * Help window: side tabs with formatted pages, a search box that counts
     * matches per tab and highlights them, and links to GitHub.
     *
     * @param initialTab tab to open, or null for the first one
     */
    private void showInstructions(String initialTab) {
        events.emit(AnnotationEvents.Type.HELP_OPENED, "topic", initialTab);
        Map<String, String> helpContent = HelpContentLoader.loadAllHelpContent();

        JDialog helpDialog = new JDialog(frame, "RIPPLE Help", true);
        helpDialog.setDefaultCloseOperation(JDialog.DISPOSE_ON_CLOSE);
        helpDialog.getContentPane().setBackground(PRIMARY_DARK);

        JPanel mainPanel = new JPanel(new BorderLayout());
        mainPanel.setBackground(PRIMARY_DARK);

        // Header: title, search, mode badge
        JPanel headerPanel = new JPanel(new BorderLayout(16, 0));
        headerPanel.setBackground(SECONDARY_DARK);
        headerPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createMatteBorder(0, 0, 1, 0, BORDER_DARK),
            BorderFactory.createEmptyBorder(12, 20, 12, 20)));

        JLabel titleLabel = new JLabel("RIPPLE Help");
        titleLabel.setFont(new Font("Segoe UI", Font.BOLD, 18));
        titleLabel.setForeground(TEXT_PRIMARY);

        JTextField searchField = new JTextField();
        searchField.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        searchField.setBackground(PANEL_DARK);
        searchField.setForeground(TEXT_PRIMARY);
        searchField.setCaretColor(TEXT_PRIMARY);
        searchField.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(5, 8, 5, 8)));
        searchField.setToolTipText("Search all help pages (Enter: next match)");
        JLabel searchHint = new JLabel("Search:");
        searchHint.setForeground(TEXT_SECONDARY);
        searchHint.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        JLabel searchStatus = new JLabel(" ");
        searchStatus.setForeground(TEXT_SECONDARY);
        searchStatus.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        JPanel searchPanel = new JPanel(new BorderLayout(8, 0));
        searchPanel.setOpaque(false);
        searchPanel.add(searchHint, BorderLayout.WEST);
        searchPanel.add(searchField, BorderLayout.CENTER);
        searchPanel.add(searchStatus, BorderLayout.EAST);

        headerPanel.add(titleLabel, BorderLayout.WEST);
        headerPanel.add(searchPanel, BorderLayout.CENTER);
        mainPanel.add(headerPanel, BorderLayout.NORTH);

        // Side tabs + pages
        JPanel tabListPanel = new JPanel();
        tabListPanel.setLayout(new BoxLayout(tabListPanel, BoxLayout.Y_AXIS));
        tabListPanel.setBackground(SECONDARY_DARK);
        tabListPanel.setBorder(BorderFactory.createEmptyBorder(8, 0, 8, 0));

        CardLayout cardLayout = new CardLayout();
        JPanel cardPanel = new JPanel(cardLayout);
        cardPanel.setBackground(PANEL_DARK);

        Map<String, JToggleButton> tabButtons = new LinkedHashMap<>();
        Map<String, JEditorPane> pages = new LinkedHashMap<>();
        String[] currentTab = {null};
        ButtonGroup tabGroup = new ButtonGroup();
        String css = helpStyleSheet();

        Runnable restyleTabs = () -> {
            for (JToggleButton btn : tabButtons.values()) {
                btn.setForeground(btn.isSelected() ? Color.WHITE : TEXT_SECONDARY);
                btn.setBackground(btn.isSelected() ? ACCENT_BLUE : SECONDARY_DARK);
                btn.setContentAreaFilled(btn.isSelected());
            }
        };

        for (Map.Entry<String, String> entry : helpContent.entrySet()) {
            String tabName = entry.getKey();
            JToggleButton tabButton = new JToggleButton(tabName);
            tabButton.setFont(new Font("Segoe UI", Font.PLAIN, 13));
            tabButton.setForeground(TEXT_SECONDARY);
            tabButton.setBackground(SECONDARY_DARK);
            tabButton.setBorder(BorderFactory.createEmptyBorder(10, 16, 10, 16));
            tabButton.setFocusPainted(false);
            tabButton.setBorderPainted(false);
            tabButton.setContentAreaFilled(false);
            tabButton.setHorizontalAlignment(SwingConstants.LEFT);
            tabButton.setMaximumSize(new Dimension(Integer.MAX_VALUE, 40));
            tabButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
            tabButton.addMouseListener(new MouseAdapter() {
                @Override
                public void mouseEntered(MouseEvent e) {
                    if (!tabButton.isSelected()) {
                        tabButton.setBackground(PANEL_DARK);
                        tabButton.setContentAreaFilled(true);
                    }
                }

                @Override
                public void mouseExited(MouseEvent e) {
                    if (!tabButton.isSelected()) {
                        tabButton.setContentAreaFilled(false);
                    }
                }
            });
            tabButton.addActionListener(e -> {
                currentTab[0] = tabName;
                restyleTabs.run();
                cardLayout.show(cardPanel, tabName);
                highlightHelpMatches(pages.get(tabName), searchField.getText(), true);
            });
            tabGroup.add(tabButton);
            tabListPanel.add(tabButton);
            tabButtons.put(tabName, tabButton);

            JEditorPane page = createHelpPage(entry.getValue(), css);
            pages.put(tabName, page);
            JScrollPane scroll = new JScrollPane(page);
            scroll.setBorder(null);
            scroll.getViewport().setBackground(PANEL_DARK);
            scroll.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
            scroll.getVerticalScrollBar().setUnitIncrement(16);
            styleScrollPane(scroll);
            cardPanel.add(scroll, tabName);
        }

        // Search: count matches per tab, jump to the first tab with matches, highlight them
        Runnable runSearch = () -> {
            String query = searchField.getText();
            int total = 0;
            String firstHit = null;
            for (Map.Entry<String, String> entry : helpContent.entrySet()) {
                int n = HelpContentLoader.countMatches(entry.getValue(), query);
                total += n;
                JToggleButton btn = tabButtons.get(entry.getKey());
                btn.setText(n > 0 ? entry.getKey() + "  (" + n + ")" : entry.getKey());
                btn.setEnabled(query.isBlank() || n > 0);
                if (n > 0 && firstHit == null) {
                    firstHit = entry.getKey();
                }
            }
            if (query.isBlank()) {
                searchStatus.setText(" ");
            } else {
                searchStatus.setText(total == 0 ? "No matches" : total + (total == 1 ? " match" : " matches"));
            }
            String show = currentTab[0];
            if (!query.isBlank() && firstHit != null
                    && HelpContentLoader.countMatches(helpContent.get(show), query) == 0) {
                show = firstHit;
            }
            if (show != null && !show.equals(currentTab[0])) {
                tabButtons.get(show).setSelected(true);
                currentTab[0] = show;
                restyleTabs.run();
                cardLayout.show(cardPanel, show);
            }
            if (currentTab[0] != null) {
                highlightHelpMatches(pages.get(currentTab[0]), query, true);
            }
        };
        searchField.getDocument().addDocumentListener(new javax.swing.event.DocumentListener() {
            @Override public void insertUpdate(javax.swing.event.DocumentEvent e) { runSearch.run(); }
            @Override public void removeUpdate(javax.swing.event.DocumentEvent e) { runSearch.run(); }
            @Override public void changedUpdate(javax.swing.event.DocumentEvent e) { runSearch.run(); }
        });
        // Enter: next match on this page, then the next tab with matches
        searchField.addActionListener(e -> {
            String query = searchField.getText();
            if (query.isBlank() || currentTab[0] == null) {
                return;
            }
            if (!scrollToNextHelpMatch(pages.get(currentTab[0]), query)) {
                List<String> names = new ArrayList<>(tabButtons.keySet());
                int start = names.indexOf(currentTab[0]);
                for (int i = 1; i <= names.size(); i++) {
                    String next = names.get((start + i) % names.size());
                    if (HelpContentLoader.countMatches(helpContent.get(next), query) > 0) {
                        tabButtons.get(next).setSelected(true);
                        currentTab[0] = next;
                        restyleTabs.run();
                        cardLayout.show(cardPanel, next);
                        highlightHelpMatches(pages.get(next), query, true);
                        break;
                    }
                }
            }
        });

        JScrollPane tabListScroll = new JScrollPane(tabListPanel);
        tabListScroll.setBorder(null);
        tabListScroll.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
        tabListScroll.getViewport().setBackground(SECONDARY_DARK);
        tabListScroll.setPreferredSize(new Dimension(210, 0));
        styleScrollPane(tabListScroll);

        JSplitPane contentPane = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT, tabListScroll, cardPanel);
        contentPane.setBorder(null);
        styleSplitPane(contentPane);
        contentPane.setDividerSize(4);
        contentPane.setDividerLocation(210);
        mainPanel.add(contentPane, BorderLayout.CENTER);

        // Footer: version, links, close hint
        JPanel footerPanel = new JPanel(new BorderLayout());
        footerPanel.setBackground(SECONDARY_DARK);
        footerPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createMatteBorder(1, 0, 0, 0, BORDER_DARK),
            BorderFactory.createEmptyBorder(6, 16, 6, 16)));
        JLabel versionLabel = new JLabel(helpVersionText() + "   •   Esc closes this window");
        versionLabel.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        versionLabel.setForeground(TEXT_SECONDARY);
        JPanel links = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        links.setOpaque(false);
        links.add(createHelpLinkButton("RIPPLE on GitHub", GITHUB_PAGE_URL));
        links.add(createHelpLinkButton("Report a problem", GITHUB_ISSUES_URL));
        footerPanel.add(versionLabel, BorderLayout.WEST);
        footerPanel.add(links, BorderLayout.EAST);
        mainPanel.add(footerPanel, BorderLayout.SOUTH);

        helpDialog.getRootPane().registerKeyboardAction(
            e -> helpDialog.dispose(),
            KeyStroke.getKeyStroke(KeyEvent.VK_ESCAPE, 0),
            JComponent.WHEN_IN_FOCUSED_WINDOW);
        helpDialog.getRootPane().registerKeyboardAction(
            e -> searchField.requestFocusInWindow(),
            KeyStroke.getKeyStroke(KeyEvent.VK_F, Toolkit.getDefaultToolkit().getMenuShortcutKeyMaskEx()),
            JComponent.WHEN_IN_FOCUSED_WINDOW);

        String first = (initialTab != null && tabButtons.containsKey(initialTab))
            ? initialTab : tabButtons.keySet().iterator().next();
        tabButtons.get(first).setSelected(true);
        currentTab[0] = first;
        restyleTabs.run();
        cardLayout.show(cardPanel, first);

        helpDialog.add(mainPanel);
        helpDialog.setSize(980, 700);
        helpDialog.setLocationRelativeTo(frame);
        helpDialog.setVisible(true);
    }

    private static String toCssColor(Color c) {
        return String.format("#%02x%02x%02x", c.getRed(), c.getGreen(), c.getBlue());
    }

    /** CSS for help pages, from the current (light or dark) theme colors. */
    private String helpStyleSheet() {
        boolean dark = (PANEL_DARK.getRed() + PANEL_DARK.getGreen() + PANEL_DARK.getBlue()) < 384;
        String text = toCssColor(TEXT_PRIMARY);
        String muted = toCssColor(TEXT_SECONDARY);
        String accent = toCssColor(ACCENT_BLUE);
        String codeBg = toCssColor(dark ? PRIMARY_DARK : new Color(238, 240, 244));
        String keyColor = dark ? "#f2c46d" : "#8a5a00";
        String tipBg = dark ? "#1e3a2b" : "#e3f4e8";
        String noteBg = dark ? "#3a321e" : "#fbf1d9";
        return "body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 13pt; "
            + "color: " + text + "; margin: 18px 26px 26px 26px; }"
            + "h1 { font-size: 19pt; color: " + text + "; margin-top: 0; margin-bottom: 8px; }"
            + "h2 { font-size: 11pt; color: " + accent + "; margin-top: 18px; margin-bottom: 4px; }"
            + "p { margin-top: 4px; margin-bottom: 8px; }"
            + "ul, ol { margin-top: 2px; margin-bottom: 8px; margin-left: 22px; }"
            + "li { margin-bottom: 4px; }"
            + "table { margin-top: 2px; margin-bottom: 8px; }"
            + "td { padding: 3px 14px 3px 0px; vertical-align: top; }"
            + "td.key { color: " + keyColor + "; font-family: Monospaced; white-space: nowrap; }"
            + "pre { font-family: Monospaced; font-size: 11pt; color: " + muted + "; background-color: " + codeBg + "; "
            + "padding: 6px 10px 6px 10px; margin-top: 4px; margin-bottom: 8px; }"
            + "div.tip { background-color: " + tipBg + "; padding: 8px 12px 8px 12px; margin-top: 6px; margin-bottom: 10px; }"
            + "div.note { background-color: " + noteBg + "; padding: 8px 12px 8px 12px; margin-top: 6px; margin-bottom: 10px; }";
    }

    private JEditorPane createHelpPage(String pageText, String css) {
        JEditorPane page = new JEditorPane();
        page.setEditable(false);
        javax.swing.text.html.HTMLEditorKit kit = new javax.swing.text.html.HTMLEditorKit();
        javax.swing.text.html.StyleSheet styles = new javax.swing.text.html.StyleSheet();
        styles.addRule(css);
        kit.setStyleSheet(styles);
        page.setEditorKit(kit);
        page.setText("<html><body>" + HelpContentLoader.toHtmlBody(pageText) + "</body></html>");
        page.setBackground(PANEL_DARK);
        page.setSelectionColor(ACCENT_BLUE);
        page.setSelectedTextColor(Color.WHITE);
        page.setBorder(null);
        page.setCaretPosition(0);
        return page;
    }

    /** Highlight every match of {@code query} in a help page; optionally scroll to the first. */
    private void highlightHelpMatches(JEditorPane page, String query, boolean scrollToFirst) {
        if (page == null) {
            return;
        }
        javax.swing.text.Highlighter highlighter = page.getHighlighter();
        highlighter.removeAllHighlights();
        page.putClientProperty("help.lastMatch", -1);
        if (query == null || query.isBlank()) {
            page.setCaretPosition(0);
            return;
        }
        javax.swing.text.Highlighter.HighlightPainter painter =
            new javax.swing.text.DefaultHighlighter.DefaultHighlightPainter(new Color(251, 188, 4, 150));
        try {
            String content = page.getDocument().getText(0, page.getDocument().getLength()).toLowerCase(Locale.ROOT);
            String needle = query.trim().toLowerCase(Locale.ROOT);
            int first = -1;
            for (int i = content.indexOf(needle); i >= 0; i = content.indexOf(needle, i + needle.length())) {
                highlighter.addHighlight(i, i + needle.length(), painter);
                if (first < 0) {
                    first = i;
                }
            }
            if (scrollToFirst && first >= 0) {
                page.putClientProperty("help.lastMatch", first);
                scrollHelpPageTo(page, first);
            }
        } catch (javax.swing.text.BadLocationException ignored) {
            // nothing to highlight
        }
    }

    /** Scroll to the next match after the last one shown; false if there is none. */
    private boolean scrollToNextHelpMatch(JEditorPane page, String query) {
        try {
            String content = page.getDocument().getText(0, page.getDocument().getLength()).toLowerCase(Locale.ROOT);
            String needle = query.trim().toLowerCase(Locale.ROOT);
            Object last = page.getClientProperty("help.lastMatch");
            int from = (last instanceof Integer && (Integer) last >= 0) ? (Integer) last + needle.length() : 0;
            int next = content.indexOf(needle, from);
            if (next < 0) {
                return false;
            }
            page.putClientProperty("help.lastMatch", next);
            scrollHelpPageTo(page, next);
            return true;
        } catch (javax.swing.text.BadLocationException e) {
            return false;
        }
    }

    private void scrollHelpPageTo(JEditorPane page, int offset) {
        SwingUtilities.invokeLater(() -> {
            try {
                java.awt.geom.Rectangle2D r = page.modelToView2D(offset);
                if (r != null) {
                    Rectangle box = r.getBounds();
                    box.y = Math.max(0, box.y - 60);
                    box.height += 120;
                    page.scrollRectToVisible(box);
                }
            } catch (javax.swing.text.BadLocationException ignored) {
                // offset no longer valid
            }
        });
    }

    private JButton createHelpLinkButton(String label, String url) {
        JButton button = new JButton(label);
        button.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        button.setForeground(ACCENT_BLUE);
        button.setContentAreaFilled(false);
        button.setBorderPainted(false);
        button.setFocusPainted(false);
        button.setCursor(new Cursor(Cursor.HAND_CURSOR));
        button.setToolTipText(url);
        button.addActionListener(e -> openInBrowser(url));
        return button;
    }

    /** Open a web page; if no browser is available, copy the address and say so. */
    private void openInBrowser(String url) {
        try {
            if (Desktop.isDesktopSupported() && Desktop.getDesktop().isSupported(Desktop.Action.BROWSE)) {
                Desktop.getDesktop().browse(new java.net.URI(url));
                return;
            }
        } catch (Exception ignored) {
            // fall through to the clipboard
        }
        try {
            Toolkit.getDefaultToolkit().getSystemClipboard()
                .setContents(new java.awt.datatransfer.StringSelection(url), null);
            JOptionPane.showMessageDialog(frame, "Could not open a browser. The address was copied:\n" + url,
                "Open link", JOptionPane.INFORMATION_MESSAGE);
        } catch (Exception e) {
            JOptionPane.showMessageDialog(frame, "Open this address in your browser:\n" + url,
                "Open link", JOptionPane.INFORMATION_MESSAGE);
        }
    }

    /** "RIPPLE version abc1234 (2026-11-30)" when known, else "RIPPLE". */
    private String helpVersionText() {
        if (isInstalledApp()) {
            return "RIPPLE " + ReleaseChecker.currentVersion();
        }
        try {
            java.nio.file.Path root = SoftwareUpdater.resolveRepoRoot().toPath();
            String sha = SourceArchiveUpdater.readInstalledVersion(root);
            if (!sha.isEmpty()) {
                return "RIPPLE version " + SoftwareUpdater.abbrev(sha);
            }
        } catch (Exception ignored) {
            // version unknown
        }
        return "RIPPLE";
    }

    /**
     * Find all cached optical flow files for the current video and method.
     * Returns a list of files sorted by modification time (newest first).
     */
    private java.util.List<File> findCachedFlowFiles(String videoPath, String method) {
        java.util.List<File> result = new java.util.ArrayList<>();
        if (videoPath == null) return result;
        
        String outputDir = getOutputDirectory();
        String videoName = new File(videoPath).getName();
        String baseName = videoName.replaceFirst("\\.[^.]+$", "");
        
        File dir = new File(outputDir);
        if (!dir.exists() || !dir.isDirectory()) {
            return result;
        }
        
        String prefix = baseName + "_" + method;
        String suffix = "_optical_flow.npz";
        // "video_dis" is also how DIS Ultrafast files ("video_dis_fast_...") start.
        String ultrafastPrefix = baseName + "_dis_fast";
        
        File[] matchingFiles = dir.listFiles((d, name) -> 
            name.startsWith(prefix) && name.endsWith(suffix)
                && ("dis_fast".equals(method) || !name.startsWith(ultrafastPrefix)));
        
        if (matchingFiles != null) {
            result = new java.util.ArrayList<>(java.util.Arrays.asList(matchingFiles));
            VideoBatchPlan.ClipRange clip = batchCoordinator.isWork() ? batchCoordinator.workingRange() : null;
            if (clip != null) {
                result.removeIf(file -> !VideoBatchPlan.flowFileMatchesClip(file.getName(), clip));
            } else if (batchCoordinator.isEnabled()) {
                result.removeIf(file -> file.getName().matches(".*_f\\d+-\\d+_.*"));
            }
            // Sort by modification time, newest first
            result.sort((a, b) -> Long.compare(b.lastModified(), a.lastModified()));
        }
        
        return result;
    }
    
    /**
     * Extract resolution (WxH) from a flow filename if present.
     * Flow files may have resolution suffix like "_512x384_" when video was compressed.
     * @return int[] {width, height} or null if no resolution suffix found
     */
    private int[] extractResolutionFromFlowFile(File flowFile) {
        String filename = flowFile.getName();
        // Pattern: _WxH_ where W and H are integers (e.g., _512x384_)
        java.util.regex.Pattern pattern = java.util.regex.Pattern.compile("_(\\d+)x(\\d+)_");
        java.util.regex.Matcher matcher = pattern.matcher(filename);
        if (matcher.find()) {
            try {
                int width = Integer.parseInt(matcher.group(1));
                int height = Integer.parseInt(matcher.group(2));
                return new int[] { width, height };
            } catch (NumberFormatException e) {
                return null;
            }
        }
        return null; // No resolution suffix = original resolution
    }
    
    /**
     * Check if a flow file's resolution matches the current working resolution.
     * This is CRITICAL to prevent using flow data computed at a different resolution.
     * 
     * @param flowFile The cached flow file
     * @return true if resolution matches or is compatible, false otherwise
     */
    private boolean flowFileMatchesWorkingResolution(File flowFile) {
        if (imp == null) return false;
        
        int workingWidth = imp.getWidth();
        int workingHeight = imp.getHeight();
        
        int[] flowResolution = extractResolutionFromFlowFile(flowFile);
        
        if (flowResolution == null) {
            // No resolution in filename = legacy file from before resolution tagging
            // For safety, only use if we're at original/uncompressed resolution
            // AND check the filename doesn't suggest it's for a compressed video
            if (scaleFactorX == 1.0 && scaleFactorY == 1.0) {
                // We're at original resolution, file has no resolution tag = likely compatible
                return true;
            } else {
                // We're working with a compressed video but file has no resolution tag
                // This is unsafe - the file was likely computed at a different resolution
                System.out.println("[FlowFilter] Rejecting '" + flowFile.getName() + 
                    "' - no resolution tag, but working at compressed resolution " + 
                    workingWidth + "x" + workingHeight);
                return false;
            }
        } else {
            // Flow file has explicit resolution - must match working dimensions exactly
            boolean matches = flowResolution[0] == workingWidth && flowResolution[1] == workingHeight;
            if (!matches) {
                System.out.println("[FlowFilter] Rejecting '" + flowFile.getName() + 
                    "' - resolution " + flowResolution[0] + "x" + flowResolution[1] + 
                    " != working " + workingWidth + "x" + workingHeight);
            }
            return matches;
        }
    }

    private void updateHoverPointFromScreen(int screenX, int screenY) {
        if (currentImage == null) {
            hoverPoint = null;
            pixelValueLabel.setText("Pixel: N/A");
            return;
        }

        // Use helper methods for consistent coordinate conversion
        int imgX = screenToImageX(screenX);
        int imgY = screenToImageY(screenY);

        if (imgX >= 0 && imgX < currentImage.getWidth() && imgY >= 0 && imgY < currentImage.getHeight()) {
            hoverPoint = new Point(imgX, imgY);

            int rgb = currentImage.getRGB(imgX, imgY);
            int r = (rgb >> 16) & 0xFF;
            int g = (rgb >> 8) & 0xFF;
            int b = rgb & 0xFF;

            if (r == g && g == b) {
                pixelValueLabel.setText(String.format("Pixel: (%d, %d) = %d", imgX, imgY, r));
            } else {
                pixelValueLabel.setText(String.format("Pixel: (%d, %d) RGB=(%d, %d, %d)", imgX, imgY, r, g, b));
            }
        } else {
            hoverPoint = null;
            pixelValueLabel.setText("Pixel: N/A");
        }
    }
    
    /**
     * Filter cached flow files to only include those matching the current working resolution.
     * This prevents the critical bug of using flow data from a different resolution.
     */
    private java.util.List<File> filterFlowFilesByResolution(java.util.List<File> flowFiles) {
        java.util.List<File> compatible = new java.util.ArrayList<>();
        for (File f : flowFiles) {
            if (flowFileMatchesWorkingResolution(f)) {
                compatible.add(f);
            }
        }
        return compatible;
    }
    
    /**
     * Build expected filename suffix based on current configuration settings.
     * This helps match cached files with the user's current settings.
     * IMPORTANT: Must match _build_flow_filename in Python's tracking_server.py
     */
    private String buildExpectedFlowFileSuffix(String method) {
        if ("dis".equals(method)) {
            String dsFactor = config.getProperty("dis.downsample.factor", "2");
            return "_dis_ds" + dsFactor;
        } else if ("dis_fast".equals(method)) {
            return "_dis_fast";
        }
        return "_" + method;
    }
    
    /**
     * Check if a cached file matches the current configuration settings.
     */
    private boolean flowFileMatchesCurrentSettings(File flowFile, String method) {
        String filename = flowFile.getName();
        
        if ("dis".equals(method)) {
            String dsFactor = config.getProperty("dis.downsample.factor", "2");
            return filename.contains("_dis_ds" + dsFactor);
        }
        
        if ("dis_fast".equals(method)) {
            return filename.contains("_dis_fast");
        }
        
        // For other methods, check if filename contains the expected parameter pattern
        String expectedSuffix = buildExpectedFlowFileSuffix(method);
        return filename.contains(expectedSuffix);
    }
    
    /**
     * Show a dialog allowing the user to select from multiple cached optical flow files.
     * Displays detailed parameter information for each file to help the user choose.
     * 
     * @param cachedFiles List of compatible cached flow files (must not be empty)
     * @param flowMethod The current flow method ("dis" or "dis_fast")
     * @param matchingFile The file that matches current settings (may be null)
     * @return The selected file, or null if the user cancelled
     */
    private File showFlowFileSelectionDialog(java.util.List<File> cachedFiles, String flowMethod, File matchingFile) {
        if (cachedFiles.isEmpty()) {
            return null;
        }
        
        // If only one file, just return it directly
        if (cachedFiles.size() == 1) {
            return cachedFiles.get(0);
        }
        
        // Build array of display items for the list
        String[] fileDescriptions = new String[cachedFiles.size()];
        int preselectedIndex = 0;
        
        for (int i = 0; i < cachedFiles.size(); i++) {
            File f = cachedFiles.get(i);
            boolean isMatch = flowFileMatchesCurrentSettings(f, flowMethod);
            StringBuilder desc = new StringBuilder();
            
            // Mark the file that matches current settings
            if (isMatch) {
                desc.append("► ");
                preselectedIndex = i;
            } else {
                desc.append("   ");
            }
            
            // Add detailed description with parameters
            desc.append(describeFlowFileDetailed(f, flowMethod));
            
            if (isMatch) {
                desc.append("  ← matches current settings");
            }
            
            fileDescriptions[i] = desc.toString();
        }
        
        // If we have a matching file, preselect it
        if (matchingFile != null) {
            for (int i = 0; i < cachedFiles.size(); i++) {
                if (cachedFiles.get(i).equals(matchingFile)) {
                    preselectedIndex = i;
                    break;
                }
            }
        }
        
        // Create JList for selection
        JList<String> fileList = new JList<>(fileDescriptions);
        fileList.setSelectedIndex(preselectedIndex);
        fileList.setSelectionMode(javax.swing.ListSelectionModel.SINGLE_SELECTION);
        fileList.setFont(new Font("Monospaced", Font.PLAIN, 12));
        fileList.setBackground(PANEL_DARK);
        fileList.setForeground(TEXT_PRIMARY);
        fileList.setSelectionBackground(ACCENT_BLUE);
        fileList.setSelectionForeground(Color.WHITE);
        
        // Custom cell renderer for better visual styling
        fileList.setCellRenderer(new javax.swing.DefaultListCellRenderer() {
            @Override
            public Component getListCellRendererComponent(JList<?> list, Object value,
                    int index, boolean isSelected, boolean cellHasFocus) {
                JLabel label = (JLabel) super.getListCellRendererComponent(
                    list, value, index, isSelected, cellHasFocus);
                label.setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));
                if (!isSelected) {
                    label.setBackground(PANEL_DARK);
                    label.setForeground(TEXT_PRIMARY);
                }
                return label;
            }
        });
        
        JScrollPane scrollPane = new JScrollPane(fileList);
        scrollPane.setPreferredSize(new Dimension(600, Math.min(200, cachedFiles.size() * 30 + 20)));
        scrollPane.setBorder(BorderFactory.createLineBorder(ACCENT_BLUE, 1));
        styleScrollPane(scrollPane);
        
        // Build the dialog panel
        JPanel panel = new JPanel(new BorderLayout(10, 10));
        panel.setBackground(PANEL_DARK);
        
        // Header with instructions
        JLabel headerLabel = new JLabel("<html><body style='width: 550px;'>" +
            "<b>Select which cached optical flow file to load:</b><br>" +
            "<span style='color: #9AA0A6; font-size: 11px;'>Files marked ► match your current settings. " +
            "Parameters are shown for each file to help you choose.</span>" +
            "</body></html>");
        headerLabel.setForeground(TEXT_PRIMARY);
        headerLabel.setBorder(BorderFactory.createEmptyBorder(0, 0, 10, 0));
        panel.add(headerLabel, BorderLayout.NORTH);
        
        panel.add(scrollPane, BorderLayout.CENTER);
        
        // Method/resolution info at bottom
        StringBuilder infoText = new StringBuilder();
        infoText.append("Current method: ").append(flowMethod.toUpperCase());
        if (imp != null) {
            infoText.append(" | Working resolution: ").append(imp.getWidth()).append("x").append(imp.getHeight());
        }
        JLabel infoLabel = new JLabel(infoText.toString());
        infoLabel.setForeground(TEXT_SECONDARY);
        infoLabel.setFont(new Font("Segoe UI", Font.ITALIC, 11));
        infoLabel.setBorder(BorderFactory.createEmptyBorder(10, 0, 0, 0));
        panel.add(infoLabel, BorderLayout.SOUTH);
        
        // Show dialog
        int result = JOptionPane.showConfirmDialog(
            frame,
            panel,
            "Select Optical Flow File",
            JOptionPane.OK_CANCEL_OPTION,
            JOptionPane.PLAIN_MESSAGE
        );
        
        if (result == JOptionPane.OK_OPTION) {
            int selectedIndex = fileList.getSelectedIndex();
            if (selectedIndex >= 0 && selectedIndex < cachedFiles.size()) {
                return cachedFiles.get(selectedIndex);
            }
        }
        
        return null; // User cancelled
    }
    
    /**
     * Extract detailed human-readable description of settings from a flow filename.
     * Provides more parameter details than describeFlowFile for the selection dialog.
     */
    private String describeFlowFileDetailed(File flowFile, String method) {
        String filename = flowFile.getName();
        StringBuilder desc = new StringBuilder();
        
        // Extract resolution if present
        int[] resolution = extractResolutionFromFlowFile(flowFile);
        if (resolution != null) {
            desc.append(String.format("[%dx%d] ", resolution[0], resolution[1]));
        } else {
            desc.append("[full-res] ");
        }
        
        // Extract and format parameters based on method
        if ("dis".equals(method)) {
            java.util.regex.Pattern pattern = java.util.regex.Pattern.compile("_dis_ds(\\d+)");
            java.util.regex.Matcher matcher = pattern.matcher(filename);
            if (matcher.find()) {
                desc.append("downsample=").append(matcher.group(1));
            } else {
                desc.append("(default parameters)");
            }
        } else {
            desc.append("(").append(method).append(")");
        }
        
        // Add file size and date
        long sizeKB = flowFile.length() / 1024;
        String sizeStr = sizeKB > 1024 ? String.format("%.1fMB", sizeKB / 1024.0) : sizeKB + "KB";
        java.text.SimpleDateFormat sdf = new java.text.SimpleDateFormat("MMM dd HH:mm");
        String dateStr = sdf.format(new java.util.Date(flowFile.lastModified()));
        
        desc.append(" [").append(sizeStr).append(", ").append(dateStr).append("]");
        
        return desc.toString();
    }
    
    
    /**
     * Extract a human-readable description of settings from a flow filename.
     * Includes resolution information extracted from the filename.
     */
    private String describeFlowFile(File flowFile, String method) {
        String filename = flowFile.getName();
        StringBuilder desc = new StringBuilder();
        
        // Extract resolution if present
        int[] resolution = extractResolutionFromFlowFile(flowFile);
        if (resolution != null) {
            desc.append(resolution[0]).append("x").append(resolution[1]).append(" ");
        } else {
            desc.append("full-res ");
        }
        
        // Extract the parameter portion from filename
        // Format: videoname_method[_size][_params]_optical_flow.npz
        int methodIdx = filename.indexOf("_" + method);
        int suffixIdx = filename.indexOf("_optical_flow.npz");
        
        if (methodIdx >= 0 && suffixIdx > methodIdx) {
            String paramPart = filename.substring(methodIdx + method.length() + 1, suffixIdx);
            
            // Remove resolution part from paramPart if present (we already showed it)
            paramPart = paramPart.replaceFirst("_?\\d+x\\d+_?", "");
            
            if (paramPart.isEmpty()) {
                desc.append("(default settings)");
            } else {
                // Show abbreviated params
                desc.append("(").append(paramPart.replaceFirst("^_", "").replace("_", ", ")).append(")");
            }
        }
        
        // Add file size and date
        long sizeKB = flowFile.length() / 1024;
        String sizeStr = sizeKB > 1024 ? String.format("%.1f MB", sizeKB / 1024.0) : sizeKB + " KB";
        java.text.SimpleDateFormat sdf = new java.text.SimpleDateFormat("MMM dd HH:mm");
        String dateStr = sdf.format(new java.util.Date(flowFile.lastModified()));
        
        return desc.toString() + " [" + sizeStr + ", " + dateStr + "]";
    }

    /**
     * Find a track that has a point at the given image coordinates on the current frame.
     * Uses a hit detection radius based on the cursor size setting to match visual appearance.
     * If multiple tracks overlap at the same location, prioritizes:
     * 1. The currently selected track (if it's at that position)
     * 2. Tracks in reverse sorted order (higher track numbers first, since they're drawn last/on top)
     * 
     * @param imgX The X coordinate in image space
     * @param imgY The Y coordinate in image space
     * @return The track ID of the track at this position, or null if no track found
     */
    private String findTrackAtPoint(int imgX, int imgY) {
        if (trackAnnotations.isEmpty()) {
            return null;
        }
        
        int frameIndex = currentSlice - 1;  // Convert 1-indexed to 0-indexed
        
        // Calculate hit detection radius - use cursor size for consistency with visual appearance
        // For small cursor sizes (3-5), use a minimum radius of 2 pixels for easier clicking
        int hitRadius = Math.max(2, hoverCursorSize / 2 + 1);
        
        // First, check if the currently selected track is at this position (prioritize it)
        if (selectedTrackId != null && trackAnnotations.containsKey(selectedTrackId)) {
            Point p = trackAnnotations.get(selectedTrackId).get(frameIndex);
            if (p != null) {
                int dx = Math.abs(p.x - imgX);
                int dy = Math.abs(p.y - imgY);
                if (dx <= hitRadius && dy <= hitRadius) {
                    return selectedTrackId;  // Already selected, return it for feedback
                }
            }
        }
        
        // Check all other tracks - iterate in reverse sorted order so later-drawn tracks
        // (which appear on top) are checked first
        List<String> sortedTrackIds = getSortedTrackIds();
        java.util.Collections.reverse(sortedTrackIds);
        
        for (String trackId : sortedTrackIds) {
            // Skip the selected track since we already checked it
            if (trackId.equals(selectedTrackId)) {
                continue;
            }
            
            Map<Integer, Point> frameMap = trackAnnotations.get(trackId);
            if (frameMap == null) continue;
            
            Point p = frameMap.get(frameIndex);
            if (p != null) {
                int dx = Math.abs(p.x - imgX);
                int dy = Math.abs(p.y - imgY);
                if (dx <= hitRadius && dy <= hitRadius) {
                    return trackId;
                }
            }
        }
        
        return null;  // No track found at this position
    }

    private void handleImageClick(MouseEvent e) {
        if (imp == null) return;
        
        // Block image editing during trim mode
        if (trimModeActive) {
            setStatus("Complete or cancel trim mode before editing track points");
            return;
        }
        
        // Handle Shift+click for quick track switching
        // This allows users to click on a painted point to switch to its track
        if (e.isShiftDown()) {
            handleTrackSwitchClick(e);
            return;
        }
        
        // Handle Ctrl+click for toggling track selection checkbox
        // This allows users to select/deselect tracks for batch operations
        if (e.isControlDown()) {
            handleTrackSelectionToggle(e);
            return;
        }
        
        // Check if optical flow is computed
        if (!opticalFlowComputed) {
            String flowMethod = getConfiguredFlowMethod();
            java.util.List<File> allCachedFiles = findCachedFlowFiles(currentVideoPath, flowMethod);
            
            // CRITICAL: Filter by resolution to prevent using wrong-resolution flow data
            java.util.List<File> compatibleFiles = filterFlowFilesByResolution(allCachedFiles);
            int incompatibleCount = allCachedFiles.size() - compatibleFiles.size();
            
            if (!compatibleFiles.isEmpty()) {
                // Find if any compatible file matches current settings
                File matchingFile = null;
                for (File f : compatibleFiles) {
                    if (flowFileMatchesCurrentSettings(f, flowMethod)) {
                        matchingFile = f;
                        break;
                    }
                }
                
                // Build informative message
                StringBuilder message = new StringBuilder();
                message.append("Optical flow is required for tracking.\n\n");
                message.append("Current method: ").append(flowMethod.toUpperCase());
                if (imp != null) {
                    message.append(" | Working resolution: ").append(imp.getWidth()).append("x").append(imp.getHeight());
                }
                message.append("\n");
                message.append("Found ").append(compatibleFiles.size()).append(" compatible cached file(s):\n\n");
                
                for (int i = 0; i < Math.min(compatibleFiles.size(), 5); i++) {
                    File f = compatibleFiles.get(i);
                    boolean isMatch = flowFileMatchesCurrentSettings(f, flowMethod);
                    message.append(isMatch ? "  ► " : "  • ");
                    message.append(describeFlowFile(f, flowMethod));
                    if (isMatch) {
                        message.append(" ← matches current settings");
                    }
                    message.append("\n");
                }
                if (compatibleFiles.size() > 5) {
                    message.append("  ... and ").append(compatibleFiles.size() - 5).append(" more\n");
                }
                
                // Warn about incompatible files
                if (incompatibleCount > 0) {
                    message.append("\nNote: ").append(incompatibleCount).append(" cached file(s) ignored (different resolution)\n");
                }
                
                message.append("\n");
                if (matchingFile != null) {
                    message.append("A cached file matches your current settings.\n");
                    message.append("Load Existing: Use this cached file (fast)\n");
                } else {
                    message.append("No cached file matches your current settings.\n");
                    message.append("Load Existing: Use newest compatible file (may differ from settings)\n");
                }
                message.append("Recalculate: Compute with current settings (slow)");
                
                String[] options = {"Load Existing", "Recalculate", "Cancel"};
                int choice = JOptionPane.showOptionDialog(
                    frame,
                    message.toString(),
                    "Optical Flow Required",
                    JOptionPane.YES_NO_CANCEL_OPTION,
                    JOptionPane.QUESTION_MESSAGE,
                    null,
                    options,
                    matchingFile != null ? options[0] : options[1]  // Default based on match
                );
                
                if (choice == 0) { // Load Existing
                    // If multiple files available, let user choose; otherwise use best match
                    File fileToLoad;
                    if (compatibleFiles.size() > 1) {
                        fileToLoad = showFlowFileSelectionDialog(compatibleFiles, flowMethod, matchingFile);
                        if (fileToLoad == null) {
                            return; // User cancelled selection
                        }
                    } else {
                        fileToLoad = (matchingFile != null) ? matchingFile : compatibleFiles.get(0);
                    }
                    loadExistingOpticalFlow(fileToLoad);
                    return;
                } else if (choice == 1) { // Recalculate
                    computeOpticalFlowRemote(true);
                    return;
                } else {
                    return; // Cancel
                }
            } else {
                // No compatible cached files - either none exist or all are wrong resolution
                StringBuilder message = new StringBuilder();
                message.append("Optical flow hasn't been computed for this resolution.\n\n");
                message.append("Current method: ").append(flowMethod.toUpperCase());
                if (imp != null) {
                    message.append("\nWorking resolution: ").append(imp.getWidth()).append("x").append(imp.getHeight());
                }
                
                if (incompatibleCount > 0) {
                    message.append("\n\nNote: found ").append(incompatibleCount).append(" cached file(s) at DIFFERENT resolution(s).");
                    message.append("\nThese cannot be used - resolution must match exactly.\n");
                    // Show what resolutions are available
                    message.append("\nIncompatible cached files:\n");
                    for (int i = 0; i < Math.min(allCachedFiles.size(), 3); i++) {
                        File f = allCachedFiles.get(i);
                        int[] res = extractResolutionFromFlowFile(f);
                        message.append("  • ");
                        if (res != null) {
                            message.append(res[0]).append("x").append(res[1]);
                        } else {
                            message.append("original resolution");
                        }
                        message.append(" - ").append(f.getName()).append("\n");
                    }
                    if (allCachedFiles.size() > 3) {
                        message.append("  ... and ").append(allCachedFiles.size() - 3).append(" more\n");
                    }
                }
                
                message.append("\nWould you like to compute optical flow now?\n");
                message.append("This may take a few minutes but only needs to be done once per resolution.");
                
                int result = JOptionPane.showConfirmDialog(frame,
                    message.toString(),
                    "Optical Flow Required",
                    JOptionPane.YES_NO_OPTION,
                    JOptionPane.QUESTION_MESSAGE);
                
                if (result == JOptionPane.YES_OPTION) {
                    computeOpticalFlowRemote();
                } else {
                    return;
                }
            }
            return; // Don't proceed with click until flow is ready
        }
        
        int imgX = (int) Math.floor((e.getX() - imageOffsetX) / zoomFactor);
        int imgY = (int) Math.floor((e.getY() - imageOffsetY) / zoomFactor);
        
        if (imgX >= 0 && imgX < currentImage.getWidth() && imgY >= 0 && imgY < currentImage.getHeight()) {
            
            // Check if selected track is completed (locked)
            if (selectedTrackId != null && trackCompleted.getOrDefault(selectedTrackId, false)) {
                JOptionPane.showMessageDialog(frame,
                    "Track \"" + selectedTrackId + "\" is marked as complete and locked.\n\n" +
                    "Please click the pencil button next to the track to unlock it\n" +
                    "before making any corrections.",
                    "Track Locked",
                    JOptionPane.WARNING_MESSAGE);
                return;
            }

            // Check if we have a selected track
            if (selectedTrackId != null && 
                    trackAnnotations.containsKey(selectedTrackId) && 
                    !trackAnnotations.get(selectedTrackId).isEmpty()) {
                // Track already exists - add correction
                handleCorrectionClick(imgX, imgY);
            }
            else if (selectedTrackId != null) {
                // Initialize track on current frame (bidirectional propagation)
                handleTrackInitialization(imgX, imgY, currentSlice);
            }
            else {
                JOptionPane.showMessageDialog(frame,
                    "Please create a track first by clicking the '+ New Track' button,\n" +
                    "then click on the image to initialize it.",
                    "Create Track First",
                    JOptionPane.INFORMATION_MESSAGE);
            }
        }
    }

    /**
     * Handle Shift+click for quick track switching.
     * Allows users to click on a painted point to immediately switch to its track.
     * This is useful when annotating many tracks and needing to quickly find and select
     * a specific track by clicking on its visual representation.
     * 
     * Edge cases handled:
     * - No track at clicked location: Shows informative message
     * - Clicking on already selected track: Shows confirmation but no action needed
     * - Multiple overlapping tracks: Switches to the topmost (highest track number)
     * - Track is completed/locked: Still allows switching for viewing
     * 
     * @param e The mouse event from the click
     */
    private void handleTrackSwitchClick(MouseEvent e) {
        if (currentImage == null) {
            return;
        }
        
        // Convert screen coordinates to image coordinates
        int imgX = screenToImageX(e.getX());
        int imgY = screenToImageY(e.getY());
        
        // Check bounds
        if (imgX < 0 || imgX >= currentImage.getWidth() || 
            imgY < 0 || imgY >= currentImage.getHeight()) {
            return;
        }
        
        // Find track at this position
        String trackAtPoint = findTrackAtPoint(imgX, imgY);
        
        if (trackAtPoint == null) {
            // No track found at this position
            setStatus("No track found at this position (Shift+click to switch)");
            return;
        }
        
        // Even if clicking on the same track, deselect all others
        // This is useful after Ctrl+A to quickly narrow down to just one track
        boolean wasAlreadySelected = trackAtPoint.equals(selectedTrackId);
        
        // Deselect all other tracks first
        for (String trackId : trackSelected.keySet()) {
            trackSelected.put(trackId, false);
        }
        trackSelected.put(trackAtPoint, true);
        
        if (wasAlreadySelected) {
            // Already the active track, but we still deselected others
            refreshAnnotationList();
            imageLabel.repaint();
            setStatus(trackAtPoint + " - deselected all other tracks");
            return;
        }
        
        // Pause timer for the previously selected track
        if (selectedTrackId != null) {
            pauseTrackTimer(selectedTrackId);
        }
        
        // Switch to the new track
        String previousTrackId = selectedTrackId;
        events.emit(AnnotationEvents.Type.TRACK_SELECTED, "track", trackAtPoint, "previous", selectedTrackId,
            "via", "canvas");
        selectedTrackId = trackAtPoint;
        
        // Start timer for the newly selected track if it's not completed
        if (!trackCompleted.getOrDefault(trackAtPoint, false)) {
            startTrackTimer(trackAtPoint);
        }
        
        // Update UI
        refreshAnnotationList();
        imageLabel.repaint();
        frameSlider.repaint();  // Refresh slider to show selected track's anchors
        
        // Scroll the annotation panel to show the newly selected track
        scrollToTrack(trackAtPoint);
        
        // Provide feedback
        String completedNote = trackCompleted.getOrDefault(trackAtPoint, false) ? " (completed)" : "";
        setStatus("Switched to " + trackAtPoint + completedNote + " (was: " + 
                  (previousTrackId != null ? previousTrackId : "none") + ")");
    }
    
    /**
     * Handle Ctrl+click for toggling track selection checkbox.
     * This allows users to select/deselect tracks for batch operations (mark complete, delete).
     * Works in both single-seed and multi-seed modes.
     * 
     * Edge cases handled:
     * - No track at clicked location: Shows informative message
     * - Multiple overlapping tracks: Toggles the topmost (highest track number)
     * 
     * @param e The mouse event from the click
     */
    private void handleTrackSelectionToggle(MouseEvent e) {
        if (currentImage == null) {
            return;
        }
        
        // Convert screen coordinates to image coordinates
        int imgX = screenToImageX(e.getX());
        int imgY = screenToImageY(e.getY());
        
        // Check bounds
        if (imgX < 0 || imgX >= currentImage.getWidth() || 
            imgY < 0 || imgY >= currentImage.getHeight()) {
            return;
        }
        
        // Find track at this position
        String trackAtPoint = findTrackAtPoint(imgX, imgY);
        
        if (trackAtPoint == null) {
            // No track found at this position
            setStatus("No track found at this position (Ctrl+click to select/deselect)");
            return;
        }
        
        // Toggle the selection state
        boolean currentlySelected = trackSelected.getOrDefault(trackAtPoint, false);
        trackSelected.put(trackAtPoint, !currentlySelected);
        
        // Update UI
        refreshAnnotationList();
        imageLabel.repaint();
        
        // Scroll the track list to show the selected/deselected track
        scrollToTrack(trackAtPoint);
        
        // Provide feedback
        String action = !currentlySelected ? "Selected" : "Deselected";
        int selectedCount = (int) trackSelected.values().stream().filter(v -> v).count();
        setStatus(action + " " + trackAtPoint + " (" + selectedCount + " tracks selected)");
    }

    private void handleTrackInitialization(int imgX, int imgY, int frameNumber) {
        if (!allowBatchAnnotation("annotate")) {
            return;
        }
        // Initialize track on any frame (bidirectional propagation supported)
        if (selectedTrackId == null) {
            JOptionPane.showMessageDialog(frame,
                "Please create or select a track first by clicking the '+ New Track' button.",
                "No Track Selected",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        Map<Integer, Point> frameMap = trackAnnotations.get(selectedTrackId);
        
        if (!frameMap.isEmpty()) {
            // Track already exists - ask if user wants to replace
            int confirm = JOptionPane.showConfirmDialog(frame,
                "Do you want to remove this track and create a new one?",
                "Replace Track",
                JOptionPane.YES_NO_OPTION);
            
            if (confirm == JOptionPane.YES_OPTION) {
                saveState("Replace " + selectedTrackId);
                frameMap.clear();
                trackAnchors.get(selectedTrackId).clear();
                trackOptimized.put(selectedTrackId, false);
            } else {
                return;
            }
        } else {
            saveState("Create new annotation point");
        }
        
        // Use current frame for initialization (0-indexed internally, 1-indexed in UI)
        int frameIndex = frameNumber - 1;
        
        // Add first anchor at current frame (for bidirectional propagation)
        trackAnchors.get(selectedTrackId).add(new Anchor(frameIndex, imgX, imgY));
        events.emit(AnnotationEvents.Type.POINT_ADDED, "kind", "seed", "track", selectedTrackId, "frame", frameIndex,
            "x", imgX, "y", imgY, "scale_x", scaleFactorX, "scale_y", scaleFactorY, "anchors", 1,
            "multi_seed", isMultiSeedMode(), "style", config.getProperty("correction.method", "full_blend"));
        
        boolean multiSeedMode = isMultiSeedMode();
        
        if (multiSeedMode) {
            // Multi-seed mode: Just add the anchor point, don't propagate automatically
            frameMap.put(frameIndex, new Point(imgX, imgY));
            correctionMode = true;
            setStatus("Added anchor at Frame " + frameNumber + ". Add more anchors, then click 'Run Track Optimization'.");
            
            // Update UI
            imageLabel.repaint();
            refreshAnnotationList();
        } else {
            // Single-seed mode: Propagate immediately (bidirectional from current frame)
            // Enable correction mode immediately
            correctionMode = true;
            
            // Set the progress message first: propagateTrackRemote waits in a modal
            // progress dialog and sets the final status itself when it finishes.
            setStatus("Creating track from Frame " + frameNumber + " (bidirectional)...");
            
            // Now propagate the track (async operation) - pass frame index for bidirectional
            propagateTrackRemote(selectedTrackId, imgX, imgY, frameIndex);
            
            // Update UI
            imageLabel.repaint();
            refreshAnnotationList();
        }
    }

    private void handleCorrectionClick(int imgX, int imgY) {
        if (!allowBatchAnnotation("correct a track")) {
            return;
        }
        saveState("Add/move anchor point");
        
        // Frame is 1-indexed in display, 0-indexed internally
        int frameIndex = currentSlice - 1;
        
        // Check if this frame already has a correction
        List<Anchor> anchors = trackAnchors.get(selectedTrackId);  // Should be List<Anchor>
        boolean hasAnchor = false;
        for (Anchor anchor : anchors) {  // Should iterate over Anchor, not Point
            if (anchor.frame == frameIndex) {
                hasAnchor = true;
                break;
            }
        }
        
        if (hasAnchor) {
            int confirm = JOptionPane.showConfirmDialog(frame,
                "Frame " + currentSlice + " already has a correction.\n" +
                "Do you want to update it?",
                "Update Correction",
                JOptionPane.YES_NO_OPTION);
            
            if (confirm != JOptionPane.YES_OPTION) {
                return;
            }
            
            // Remove old anchor
            anchors.removeIf(a -> a.frame == frameIndex);
        }
        
        // Add new anchor; log where the tracker had the object before this click
        Map<Integer, Point> trackBefore = trackAnnotations.get(selectedTrackId);
        Point estimate = trackBefore == null ? null : trackBefore.get(frameIndex);
        anchors.add(new Anchor(frameIndex, imgX, imgY));
        events.emit(AnnotationEvents.Type.POINT_ADDED, "kind", "correction", "track", selectedTrackId,
            "frame", frameIndex, "x", imgX, "y", imgY, "scale_x", scaleFactorX, "scale_y", scaleFactorY,
            "estimate_x", estimate == null ? null : estimate.x, "estimate_y", estimate == null ? null : estimate.y,
            "error_px", estimate == null ? null : Math.round(estimate.distance(imgX, imgY) * 100) / 100.0,
            "replaced", hasAnchor, "anchors", anchors.size(), "multi_seed", isMultiSeedMode(),
            "style", config.getProperty("correction.method", "full_blend"),
            "local", Boolean.parseBoolean(config.getProperty("correction.local.mode", "false")));
        
        // Sort anchors by frame
        anchors.sort((a, b) -> Integer.compare(a.frame, b.frame));
        
        // Mark track as unoptimized when adding new corrections
        trackOptimized.put(selectedTrackId, false);
        
        setStatus("Optimizing track with " + anchors.size() + " anchor points...");
        
        // In multi-seed mode, just add the anchor without auto-optimization
        boolean multiSeedMode = isMultiSeedMode();
        if (multiSeedMode) {
            // Just update the display with the new anchor point
            Map<Integer, Point> frameMap = trackAnnotations.get(selectedTrackId);
            frameMap.put(frameIndex, new Point(imgX, imgY));
            loadSliceImage();
            refreshAnnotationList();
            imageLabel.repaint();
            frameSlider.repaint(); // Update slider to show new anchor
            setStatus("Added correction anchor. Click 'Run Track Optimization' to apply changes.");
        } else {
            // Single-seed mode: Optimize immediately (original behavior)
            // Pass the frame index of the correction just made for local mode
            optimizeTrackWithAnchors(selectedTrackId, frameIndex);
        }
    }

    private int getVideoFrameCount(String trackId) {
        if (batchCoordinator.isWork() && batchCoordinator.workingRange() != null) {
            return batchCoordinator.workingRange().endFrame + 1;
        }
        Map<Integer, Point> existingTrack = trackAnnotations.get(trackId);
        if (existingTrack != null && !existingTrack.isEmpty()) {
            return existingTrack.keySet().stream().max(Integer::compareTo).orElse(0) + 1;
        }
        if (imp != null) {
            return imp.getNSlices();
        }
        return 0;
    }

    private void optimizeTrackWithAnchors(String trackId) {
        // Default: no specific correction frame (use global mode behavior)
        optimizeTrackWithAnchors(trackId, -1);
    }
    
    private void optimizeTrackWithAnchors(String trackId, int correctionFrame) {
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        if (blockIfServerBusy("Optimize track")) {
            return;
        }
        
        // Check if server is available
        if (!serverAvailable && !isServerRunning()) {
            JOptionPane.showMessageDialog(frame,
                "The tracking engine is not running.\n\n" +
                "Please start it via: Tools > Restart tracking engine",
                "Tracking Unavailable",
                JOptionPane.WARNING_MESSAGE);
            return;
        }
        
        List<Anchor> anchors = trackAnchors.get(trackId);
        if (anchors == null || anchors.isEmpty()) {
            return;
        }
        
        debugLog("Original anchors (" + anchors.size() + "):");
        for (Anchor a : anchors) {
            debugLog("  Original anchor: frame=" + a.frame + ", x=" + a.x + ", y=" + a.y);
        }
        
        // Check if local correction mode is enabled
        boolean localMode = Boolean.parseBoolean(config.getProperty("correction.local.mode", "false"));
        int totalFrames = getVideoFrameCount(trackId);
        int localWindow = TrackingParameters.normalizeLocalWindow(
            config.getProperty("correction.local.window", String.valueOf(TrackingParameters.DEFAULT_LOCAL_WINDOW)),
            totalFrames,
            TrackingParameters.DEFAULT_LOCAL_WINDOW);
        
        debugLog("localMode=" + localMode + ", localWindow=" + localWindow + " frames");
        
        // Get existing track data
        Map<Integer, Point> existingTrack = trackAnnotations.get(trackId);
        boolean useLocalCorrection = TrackingParameters.shouldUseLocalCorrection(
            localMode, existingTrack, correctionFrame);
        
        // Prepare anchors for optimization
        List<Anchor> effectiveAnchors;
        TrackingParameters.LocalCorrectionRange localRange = null;
        int windowStart = 0;
        int windowEnd = Math.max(0, totalFrames - 1);
        
        // Local mode triggers when enabled, the track already has propagated data,
        // and the caller supplied the frame that was just corrected.
        if (useLocalCorrection) {
            final int lookupFrame = correctionFrame;
            Anchor correction = anchors.stream()
                .filter(a -> a.frame == lookupFrame)
                .findFirst()
                .orElse(anchors.get(anchors.size() - 1));
            int corrFrame = correction.frame;
            localRange = TrackingParameters.computeLocalCorrectionRange(corrFrame, localWindow, totalFrames);
            localRange = VideoBatchPlan.clipLocalWindow(localRange, batchCoordinator.navigationRange());
            windowStart = localRange.startFrame;
            windowEnd = localRange.endFrame;
            
            debugLog("corrFrame=" + corrFrame + " (from correctionFrame param: " + correctionFrame + ")");
            debugLog("totalFrames=" + totalFrames);
            debugLog("Local correction range: "
                + TrackingParameters.formatLocalCorrectionRange(localRange));
            
            // Create effective anchors with virtual boundary anchors
            effectiveAnchors = new ArrayList<>();
            
            // Add virtual anchor at window start (from existing track)
            if (existingTrack.containsKey(windowStart) && windowStart != corrFrame) {
                Point startPoint = existingTrack.get(windowStart);
                effectiveAnchors.add(new Anchor(windowStart, startPoint.x, startPoint.y));
            }
            
            // Add the actual correction
            effectiveAnchors.add(correction);
            
            // Add virtual anchor at window end (from existing track)
            if (existingTrack.containsKey(windowEnd) && windowEnd != corrFrame) {
                Point endPoint = existingTrack.get(windowEnd);
                effectiveAnchors.add(new Anchor(windowEnd, endPoint.x, endPoint.y));
            }
            
            // Sort by frame
            effectiveAnchors.sort((a, b) -> Integer.compare(a.frame, b.frame));
            
            setStatus("Local correction: optimizing "
                + TrackingParameters.formatLocalCorrectionRange(localRange) + "...");
        } else {
            // Global correction mode: Use all anchors
            effectiveAnchors = anchors;
            if (localMode && correctionFrame < 0) {
                setStatus("Optimizing track (global correction; no correction frame specified)...");
            } else if (localMode) {
                setStatus("Optimizing track (global correction; track not ready for local mode)...");
            } else {
                setStatus("Optimizing track...");
            }
        }
        
        final int finalWindowStart = windowStart;
        final int finalWindowEnd = windowEnd;
        final boolean finalLocalMode = useLocalCorrection;
        final TrackingParameters.LocalCorrectionRange finalLocalRange = localRange;
        final List<Anchor> finalEffectiveAnchors = effectiveAnchors;
        
        // Save original track state for potential revert
        final Map<Integer, Point> originalTrackData =
            TrackingParameters.deepCopyPoints(trackAnnotations.getOrDefault(trackId, new HashMap<>()));
        
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Create modal progress dialog with professional dark styling
        final JDialog progressDialog = new JDialog(frame, "Optimizing Track", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));
        
        JLabel titleLabel = new JLabel(finalLocalMode ? "Local Correction" : "Optimizing Track");
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        String messageText = finalLocalMode 
            ? "<html><center>Correcting frames " + (finalWindowStart + 1) + "-" + (finalWindowEnd + 1) + "...</center></html>"
            : "<html><center>Optimizing track with " + anchors.size() + " corrections...</center></html>";
        JLabel messageLabel = new JLabel(messageText);
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(480, 220);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Reference to worker for cancellation
        final SwingWorker<Map<Integer, Point>, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            beginCancellationAndWait(
                "Track optimization",
                () -> {
                    // Undo the entire operation (restores anchors and track state)
                    // This properly reverts the anchor added in handleCorrectionClick
                    undo();
                },
                workerRef[0],
                elapsedTimer,
                progressDialog
            );
            setStatus("Track optimization cancelled");
        });
        
        // AnchorTrack's "check this frame next", read from the server's reply
        final AtomicReference<Integer> anchorTrackSuggestionRef = new AtomicReference<>();
        SwingWorker<Map<Integer, Point>, Void> worker = new SwingWorker<Map<Integer, Point>, Void>() {
            @Override
            protected Map<Integer, Point> doInBackground() throws Exception {
                String outputDir = getOutputDirectory();
                
                // Create anchors JSON file
                File anchorsFile = new File(outputDir, "anchors_temp.json");
                JSONArray anchorsArray = new JSONArray();
                
                debugLog("Sending " + finalEffectiveAnchors.size() + " anchors for optimization:");
                for (Anchor anchor : finalEffectiveAnchors) {
                    debugLog("  Anchor: frame=" + anchor.frame + ", x=" + anchor.x + ", y=" + anchor.y);
                    JSONObject anchorObj = new JSONObject();
                    anchorObj.put("frame", anchor.frame);  // Send 0-indexed frame
                    anchorObj.put("x", anchor.x);
                    anchorObj.put("y", anchor.y);
                    anchorsArray.put(anchorObj);
                }
                
                try (FileWriter writer = new FileWriter(anchorsFile, StandardCharsets.UTF_8)) {
                    writer.write(anchorsArray.toString(2));
                }
                
                // Use original video name for output file naming (important for compressed videos)
                String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");
                
                // Get correction method settings
                String correctionMethod = config.getProperty("correction.method", "full_blend");
                String blobSearchRadius = config.getProperty("dis.blob.search.radius", "15");
                String blobRadius = config.getProperty("dis.blob.radius", "5.0");
                
                List<String> args = new ArrayList<>();
                args.add("track_anchors");
                args.add("--tiff");
                args.add(workingVideoPath);
                appendBatchFrameArgs(args);
                args.add("--output-dir");
                args.add(outputDir);
                args.add("--video-name");
                args.add(videoBaseName);
                args.add("--anchors");
                args.add(anchorsFile.getAbsolutePath());
                args.add("--correction-method");
                args.add(correctionMethod);
                args.add("--object-radius");
                args.add(String.valueOf(anchorTrackObjectRadius()));
                args.add("--crop-detection");
                args.add(String.valueOf(anchorTrackCropDetection()));
                args.add("--blob-search-radius");
                args.add(blobSearchRadius);
                args.add("--blob-radius");
                args.add(blobRadius);
                
                JSONObject response = runServerCommand(args);
                anchorTrackSuggestionRef.set(TrackingParameters.suggestedFrame(response));
                
                // Parse result JSON
                String videoName = new File(currentVideoPath).getName();
                if (videoName.contains(".")) {
                    videoName = videoName.substring(0, videoName.lastIndexOf('.'));
                }
                File jsonFile = new File(outputDir, videoName + "_annotations.json");
                
                if (!jsonFile.exists()) {
                    throw new FileNotFoundException("Output JSON file not found: " + jsonFile.getAbsolutePath());
                }
                
                Map<Integer, Point> points = new HashMap<>();
                String content = new String(Files.readAllBytes(jsonFile.toPath()), StandardCharsets.UTF_8);
                debugLog("JSON file: " + jsonFile.getAbsolutePath());
                JSONObject json = new JSONObject(content);
                JSONArray tracksArray = json.getJSONArray("tracks");
                
                if (tracksArray.length() > 0) {
                    JSONObject trackObj = tracksArray.getJSONObject(0);
                    JSONArray framesArray = trackObj.getJSONArray("frames");
                    debugLog("Parsed " + framesArray.length() + " frames from JSON");
                    
                    for (int i = 0; i < framesArray.length(); i++) {
                        JSONObject frameObj = framesArray.getJSONObject(i);
                        int frame = frameObj.getInt("frame");
                        int x = frameObj.getInt("x");
                        int y = frameObj.getInt("y");
                        points.put(frame, new Point(x, y));
                    }
                    if (!points.isEmpty()) {
                        int minFrame = points.keySet().stream().min(Integer::compareTo).orElse(-1);
                        int maxFrame = points.keySet().stream().max(Integer::compareTo).orElse(-1);
                        debugLog("Points range: " + minFrame + " - " + maxFrame);
                    }
                }
                
                // Clean up temp files
                anchorsFile.delete();
                jsonFile.delete();  // Clean up intermediate annotations file
                
                return points;
            }
            
            @Override
            protected void done() {
                serverOperationInProgress = false;  // Operation complete
                serverCancellationInProgress = false;
                elapsedTimer.stop();;
                progressDialog.dispose();
                
                if (cancelled.get() || isCancelled()) {
                    return; // Already handled by cancel button
                }
                
                try {
                    Map<Integer, Point> optimizedPoints = get();
                    Map<Integer, Point> finalPoints;
                    
                    debugLog("Local mode: " + finalLocalMode);
                    debugLog("Window: " + finalWindowStart + " - " + finalWindowEnd);
                    debugLog("Optimized points received: " + optimizedPoints.size());
                    debugLog("Original track points: " + originalTrackData.size());
                    
                    if (finalLocalMode) {
                        finalPoints = TrackingParameters.mergeLocalCorrection(
                            originalTrackData, optimizedPoints, finalLocalRange);
                        int replaced = 0;
                        for (int frame = finalWindowStart; frame <= finalWindowEnd; frame++) {
                            if (optimizedPoints.containsKey(frame)) {
                                replaced++;
                            }
                        }
                        debugLog("Replaced " + replaced + " points in "
                            + TrackingParameters.formatLocalCorrectionRange(finalLocalRange));
                        
                        setStatus("Local correction applied ("
                            + TrackingParameters.formatLocalCorrectionRange(finalLocalRange) + ")");
                    } else {
                        // Global mode: Replace entire track
                        finalPoints = optimizedPoints;
                        
                        setStatus("Track optimized successfully with " + plural(anchors.size(), "anchor"));
                    }
                    
                    trackAnnotations.put(trackId, finalPoints);
                    emitTrackUpdated(trackId, finalLocalMode ? "local_correction" : "correction", originalTrackData,
                        finalPoints, System.currentTimeMillis() - startTime, anchors.size());
                    recordAnchorTrackSuggestion(trackId, anchorTrackSuggestionRef.get());
                    if (anchorTrackSuggestion(trackId) != null) {
                        setStatus(withAnchorTrackSuggestion(trackId, lastStatusMessage));
                    }
                    
                    // Mark track as optimized after optimization (single-seed mode)
                    if (!isMultiSeedMode()) {
                        trackOptimized.put(trackId, true);
                    }
                    
                    loadSliceImage();
                    refreshAnnotationList();
                    imageLabel.repaint();
                    frameSlider.repaint(); // Update slider to show anchor points
                } catch (Exception ex) {
                    elapsedTimer.stop();
                    if (!cancelled.get()) {
                        setStatus("Track optimization failed: " + ex.getMessage());
                        JOptionPane.showMessageDialog(frame,
                            "Failed to optimize track:\n" + ex.getMessage(),
                            "Error",
                            JOptionPane.ERROR_MESSAGE);
                    }
                    ex.printStackTrace();
                }
            }
        };
        
        workerRef[0] = worker;
        serverCancellationInProgress = false;
        serverOperationInProgress = true;  // Mark operation as in progress
        worker.execute();
        progressDialog.setVisible(true);
    }
    
    // NEW METHOD: Batch optimize all selected tracks (multi-seed mode)
    private void runBatchTrackOptimization() {
        if (!allowBatchAnnotation("optimize tracks")) {
            return;
        }
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        if (!opticalFlowComputed) {
            JOptionPane.showMessageDialog(frame,
                "Optical flow not computed yet. Please compute optical flow first.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }

        if (blockIfServerBusy("Batch optimize tracks")) {
            return;
        }
        
        // Collect ALL unoptimized tracks (checkboxes are now for batch selection, not optimization filtering)
        List<String> tracksToOptimize = new ArrayList<>();
        for (String trackId : trackAnnotations.keySet()) {
            if (!trackOptimized.getOrDefault(trackId, false)) {
                tracksToOptimize.add(trackId);
            }
        }
        
        if (tracksToOptimize.isEmpty()) {
            JOptionPane.showMessageDialog(frame,
                "All tracks are already optimized.",
                "Info",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        int unoptimizedCount = tracksToOptimize.size();
        
        setStatus("Optimizing " + unoptimizedCount + " unoptimized track(s)...");
        
        // Save state for undo before batch optimization
        saveState("Batch optimize tracks");
        
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Create modal progress dialog with professional dark styling
        final JDialog progressDialog = new JDialog(frame, "Optimizing Tracks", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));
        
        JLabel titleLabel = new JLabel("Optimizing Tracks");
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        final int finalUnoptimizedCount = unoptimizedCount;
        JLabel messageLabel = new JLabel("<html><center>Optimizing " + unoptimizedCount + " unoptimized track(s)...</center></html>");
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(480, 220);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Reference to worker for cancellation
        final SwingWorker<Map<String, Map<Integer, Point>>, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            beginCancellationAndWait(
                "Batch track optimization",
                () -> {
                    // Undo the entire operation (restores all tracks and anchors)
                    undo();
                },
                workerRef[0],
                elapsedTimer,
                progressDialog
            );
            setStatus("Batch track optimization cancelled");
        });
        
        SwingWorker<Map<String, Map<Integer, Point>>, Void> worker = new SwingWorker<Map<String, Map<Integer, Point>>, Void>() {
            @Override
            protected Map<String, Map<Integer, Point>> doInBackground() throws Exception {
                Map<String, Map<Integer, Point>> results = new HashMap<>();

                List<String> batchedTrackIds = new ArrayList<>();
                List<List<Anchor>> batchedAnchors = new ArrayList<>();

                for (String trackId : tracksToOptimize) {
                    // Check for cancellation
                    if (cancelled.get() || isCancelled()) {
                        return results;
                    }
                    
                    // Tracks already filtered - all are unoptimized
                    
                    List<Anchor> anchors = trackAnchors.get(trackId);
                    // Tracks with 0 or 1 anchors: Use blob-based propagation from seed
                    // Tracks with 2+ anchors: Use anchor-based flow blending optimization
                    if (anchors == null || anchors.isEmpty() || anchors.size() == 1) {
                        // For single-anchor tracks, use blob detection propagation
                        int seedFrame;
                        int seedX, seedY;
                        
                        if (anchors != null && anchors.size() == 1) {
                            // Use the single anchor as seed point
                            Anchor anchor = anchors.get(0);
                            seedFrame = anchor.frame;
                            seedX = anchor.x;
                            seedY = anchor.y;
                        } else {
                            // No anchors - use first existing point
                            Map<Integer, Point> existingPoints = trackAnnotations.get(trackId);
                            if (existingPoints == null || existingPoints.isEmpty()) {
                                continue;  // Skip tracks with no data
                            }
                            seedFrame = existingPoints.keySet().stream().min(Integer::compareTo).orElse(0);
                            Point firstPoint = existingPoints.get(seedFrame);
                            seedX = firstPoint.x;
                            seedY = firstPoint.y;
                        }

                        Map<Integer, Point> propagatedTrack = propagateTrackSync(trackId, seedX, seedY, seedFrame);
                        if (propagatedTrack != null) {
                            results.put(trackId, propagatedTrack);
                        }
                    } else {
                        // 2+ anchors: Use anchor-based flow blending optimization
                        batchedTrackIds.add(trackId);
                        batchedAnchors.add(new ArrayList<>(anchors));
                    }
                }

                if (!batchedTrackIds.isEmpty() && !cancelled.get() && !isCancelled()) {
                    Map<String, Map<Integer, Point>> batchResults = optimizeTracksRemoteBatch(batchedTrackIds, batchedAnchors);
                    results.putAll(batchResults);
                }

                return results;
            }
            
            @Override
            protected void done() {
                serverOperationInProgress = false;
                serverCancellationInProgress = false;
                elapsedTimer.stop();
                progressDialog.dispose();
                
                // If cancelled, don't process results
                if (cancelled.get() || isCancelled()) {
                    return;
                }
                
                try {
                    Map<String, Map<Integer, Point>> results = get();
                    
                    // Update tracks
                    for (Map.Entry<String, Map<Integer, Point>> entry : results.entrySet()) {
                        String trackId = entry.getKey();
                        Map<Integer, Point> points = entry.getValue();
                        
                        Map<Integer, Point> previousPoints = trackAnnotations.get(trackId);
                        trackAnnotations.put(trackId, points);
                        trackOptimized.put(trackId, true);
                        List<Anchor> trackAnchorList = trackAnchors.get(trackId);
                        emitTrackUpdated(trackId, "batch", previousPoints, points, System.currentTimeMillis() - startTime,
                            trackAnchorList == null ? 0 : trackAnchorList.size());
                        
                    }
                    
                    setStatus("Optimized " + results.size() + " track(s) successfully");
                    loadSliceImage();
                    refreshAnnotationList();
                    imageLabel.repaint();
                    frameSlider.repaint(); // Update slider to show anchor points
                    
                    JOptionPane.showMessageDialog(frame,
                        "Successfully optimized " + results.size() + " track(s).",
                        "Success",
                        JOptionPane.INFORMATION_MESSAGE);
                    
                } catch (Exception ex) {
                    if (cancelled.get() || isCancelled()) {
                        return;
                    }
                    elapsedTimer.stop();
                    setStatus("Batch optimization failed: " + BatchTracking.errorMessage(ex));
                    JOptionPane.showMessageDialog(frame,
                        "Failed to optimize tracks:\n" + BatchTracking.errorMessage(ex),
                        "Error",
                        JOptionPane.ERROR_MESSAGE);
                    ex.printStackTrace();
                }
            }
        };
        
        workerRef[0] = worker;
        serverCancellationInProgress = false;
        serverOperationInProgress = true;
        worker.execute();
        progressDialog.setVisible(true);
    }
    
    // Helper to check if running on Windows
    private boolean isWindowsOS() {
        return System.getProperty("os.name").toLowerCase().contains("win");
    }
    
    /**
     * Send a cancel command to the tracking server.
     * This is called when the user clicks Cancel on a long-running operation.
     * The server will set a cancellation flag that interrupts the current operation.
     */
    private void sendCancelToServer() {
        try {
            JSONObject resp = requestServer(new JSONObject().put("command", "cancel"), false, 5_000);
            System.out.println("[Cancel] Server response: " + resp);
        } catch (IOException e) {
            System.out.println("[Cancel] Could not reach the tracking engine: " + e.getMessage());
        }
    }

    private boolean isTrackingServerBusy() {
        try {
            JSONObject resp = requestServer(new JSONObject().put("command", "status"), false, 3_000);
            return resp.optBoolean("busy", false);
        } catch (IOException e) {
            return false;
        }
    }

    private void showCancellationInProgressDialog(String operationName) {
        final JDialog cancellingDialog = new JDialog(frame, "Cancelling Operation", true);
        cancellingDialog.setUndecorated(true);
        cancellingDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        cancellingDialog.setLayout(new BorderLayout(10, 10));

        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));

        JLabel titleLabel = new JLabel("Cancelling Operation In Progress");
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);

        String msg = "<html><center><span style='color: #E8EAED;'>Cancelling" +
            (operationName != null && !operationName.isBlank() ? ": " + operationName : "") +
            "...</span><br><span style='color: #9AA0A6; font-size: 11px;'>Please wait</span></center></html>";
        JLabel messageLabel = new JLabel(msg);
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);

        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(elapsedLabel, BorderLayout.SOUTH);

        cancellingDialog.add(contentPanel);
        cancellingDialog.setSize(520, 210);
        cancellingDialog.setLocationRelativeTo(frame);

        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();

        SwingWorker<Void, Void> poller = new SwingWorker<Void, Void>() {
            @Override
            protected Void doInBackground() throws Exception {
                final long deadlineMs = System.currentTimeMillis() + 120_000;
                while (System.currentTimeMillis() < deadlineMs) {
                    if (!isTrackingServerBusy()) {
                        return null;
                    }
                    Thread.sleep(250);
                }
                throw new IOException("Timed out waiting for cancellation to complete");
            }

            @Override
            protected void done() {
                elapsedTimer.stop();
                try {
                    get();
                } catch (Exception ex) {
                    JOptionPane.showMessageDialog(frame,
                        "Cancellation is taking longer than expected.\n\n" +
                        "You can try again after a few moments.",
                        "Cancellation Slow",
                        JOptionPane.WARNING_MESSAGE);
                } finally {
                    // Once the server is idle (or we give up), allow operations again.
                    serverOperationInProgress = false;
                    serverCancellationInProgress = false;
                    cancellingDialog.dispose();
                }
            }
        };

        poller.execute();
        cancellingDialog.setVisible(true);
    }

    private void beginCancellationAndWait(
        String operationName,
        Runnable cleanup,
        SwingWorker<?, ?> workerToCancel,
        Timer elapsedTimer,
        JDialog progressDialog
    ) {
        serverCancellationInProgress = true;
        setStatus("Cancelling" + (operationName != null && !operationName.isBlank() ? ": " + operationName : "") + "...");

        // Send cancel immediately, before allowing any other server request.
        sendCancelToServer();

        if (workerToCancel != null) {
            workerToCancel.cancel(true);
        }
        if (elapsedTimer != null) {
            elapsedTimer.stop();
        }
        if (progressDialog != null) {
            progressDialog.dispose();
        }

        if (cleanup != null) {
            cleanup.run();
        }

        // Block UI until server reports idle.
        showCancellationInProgressDialog(operationName);
    }

    /**
     * The tracking engine runs as a separate Python process. RIPPLE starts and
     * stops it with scripts/run_persistent_tracking.(sh|bat) and sends every
     * request straight to its socket: TCP on Windows, a Unix domain socket on
     * macOS and Linux.
     */
    private TrackingServerClient trackingClient() {
        if ("tcp".equals(getTrackingTransport())) {
            return TrackingServerClient.tcp(config.getProperty("local.tcp.host", "127.0.0.1"),
                Integer.parseInt(config.getProperty("local.tcp.port", "9876").trim()));
        }
        return TrackingServerClient.unix(resolveRippleSocketPath());
    }

    /**
     * Resolve the actual Unix socket path used by the tracking server.
     * 
     * CRITICAL: This must mirror the shell script's pick_runtime_dir() + override logic.
     * The shell script resolves the default "/tmp/ripple-env.sock" to
     * "$XDG_RUNTIME_DIR/ripple-env.sock" when XDG_RUNTIME_DIR is set.
     * 
     * If the user has set a custom (non-default) path in config, that is honored.
     * Otherwise we resolve exactly as the shell script does.
     */
    private String resolveRippleSocketPath() {
        String sockName = "ripple-env.sock";
        String defaultPath = "/tmp/" + sockName;
        
        // Check config property — only honor it if it's a genuinely custom path
        // (not the legacy default that the shell script overrides anyway)
        String configured = config.getProperty("local.socket.path", "").trim();
        if (!configured.isEmpty() && !configured.equals(defaultPath)) {
            // User explicitly set a custom socket path — respect it
            return configured;
        }
        
        // Mirror the shell script's pick_runtime_dir() logic:
        // 1) $XDG_RUNTIME_DIR (set on most systemd-based Linux)
        String xdgDir = System.getenv("XDG_RUNTIME_DIR");
        if (xdgDir != null && !xdgDir.isEmpty()) {
            File dir = new File(xdgDir);
            if (dir.isDirectory() && dir.canWrite()) {
                return new File(dir, sockName).getAbsolutePath();
            }
        }
        // 2) /tmp
        return defaultPath;
    }

    private String getTrackingTransport() {
        String configured = config.getProperty("local.transport", "").trim().toLowerCase(Locale.ROOT);
        if (configured.equals("tcp") || configured.equals("unix")) {
            return configured;
        }
        // Windows (including the optional WSL engine, reached through WSL's
        // localhost forwarding) uses TCP; macOS and Linux use a Unix socket.
        return isWindowsOS() ? "tcp" : "unix";
    }

    /** Send a request to the tracking engine, starting it first if it is not running. */
    private JSONObject sendTrackingServerRequest(JSONObject request) throws IOException {
        return requestServer(request, true, 0);
    }

    /**
     * Send one request to the tracking engine.
     *
     * @param startIfNeeded start the engine when nothing is listening (never on the
     *                      Swing thread: starting can take a minute)
     * @param readTimeoutMs 0 waits until the engine answers or exits
     */
    private JSONObject requestServer(JSONObject request, boolean startIfNeeded, int readTimeoutMs) throws IOException {
        // In place, so floats written by TrackingServerClient keep their type (converting twice is harmless).
        JSONObject outgoing = useWslBackend() ? (JSONObject) toWslPaths(request) : request;
        JSONObject reply;
        try {
            reply = trackingClient().send(outgoing, readTimeoutMs);
        } catch (TrackingServerClient.ServerUnavailableException e) {
            if (!startIfNeeded || SwingUtilities.isEventDispatchThread()) {
                throw e;
            }
            startServerBlocking();
            reply = trackingClient().send(outgoing, readTimeoutMs);
        }
        return useWslBackend() ? (JSONObject) fromWslPaths(reply) : reply;
    }

    /**
     * Run a command written as script arguments ({@code compute_flow --tiff ...}) on
     * the tracking engine; returns its reply, or throws with the engine's message.
     */
    private JSONObject runServerCommand(List<String> args) throws IOException {
        JSONObject response = requestServer(TrackingServerClient.requestFromArgs(args), true, 0);
        ensureOkResponse(response);
        return response;
    }

    private final Object serverStartLock = new Object();

    /** Start the tracking engine with the platform script and wait until it answers. */
    private void startServerBlocking() throws IOException {
        synchronized (serverStartLock) {
            if (isServerRunning()) {
                return;
            }
            System.out.println("[Server] Tracking engine is not running; starting it...");
            ScriptResult result = runTrackingScript("start", 0);
            if (!isServerRunning()) {
                throw new IOException("Could not start the tracking engine.\n" + result.tail(25));
            }
            serverAvailable = true;
        }
    }

    /** Output and exit code of a run_persistent_tracking script call. */
    private static final class ScriptResult {
        final int exitCode;
        final String output;

        ScriptResult(int exitCode, String output) {
            this.exitCode = exitCode;
            this.output = output;
        }

        String tail(int lines) {
            String[] all = output.split("\\R");
            return String.join("\n", Arrays.asList(all).subList(Math.max(0, all.length - lines), all.length));
        }
    }

    /**
     * Run run_persistent_tracking with one lifecycle command (start, stop, restart),
     * echoing its output to the console.
     *
     * @param timeoutSeconds 0 waits until the script finishes
     */
    private ScriptResult runTrackingScript(String command, int timeoutSeconds) throws IOException {
        File scriptFile = getTrackingScript();
        if (!scriptFile.exists()) {
            throw new FileNotFoundException("Tracking script not found: " + scriptFile.getAbsolutePath());
        }
        ProcessBuilder pb = new ProcessBuilder(buildScriptCommand(scriptFile, List.of(command)));
        setServerEnvironmentVariables(pb);
        pb.redirectErrorStream(true);
        Process process = pb.start();
        StringBuilder output = new StringBuilder();
        Thread pump = new Thread(() -> {
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    System.out.println("[Server] " + line);
                    synchronized (output) {
                        output.append(line).append('\n');
                    }
                }
            } catch (IOException ignored) {
                // Process ended.
            }
        }, "ripple-script-output");
        pump.setDaemon(true);
        pump.start();
        try {
            if (timeoutSeconds > 0) {
                if (!process.waitFor(timeoutSeconds, java.util.concurrent.TimeUnit.SECONDS)) {
                    process.destroyForcibly();
                }
            } else {
                process.waitFor();
            }
            pump.join(2_000);
        } catch (InterruptedException e) {
            process.destroyForcibly();
            Thread.currentThread().interrupt();
            throw new InterruptedIOException("Interrupted while running the tracking script");
        }
        synchronized (output) {
            return new ScriptResult(process.isAlive() ? -1 : process.exitValue(), output.toString());
        }
    }

    // ---- Optional WSL engine (tracking.backend=wsl): Windows paths <-> /mnt paths ----

    private static final java.util.regex.Pattern WINDOWS_DRIVE_PATH = java.util.regex.Pattern.compile("^([A-Za-z]):[\\\\/](.*)$");
    private static final java.util.regex.Pattern WSL_MOUNT_PATH = java.util.regex.Pattern.compile("^/mnt/([a-z])/(.*)$");

    static String toWslPath(String path) {
        java.util.regex.Matcher m = WINDOWS_DRIVE_PATH.matcher(path);
        return m.matches() ? "/mnt/" + m.group(1).toLowerCase(Locale.ROOT) + "/" + m.group(2).replace('\\', '/') : path;
    }

    static String fromWslPath(String path) {
        java.util.regex.Matcher m = WSL_MOUNT_PATH.matcher(path);
        return m.matches() ? m.group(1).toUpperCase(Locale.ROOT) + ":\\" + m.group(2).replace('/', '\\') : path;
    }

    private static Object toWslPaths(Object value) {
        return mapStrings(value, VideoAnnotationTool::toWslPath);
    }

    private static Object fromWslPaths(Object value) {
        return mapStrings(value, VideoAnnotationTool::fromWslPath);
    }

    private static Object mapStrings(Object value, java.util.function.UnaryOperator<String> op) {
        if (value instanceof String) {
            return op.apply((String) value);
        }
        if (value instanceof JSONObject) {
            JSONObject obj = (JSONObject) value;
            for (String key : new ArrayList<>(obj.keySet())) {
                obj.put(key, mapStrings(obj.get(key), op));
            }
            return obj;
        }
        if (value instanceof JSONArray) {
            JSONArray arr = (JSONArray) value;
            for (int i = 0; i < arr.length(); i++) {
                arr.put(i, mapStrings(arr.get(i), op));
            }
            return arr;
        }
        return value;
    }

    private void ensureOkResponse(JSONObject response) throws IOException {
        String status = response.optString("status", "error");
        if (!"ok".equals(status)) {
            String msg = response.optString("message", "Tracking engine error");
            throw new IOException(msg);
        }
    }

    /**
     * Parse annotations from a JSON file produced by the tracking server.
     * The file is deleted after parsing since it's an intermediate file.
     */
    private Map<Integer, Point> parseAnnotationsJson(File jsonFile) throws IOException {
        if (!jsonFile.exists()) {
            throw new FileNotFoundException("Output JSON file not found: " + jsonFile.getAbsolutePath());
        }
        Map<Integer, Point> points = new HashMap<>();
        try {
            String content = new String(Files.readAllBytes(jsonFile.toPath()), StandardCharsets.UTF_8);
            JSONObject json = new JSONObject(content);
            JSONArray tracksArray = json.optJSONArray("tracks");
            if (tracksArray == null || tracksArray.length() == 0) {
                return points;
            }
            JSONObject trackObj = tracksArray.getJSONObject(0);
            JSONArray framesArray = trackObj.getJSONArray("frames");
            for (int i = 0; i < framesArray.length(); i++) {
                JSONObject frameObj = framesArray.getJSONObject(i);
                int frame = frameObj.getInt("frame");
                int x = frameObj.getInt("x");
                int y = frameObj.getInt("y");
                points.put(frame, new Point(x, y));
            }
        } finally {
            // Clean up intermediate file
            jsonFile.delete();
        }
        return points;
    }
    
    /**
     * scripts/run_persistent_tracking.bat on Windows, .sh on macOS and Linux. The
     * Linux engine inside WSL is used only when config sets tracking.backend=wsl;
     * merely having WSL installed (Docker installs it) must not switch engines.
     */
    private File getTrackingScript() {
        File configured = resolveAppPath(config.getProperty("bash.script.path", "scripts/run_persistent_tracking.sh"));
        if (isWindowsOS() && !useWslBackend()) {
            File bat = new File(configured.getParentFile(), configured.getName().replaceFirst("\\.sh$", ".bat"));
            return bat.exists() ? bat : resolveAppPath("scripts/run_persistent_tracking.bat");
        }
        return configured.exists() ? configured : resolveAppPath("scripts/run_persistent_tracking.sh");
    }

    private boolean useWslBackend() {
        return isWindowsOS() && "wsl".equalsIgnoreCase(config.getProperty("tracking.backend", "native").trim());
    }

    /** A path from the config, relative to the RIPPLE folder (not the working directory). */
    private File resolveAppPath(String path) {
        File file = new File(path);
        return file.isAbsolute() ? file : new File(getApplicationDirectory(), path);
    }

    /** The command line that runs a tracking script with {@code args}. */
    private List<String> buildScriptCommand(File script, List<String> args) {
        List<String> command = new ArrayList<>();
        if (script.getName().toLowerCase(Locale.ROOT).endsWith(".bat")) {
            command.add("cmd.exe");
            command.add("/c");
            command.add("call");
            command.add(script.getAbsolutePath());
        } else if (useWslBackend()) {
            command.add("wsl.exe");
            command.add("bash");
            command.add(toWslPath(script.getAbsolutePath()));
        } else {
            command.add("bash");
            command.add(script.getAbsolutePath());
        }
        command.addAll(args);
        return command;
    }

    // Helper method for remote track propagation (synchronous, for batch operations)
    private Map<Integer, Point> propagateTrackSync(String trackId, int seedX, int seedY, int seedFrame) throws Exception {
        String outputDir = getOutputDirectory();
        // Use original video name for output file naming (important for compressed videos)
        String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");
        
        // Blob detection settings for DIS
        String useBlobDetection = config.getProperty("dis.use.blob.detection", "false");
        String blobSearchRadius = config.getProperty("dis.blob.search.radius", "15");
        String blobRadius = config.getProperty("dis.blob.radius", "5.0");
        
        List<String> args = new ArrayList<>();
        args.add("track_seed");
        appendCorrectionStyleArgs(args);
        args.add("--tiff");
        args.add(workingVideoPath);
        appendBatchFrameArgs(args);
        args.add("--output-dir");
        args.add(outputDir);
        args.add("--seed-x");
        args.add(String.valueOf(seedX));
        args.add("--seed-y");
        args.add(String.valueOf(seedY));
        args.add("--seed-frame");
        args.add(String.valueOf(seedFrame));
        args.add("--video-name");
        args.add(videoBaseName);
        // Blob detection parameters
        args.add("--use-blob-detection");
        args.add(useBlobDetection);
        args.add("--blob-search-radius");
        args.add(blobSearchRadius);
        args.add("--blob-radius");
        args.add(blobRadius);
        
        JSONObject response = runServerCommand(args);
        recordAnchorTrackSuggestionLater(trackId, TrackingParameters.suggestedFrame(response));
        
        // Load the result (use videoBaseName already defined above)
        File outputFile = new File(outputDir, videoBaseName + "_annotations.json");
        
        if (!outputFile.exists()) {
            throw new FileNotFoundException("Output file not found: " + outputFile.getAbsolutePath());
        }
        
        JSONObject json = new JSONObject(Files.readString(outputFile.toPath(), StandardCharsets.UTF_8));
        JSONArray tracksArray = json.getJSONArray("tracks");
        
        if (tracksArray.length() > 0) {
            JSONObject trackObj = tracksArray.getJSONObject(0);
            JSONArray framesArray = trackObj.getJSONArray("frames");
            
            Map<Integer, Point> points = new HashMap<>();
            for (int i = 0; i < framesArray.length(); i++) {
                JSONObject frameObj = framesArray.getJSONObject(i);
                int frame = frameObj.getInt("frame");
                int x = frameObj.getInt("x");
                int y = frameObj.getInt("y");
                points.put(frame, new Point(x, y));
            }
            
            // Clean up intermediate annotations file
            outputFile.delete();
            
            return points;
        }
        
        // Clean up intermediate annotations file even if no tracks found
        outputFile.delete();
        
        return null;
    }
    
    /** AnchorTrack object radius from the settings, clamped to the valid range. */
    private double anchorTrackObjectRadius() {
        return TrackingParameters.normalizeObjectRadius(config.getProperty(
            TrackingParameters.KEY_ANCHORTRACK_OBJECT_RADIUS, String.valueOf(TrackingParameters.DEFAULT_OBJECT_RADIUS)));
    }

    /**
     * Correction style for seed (first-click) requests. The server only acts on
     * it for AnchorTrack, which then solves the whole clip from the click.
     */
    private void putCorrectionStyleParams(JSONObject req) {
        req.put("correction_method", config.getProperty("correction.method", Constants.CORRECTION_METHOD_FULL_BLEND));
        req.put("object_radius", anchorTrackObjectRadius());
        req.put("crop_detection", anchorTrackCropDetection());
    }

    private void appendCorrectionStyleArgs(List<String> args) {
        args.add("--correction-method");
        args.add(config.getProperty("correction.method", Constants.CORRECTION_METHOD_FULL_BLEND));
        args.add("--object-radius");
        args.add(String.valueOf(anchorTrackObjectRadius()));
        args.add("--crop-detection");
        args.add(String.valueOf(anchorTrackCropDetection()));
    }

    /** AnchorTrack "search window only" blob detection setting. */
    private boolean anchorTrackCropDetection() {
        return Boolean.parseBoolean(config.getProperty(TrackingParameters.KEY_ANCHORTRACK_CROP_DETECTION, "false"));
    }

    // Helper method for remote track optimization with anchors
    private Map<Integer, Point> optimizeTrackRemote(String trackId, List<Anchor> anchors) throws Exception {
        String outputDir = getOutputDirectory();
        String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");

        // Get correction method settings
        String correctionMethod = config.getProperty("correction.method", "full_blend");
        String blobSearchRadius = config.getProperty("dis.blob.search.radius", "15");
        String blobRadius = config.getProperty("dis.blob.radius", "5.0");

        // Sent straight to the tracking engine (no temp files or script per assist step).
        JSONArray anchorsArray = new JSONArray();
        for (Anchor anchor : anchors) {
            JSONObject anchorObj = new JSONObject();
            anchorObj.put("frame", anchor.frame);
            anchorObj.put("x", anchor.x);
            anchorObj.put("y", anchor.y);
            anchorsArray.put(anchorObj);
        }

        JSONObject req = new JSONObject();
        req.put("command", "optimize_track");
        req.put("video_path", workingVideoPath);
        putBatchFrameRange(req);
        req.put("output_path", outputDir);
        req.put("video_name", videoBaseName);
        req.put("anchors", anchorsArray);
        req.put("correction_method", correctionMethod);
        req.put("object_radius", anchorTrackObjectRadius());
        req.put("crop_detection", anchorTrackCropDetection());
        req.put("blob_search_radius", Integer.parseInt(blobSearchRadius));
        req.put("blob_radius", Double.parseDouble(blobRadius));
        req.put("cache_video", Boolean.parseBoolean(config.getProperty("dis.cache.video", "false")));

        JSONObject resp = sendTrackingServerRequest(req);
        ensureOkResponse(resp);
        
        // Load the result (use videoBaseName already defined above)
        File outputFile = new File(outputDir, videoBaseName + "_annotations.json");
        
        return parseAnnotationsJson(outputFile);
    }

    // Helper method for batch remote optimization
    private Map<String, Map<Integer, Point>> optimizeTracksRemoteBatch(List<String> trackIds, List<List<Anchor>> anchorsList) throws Exception {
        if (trackIds == null || trackIds.isEmpty()) {
            return Collections.emptyMap();
        }

        VideoBatchPlan.ClipRange range = batchCoordinator.isWork() ? batchCoordinator.workingRange() : null;
        JSONObject request = BatchTracking.request(
            workingVideoPath, currentVideoBaseName(), range, trackIds, anchorsList, config);

        // Use the same socket transport as single-track optimization. Batch responses
        // already contain the tracks, so no annotation file needs to be overwritten.
        JSONObject response = sendTrackingServerRequest(request);
        ensureOkResponse(response);
        return BatchTracking.parseResults(response, trackIds, range);
    }

    // NEW METHOD: Compute optical flow locally
    private boolean runComputeFlowProcess(boolean forceRecompute) throws Exception {
            String outputDir = getOutputDirectory();
            
            // Flow method (DIS or DIS Ultrafast)
            String flowMethod = getConfiguredFlowMethod();
            
            // Clear the previous flow cache before computing new flow
            // This ensures we don't have stale data from a different method
            clearMemoryBeforeSwitch();
            
            // Clear flow visualization on EDT since we're recalculating
            SwingUtilities.invokeLater(() -> clearFlowVisualizationAndSwitchToVideo());
            
            // DIS settings
            String disDownsampleFactor = config.getProperty("dis.downsample.factor", "2");
            
            // Call bash script WITHOUT seed coordinates to compute optical flow only
            // Use original video name for output file naming (important for compressed videos)
            String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");
            
            List<String> args = new ArrayList<>();
            args.add("compute_flow");
            args.add("--tiff");
            args.add(workingVideoPath);
            appendBatchFrameArgs(args);
            args.add("--output-dir");
            args.add(outputDir);
            args.add("--video-name");
            args.add(videoBaseName);
            args.add("--flow-method");
            args.add(flowMethod);
            // DIS parameters
            args.add("--dis-downsample-factor");
            args.add(disDownsampleFactor);
            // Pass working resolution for proper cache filtering when video is compressed
            args.add("--working-width");
            args.add(String.valueOf(imp.getWidth()));
            args.add("--working-height");
            args.add(String.valueOf(imp.getHeight()));
            // Cache flow to disk setting (keep consistent with Load Existing)
            args.add("--save-to-disk");
            args.add(config.getProperty("cache.flow.to.disk", "false"));
            // Force recompute flag
            args.add("--force-recompute");
            args.add(String.valueOf(forceRecompute));
            
            JSONObject response = requestServer(TrackingServerClient.requestFromArgs(args), true, 0);
            if (!"ok".equals(response.optString("status"))) {
                String message = response.optString("message", "Optical flow computation failed");
                throw new IOException(message);
            }
            System.out.println("[Flow] " + response.optString("message", "Optical flow ready")
                + " " + response.optJSONArray("shape"));
            
            return true;
    }

    private void computeOpticalFlowRemote() {
        computeOpticalFlowRemote(false);
    }
    
    private void computeOpticalFlowRemote(boolean forceRecompute) {
        if (batchCoordinator.isEnabled() && !batchCoordinator.allowsOpticalFlow()) {
            JOptionPane.showMessageDialog(frame,
                "Switch to a clip to compute optical flow.",
                "Clip preview",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        if (blockIfServerBusy("Recalculate optical flow")) {
            return;
        }
        
        // Check if server is available
        if (!serverAvailable && !isServerRunning()) {
            int choice = JOptionPane.showConfirmDialog(frame,
                "The tracking engine is not running.\n\n" +
                "Would you like to start it now?",
                "Tracking Unavailable",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.QUESTION_MESSAGE);
            if (choice != JOptionPane.YES_OPTION) {
                setStatus("Optical flow computation cancelled - tracking unavailable");
                return;
            }
            // restartServer returns once the engine is up (or has failed and said so).
            restartServer();
            if (!serverAvailable) {
                return;
            }
        }
        
        setStatus("Computing optical flow...");
        
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Create modal progress dialog with professional dark styling
        final JDialog progressDialog = new JDialog(frame, "Computing Optical Flow", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));
        
        JLabel titleLabel = new JLabel("Computing Optical Flow", Icons.of(Icons.Kind.BOLT, 18, null), SwingConstants.LEADING);
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        JLabel messageLabel = new JLabel("<html><center>Computing optical flow...<br><span style='color: #9AA0A6; font-size: 11px;'>This may take a few minutes</span></center></html>");
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(500, 240);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Reference to worker for cancellation
        final SwingWorker<Boolean, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            beginCancellationAndWait(
                "Optical flow computation",
                null,
                workerRef[0],
                elapsedTimer,
                progressDialog
            );
            setStatus("Optical flow computation cancelled");
        });
        
        SwingWorker<Boolean, Void> worker = new SwingWorker<Boolean, Void>() {
            
            @Override
            protected Boolean doInBackground() throws Exception {
                return runComputeFlowProcess(forceRecompute);
            }
            
            @Override
            protected void done() {
                serverOperationInProgress = false;  // Operation complete
                serverCancellationInProgress = false;
                elapsedTimer.stop();
                progressDialog.dispose(); // Close the progress dialog
                
                // If cancelled, don't process results
                if (cancelled.get() || isCancelled()) {
                    return;
                }
                
                try {
                    Boolean success = get();
                    if (success) {
                        opticalFlowComputed = true;
                        markWorkingClipFlowComputed();
                        setStatus("Optical flow computed successfully");
                        events.emit(AnnotationEvents.Type.FLOW_READY, "source", "computed", "method", getConfiguredFlowMethod(),
                            "downsample", config.getProperty("dis.downsample.factor", "2"),
                            "ms", System.currentTimeMillis() - startTime);
                        
                        // Enable flow visualization button
                        Component[] components = frame.getContentPane().getComponents();
                        for (Component comp : components) {
                            if (comp instanceof JPanel) {
                                enableFlowVizButton((JPanel) comp);
                            }
                        }
                        
                        if (!tutorialActive()) JOptionPane.showMessageDialog(frame,
                            "Optical flow computed successfully!\n" +
                            "The flow has been cached for reuse.\n" +
                            "You can now create tracks by clicking on any frame.\n\n" +
                            "Click 'Flow Viz' to view the motion field visualization.",
                            "Success",
                            JOptionPane.INFORMATION_MESSAGE);
                    }
                } catch (Exception ex) {
                    if (cancelled.get() || isCancelled()) {
                        return;
                    }
                    elapsedTimer.stop();
                    
                    String errorMsg = ex.getMessage();
                    
                    setStatus("Optical flow computation failed: " + errorMsg);
                    JOptionPane.showMessageDialog(frame,
                        "Failed to compute optical flow:\n" + errorMsg +
                        "\n\nPlease check:\n" +
                        "1. Bash script is accessible and executable\n" +
                        "2. Conda environment is properly configured\n" +
                        "3. Configuration settings (Options > Edit Configuration)",
                        "Error",
                        JOptionPane.ERROR_MESSAGE);
                    ex.printStackTrace();
                }
            }
        };
        
        workerRef[0] = worker;
        serverCancellationInProgress = false;
        serverOperationInProgress = true;  // Mark operation as in progress
        worker.execute();
        progressDialog.setVisible(true); // Show modal dialog (blocks until worker calls dispose)
    }
    

    // NEW METHOD: Load a specific cached flow file (preferred), or auto-select best match.
    private void loadExistingOpticalFlow(File preferredFlowFile) {
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        if (blockIfServerBusy("Load existing optical flow")) {
            return;
        }
        
        // Check if server is running first
        boolean serverRunning = isServerRunning();

        // CRITICAL: Clear flow visualization FIRST before any other operations
        // This frees memory and switches user back to video view immediately
        clearFlowVisualizationAndSwitchToVideo();
        
        // Free the previous flow cache before loading new flow
        clearMemoryBeforeSwitch();
        
        setStatus(serverRunning ? "Loading optical flow from cache..." : "Initializing and loading optical flow...");
        
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Create modal progress dialog with professional dark styling
        final JDialog progressDialog = new JDialog(frame, "Loading Optical Flow", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));
        
        JLabel titleLabel = new JLabel("Loading Optical Flow", Icons.of(Icons.Kind.FOLDER, 18, null), SwingConstants.LEADING);
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        final JLabel messageLabel = new JLabel(
            serverRunning ? 
            "<html><center><span style='color: #E8EAED;'>Loading cached optical flow...</span></center></html>" :
            "<html><center><span style='color: #E8EAED;'>Initializing tracking engine...</span><br><span style='color: #9AA0A6; font-size: 11px;'>This may take a few seconds</span></center></html>"
        );
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(480, 230);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Get flow method for correct logging
        final String flowMethod = getConfiguredFlowMethod();
        final String flowMethodUpper = flowMethod.toUpperCase();

        // Choose which cached flow file to load from disk.
        // IMPORTANT: this avoids recomputation and avoids expensive cache-file pattern searches.
        final File selectedFlowFile;
        {
            java.util.List<File> allCachedFiles = findCachedFlowFiles(currentVideoPath, flowMethod);
            java.util.List<File> compatibleFiles = filterFlowFilesByResolution(allCachedFiles);

            File chosen = null;
            if (preferredFlowFile != null) {
                // Only accept preferred file if it's compatible with the current working resolution.
                if (flowFileMatchesWorkingResolution(preferredFlowFile)) {
                    chosen = preferredFlowFile;
                }
            }

            if (chosen == null) {
                for (File f : compatibleFiles) {
                    if (flowFileMatchesCurrentSettings(f, flowMethod)) {
                        chosen = f;
                        break;
                    }
                }
            }

            if (chosen == null && !compatibleFiles.isEmpty()) {
                chosen = compatibleFiles.get(0); // Newest compatible
            }

            selectedFlowFile = chosen;
        }

        if (selectedFlowFile == null) {
            setStatus("No cached optical flow found; please compute it first");
            JOptionPane.showMessageDialog(frame,
                "No compatible cached optical flow file was found for the current video/method/resolution.\n\n" +
                "Compute optical flow first (Recalculate).",
                "No Cache Found",
                JOptionPane.WARNING_MESSAGE);
            return;
        }
        
        // Reference to worker for cancellation
        final SwingWorker<Boolean, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            beginCancellationAndWait(
                "Optical flow loading",
                null,
                workerRef[0],
                elapsedTimer,
                progressDialog
            );
            setStatus("Optical flow loading cancelled");
        });
        
        SwingWorker<Boolean, Void> worker = new SwingWorker<Boolean, Void>() {
            private boolean serverWasStarted = false;
            
            @Override
            protected Boolean doInBackground() throws Exception {
                String outputDir = getOutputDirectory();
                
                // Get original video name (not temp compressed file name) for output naming
                String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");

                // Load the cached optical flow file into the engine (fast; no recompute)
                List<String> args = new ArrayList<>();
                args.add("load_flow");
                args.add("--tiff");
                args.add(workingVideoPath);
                appendBatchFrameArgs(args);
                args.add("--flow-path");
                args.add(selectedFlowFile.getAbsolutePath());
                args.add("--flow-method");
                args.add(flowMethod);
                // (Optional context for logs / future-proofing)
                args.add("--output-dir");
                args.add(outputDir);
                args.add("--video-name");
                args.add(videoBaseName);

                serverWasStarted = !isServerRunning();
                JSONObject response = runServerCommand(args);
                System.out.println("[" + flowMethodUpper + "] " + response.optString("message"));
                
                return true;
            }
            
            @Override
            protected void done() {
                serverOperationInProgress = false;
                serverCancellationInProgress = false;
                elapsedTimer.stop();
                progressDialog.dispose();
                
                // If cancelled, don't process results
                if (cancelled.get() || isCancelled()) {
                    return;
                }
                
                try {
                    Boolean success = get();
                    if (success) {
                        opticalFlowComputed = true;
                        events.emit(AnnotationEvents.Type.FLOW_READY, "source", "loaded", "method", getConfiguredFlowMethod());
                        markWorkingClipFlowComputed();
                        setStatus("Optical flow loaded from cache (" + flowMethod + ")");
                        
                        // Enable flow visualization button
                        Component[] components = frame.getContentPane().getComponents();
                        for (Component comp : components) {
                            if (comp instanceof JPanel) {
                                enableFlowVizButton((JPanel) comp);
                            }
                        }
                        
                        String message = serverWasStarted ?
                            "Application initialized and optical flow loaded successfully (" + flowMethod + ")!\n" +
                            "You can now create tracks by clicking on any frame.\n\n" +
                            "Click 'Flow Viz' to view the motion field visualization." :
                            "Optical flow loaded successfully from cache (" + flowMethod + ")!\n" +
                            "You can now create tracks by clicking on any frame.\n\n" +
                            "Click 'Flow Viz' to view the motion field visualization.";
                        
                        JOptionPane.showMessageDialog(frame,
                            message,
                            "Success",
                            JOptionPane.INFORMATION_MESSAGE);
                    }
                } catch (Exception ex) {
                    if (cancelled.get() || isCancelled()) {
                        return;
                    }
                    elapsedTimer.stop();
                    setStatus("Failed to load optical flow: " + ex.getMessage());
                    JOptionPane.showMessageDialog(frame,
                        "Failed to load optical flow:\n" + ex.getMessage() +
                        "\n\nThe cached file may be corrupted. Try recalculating.",
                        "Error",
                        JOptionPane.ERROR_MESSAGE);
                }
            }
        };
        
        workerRef[0] = worker;
        serverCancellationInProgress = false;
        serverOperationInProgress = true;
        worker.execute();
        progressDialog.setVisible(true);
    }

    // Propagate track bidirectionally from seed point at specified frame
    private void propagateTrackRemote(String trackId, int seedX, int seedY, int seedFrame) {
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        if (blockIfServerBusy("Propagate track")) {
            return;
        }
        
        // Check if server is available
        if (!serverAvailable && !isServerRunning()) {
            int choice = JOptionPane.showConfirmDialog(frame,
                "The tracking engine is not running.\n\n" +
                "Would you like to start it now?",
                "Tracking Unavailable",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.QUESTION_MESSAGE);
            if (choice != JOptionPane.YES_OPTION) {
                setStatus("Track propagation cancelled - tracking unavailable");
                return;
            }
            // restartServer returns once the engine is up (or has failed and said so).
            restartServer();
            if (!serverAvailable) {
                return;
            }
        }
        
        setStatus("Propagating track bidirectionally from frame " + (seedFrame + 1) + "...");
        
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Create modal progress dialog with professional dark styling
        final JDialog progressDialog = new JDialog(frame, "Propagating Track", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));
        
        JLabel titleLabel = new JLabel("Propagating Track Bidirectionally", Icons.of(Icons.Kind.ARROW_RIGHT, 18, null), SwingConstants.LEADING);
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        JLabel messageLabel = new JLabel("<html><center><span style='color: #E8EAED;'>Propagating track forward and backward from Frame " + (seedFrame + 1) + "...</span></center></html>");
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(480, 220);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Reference to worker for cancellation
        final SwingWorker<Map<Integer, Point>, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            beginCancellationAndWait(
                "Track propagation",
                () -> {
                    // Undo the entire operation (restores track state including anchors)
                    // This properly reverts the anchor added in handleTrackInitialization
                    undo();
                },
                workerRef[0],
                elapsedTimer,
                progressDialog
            );
            setStatus("Track propagation cancelled");
        });
        
        final int finalSeedFrame = seedFrame;
        final AtomicReference<Integer> anchorTrackSuggestionRef = new AtomicReference<>();
        SwingWorker<Map<Integer, Point>, Void> worker = new SwingWorker<Map<Integer, Point>, Void>() {
            @Override
            protected Map<Integer, Point> doInBackground() throws Exception {
                String outputDir = getOutputDirectory();
                String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");

                // Sent straight to the tracking engine (no script or conda start per step).
                JSONObject req = new JSONObject();
                req.put("command", "propagate_track");
                putCorrectionStyleParams(req);
                req.put("video_path", workingVideoPath);
                putBatchFrameRange(req);
                req.put("output_path", outputDir);
                req.put("video_name", videoBaseName);
                req.put("seed_x", seedX);
                req.put("seed_y", seedY);
                req.put("seed_frame", finalSeedFrame);
                // Blob detection settings for DIS
                req.put("use_blob_detection", Boolean.parseBoolean(config.getProperty("dis.use.blob.detection", "false")));
                req.put("blob_search_radius", Integer.parseInt(config.getProperty("dis.blob.search.radius", "15")));
                req.put("blob_radius", Double.parseDouble(config.getProperty("dis.blob.radius", "5.0")));
                req.put("cache_video", Boolean.parseBoolean(config.getProperty("dis.cache.video", "false")));

                JSONObject resp = sendTrackingServerRequest(req);
                ensureOkResponse(resp);
                anchorTrackSuggestionRef.set(TrackingParameters.suggestedFrame(resp));

                File jsonFile = new File(outputDir, videoBaseName + "_annotations.json");
                return parseAnnotationsJson(jsonFile);
            }
            
            @Override
            protected void done() {
                serverOperationInProgress = false;  // Operation complete
                serverCancellationInProgress = false;
                debugLog("SwingWorker done() called");
                elapsedTimer.stop();
                progressDialog.dispose();
                debugLog("Progress dialog disposed");
                
                // If cancelled, don't process results
                if (cancelled.get() || isCancelled()) {
                    debugLog("Worker was cancelled, returning");
                    return;
                }
                
                try {
                    Map<Integer, Point> points = get();
                    
                    setStatus("Track propagated successfully (" + points.size() + " frames)");
                    
                    trackAnnotations.put(trackId, points);
                    emitTrackUpdated(trackId, "propagation", null, points, System.currentTimeMillis() - startTime, 1);
                    recordAnchorTrackSuggestion(trackId, anchorTrackSuggestionRef.get());
                    if (anchorTrackSuggestion(trackId) != null) {
                        setStatus(withAnchorTrackSuggestion(trackId, lastStatusMessage));
                    }
                    
                    
                    // Mark track as optimized in single-seed mode (it's been propagated successfully)
                    if (!isMultiSeedMode()) {
                        trackOptimized.put(trackId, true);
                    }
                    
                    loadSliceImage();
                    refreshAnnotationList();
                    imageLabel.repaint();
                    
                    if (!tutorialActive()) JOptionPane.showMessageDialog(frame,
                        "Track propagated successfully through " + points.size() + " frames!\n\n" +
                        "• You can now click on any other frame to add corrections.\n" +
                        "• Each correction will optimize the entire track.",
                        "Success",
                        JOptionPane.INFORMATION_MESSAGE);
                } catch (Exception ex) {
                    if (cancelled.get() || isCancelled()) {
                        return;
                    }
                    elapsedTimer.stop();
                    // On error, clean up the state
                    if (trackAnchors.containsKey(trackId)) {
                        trackAnchors.get(trackId).clear();
                    }
                    correctionMode = false;
                    
                    setStatus("Track propagation failed: " + ex.getMessage());
                    JOptionPane.showMessageDialog(frame,
                        "Failed to propagate track:\n" + ex.getMessage(),
                        "Error",
                        JOptionPane.ERROR_MESSAGE);
                    ex.printStackTrace();
                }
            }
        };
        
        workerRef[0] = worker;
        serverCancellationInProgress = false;
        serverOperationInProgress = true;  // Mark operation as in progress
        worker.execute();
        progressDialog.setVisible(true); // Show modal dialog (blocks until worker calls dispose)
    }

    private String getOutputDirectory() {
        String outputDirTemplate = config.getProperty("output.directory", "{VIDEO_DIR}");
        
        if (currentVideoPath == null) {
            return System.getProperty("user.dir");
        }
        
        File videoFile = new File(currentVideoPath);
        String videoDir = videoFile.getParent() != null ? videoFile.getParent() : System.getProperty("user.dir");
        String videoName = videoFile.getName();
        if (videoName.contains(".")) {
            videoName = videoName.substring(0, videoName.lastIndexOf('.'));
        }
        
        String outputDir = outputDirTemplate
            .replace("{VIDEO_DIR}", videoDir)
            .replace("{VIDEO_NAME}", videoName);
        
        return outputDir;
    }

    private void toggleFlowVisualization(JButton toggleButton) {
        if (batchCoordinator.isEnabled() && !batchCoordinator.allowsOpticalFlow()) {
            JOptionPane.showMessageDialog(frame,
                "Switch to a clip to view optical flow.",
                "Clip preview",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        if (flowVisualization == null) {
            // Check if optical flow has been computed
            if (!opticalFlowComputed) {
                JOptionPane.showMessageDialog(frame,
                    "Optical flow has not been computed yet.\n" +
                    "Please compute optical flow first.",
                    "No Optical Flow",
                    JOptionPane.WARNING_MESSAGE);
                return;
            }
            
            // Optical flow exists but visualization hasn't been generated yet
            int vizChoice = JOptionPane.showConfirmDialog(frame,
                "Flow visualization has not been generated yet.\n\n" +
                "Would you like to generate it now?\n" +
                "This creates a colorful representation of the motion field.",
                "Generate Flow Visualization?",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.QUESTION_MESSAGE);
            
            if (vizChoice == JOptionPane.YES_OPTION) {
                generateFlowVisualization();
                
                // After generation, if successful, toggle to show it
                if (flowVisualization != null) {
                    showingFlowViz = true;
                    toggleButton.setText("Video");
                    toggleButton.setToolTipText("Switch to video view");
                    setStatus("Showing optical flow visualization");
                    loadSliceImage();
                }
            }
            return;
        }
        
        // Toggle between video and flow visualization
        showingFlowViz = !showingFlowViz;
        
        if (showingFlowViz) {
            toggleButton.setText("Video");
            toggleButton.setToolTipText("Switch to video view");
            setStatus("Showing optical flow visualization");
        } else {
            toggleButton.setText("Flow Viz");
            toggleButton.setToolTipText("Toggle optical flow visualization");
            setStatus("Showing original video");
        }
        
        loadSliceImage();
    }

    
    
    
    
    

    private void generateFlowVisualization() {
        // Note: We no longer require the flow file to exist on disk.
        // The server can generate visualization from cached flow in memory.
        // This is important for DIS flow which is computed and cached but may not be saved.
        
        if (blockIfServerBusy("Generate flow visualization")) {
            return;
        }
        
        final String flowMethod = getConfiguredFlowMethod();
        setStatus("Generating optical flow visualization (method: " + flowMethod + ")...");
        
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Create modal progress dialog
        final JDialog progressDialog = new JDialog(frame, "Generating Flow Visualization", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel contentPanel = new JPanel(new BorderLayout(12, 12));
        contentPanel.setBackground(PANEL_DARK);
        contentPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 2),
            BorderFactory.createEmptyBorder(24, 28, 24, 28)
        ));
        
        JLabel titleLabel = new JLabel("Generating Flow Visualization", Icons.of(Icons.Kind.PALETTE, 18, null), SwingConstants.LEADING);
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        JLabel messageLabel = new JLabel("<html><center><span style='color: #E8EAED;'>Creating colorized motion field...</span><br>" +
            "<span style='color: #9AA0A6; font-size: 11px;'>Method: " + flowMethod.toUpperCase() + "</span></center></html>");
        messageLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        messageLabel.setForeground(TEXT_SECONDARY);
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(480, 200);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Reference to worker for cancellation
        final SwingWorker<Boolean, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            beginCancellationAndWait(
                "Flow visualization generation",
                null,
                workerRef[0],
                elapsedTimer,
                progressDialog
            );
            setStatus("Flow visualization generation cancelled");
        });
        
        SwingWorker<Boolean, Void> worker = new SwingWorker<Boolean, Void>() {
            private String generatedVizPath = null;
            
            @Override
            protected Boolean doInBackground() throws Exception {
                String outputDir = getOutputDirectory();
                String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");
                // Use forward slash for path separator to be consistent with WSL paths
                String sep = outputDir.contains("/") ? "/" : File.separator;
                // Initial expected path - may be updated based on server response
                generatedVizPath = outputDir + sep + videoBaseName + "_" + flowMethod + "_flow_viz.tif";
                
                List<String> args = new ArrayList<>();
                args.add("visualize_flow");
                args.add("--tiff");
                args.add(workingVideoPath);
                appendBatchFrameArgs(args);
                args.add("--output-dir");
                args.add(outputDir);
                args.add("--video-name");
                args.add(videoBaseName);
                
                JSONObject response = runServerCommand(args);
                String actualOutputPath = response.optString("output_path", "");
                final int exitCode = 0;  // runServerCommand throws on failure
                
                // Use actual output path from server if available
                if (actualOutputPath != null && !actualOutputPath.isEmpty()) {
                    System.out.println("[FlowViz] Server reported output path: " + actualOutputPath);
                    generatedVizPath = actualOutputPath;
                }
                
                // Check if the file exists at the expected path
                if (new File(generatedVizPath).exists()) {
                    return exitCode == 0;
                }
                
                // Fallback: search for any flow_viz file matching the video name
                // This handles cases where the server uses a different method name
                File dirFile = new File(outputDir);
                if (dirFile.isDirectory()) {
                    File[] vizFiles = dirFile.listFiles((dir, name) -> 
                        name.startsWith(videoBaseName) && name.endsWith("_flow_viz.tif"));
                    if (vizFiles != null && vizFiles.length > 0) {
                        // Use the most recently modified visualization file
                        File newest = vizFiles[0];
                        for (File f : vizFiles) {
                            if (f.lastModified() > newest.lastModified()) {
                                newest = f;
                            }
                        }
                        generatedVizPath = newest.getAbsolutePath();
                        System.out.println("[FlowViz] Using found visualization file: " + generatedVizPath);
                        return exitCode == 0;
                    }
                }
                
                return exitCode == 0 && new File(generatedVizPath).exists();
            }
            
            @Override
            protected void done() {
                serverOperationInProgress = false;  // Operation complete
                serverCancellationInProgress = false;
                elapsedTimer.stop();
                progressDialog.dispose();
                
                // If cancelled, don't process results
                if (cancelled.get() || isCancelled()) {
                    return;
                }
                
                try {
                    Boolean success = get();
                    if (success && generatedVizPath != null) {
                        // Load the visualization
                        Opener opener = new Opener();
                        flowVisualization = opener.openImage(generatedVizPath);
                        
                        if (flowVisualization != null) {
                            setStatus("Flow visualization loaded successfully (method: " + flowMethod + ")");
                            // Ensure the Flow Viz button is enabled
                            if (flowVizToggle != null) {
                                flowVizToggle.setEnabled(true);
                            }
                            
                            // Delete the temp visualization file after loading
                            try {
                                File vizFile = new File(generatedVizPath);
                                if (vizFile.exists() && vizFile.delete()) {
                                    System.out.println("[FlowViz] Cleaned up temp file: " + generatedVizPath);
                                }
                            } catch (Exception cleanupEx) {
                                System.err.println("[FlowViz] Failed to clean up temp file: " + cleanupEx.getMessage());
                            }
                        } else {
                            setStatus("Failed to load flow visualization");
                        }
                    } else {
                        setStatus("Failed to generate flow visualization");
                        JOptionPane.showMessageDialog(frame,
                            "Failed to generate flow visualization.\n" +
                            "Check the console for details.",
                            "Visualization Error",
                            JOptionPane.ERROR_MESSAGE);
                    }
                } catch (Exception e) {
                    if (cancelled.get() || isCancelled()) {
                        return;
                    }
                    setStatus("Error generating flow visualization: " + e.getMessage());
                    e.printStackTrace();
                }
            }
        };
        
        workerRef[0] = worker;
        serverCancellationInProgress = false;
        serverOperationInProgress = true;  // Mark operation as in progress
        worker.execute();
        progressDialog.setVisible(true);
    }

    private void enableFlowVizButton(JPanel panel) {
        // Use direct reference if available (preferred)
        if (flowVizToggle != null) {
            flowVizToggle.setEnabled(true);
            return;
        }
        // Fallback to recursive search
        for (Component comp : panel.getComponents()) {
            if (comp instanceof JButton) {
                JButton btn = (JButton) comp;
                if (btn.getText().contains("Flow Viz") || btn.getText().contains("Video")) {
                    btn.setEnabled(true);
                    return;
                }
            } else if (comp instanceof JPanel) {
                enableFlowVizButton((JPanel) comp);
            } else if (comp instanceof JScrollPane) {
                // Handle scroll panes (the control panel is wrapped in one)
                JScrollPane scrollPane = (JScrollPane) comp;
                Component view = scrollPane.getViewport().getView();
                if (view instanceof JPanel) {
                    enableFlowVizButton((JPanel) view);
                }
            }
        }
    }

    private void recalculateOpticalFlow() {
        if (batchCoordinator.isEnabled() && !batchCoordinator.allowsOpticalFlow()) {
            JOptionPane.showMessageDialog(frame,
                "Switch to a clip to compute or load optical flow.",
                "Clip preview",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        String flowMethod = getConfiguredFlowMethod();
        java.util.List<File> allCachedFiles = findCachedFlowFiles(currentVideoPath, flowMethod);
        
        // CRITICAL: Filter by resolution to prevent using wrong-resolution flow data
        java.util.List<File> cachedFiles = filterFlowFilesByResolution(allCachedFiles);
        int incompatibleCount = allCachedFiles.size() - cachedFiles.size();
        
        if (!cachedFiles.isEmpty()) {
            // Find if any file matches current settings
            File matchingFile = null;
            for (File f : cachedFiles) {
                if (flowFileMatchesCurrentSettings(f, flowMethod)) {
                    matchingFile = f;
                    break;
                }
            }
            
            // Build informative message
            StringBuilder message = new StringBuilder();
            message.append("Optical flow files exist for this video.\n\n");
            message.append("Current method: ").append(flowMethod.toUpperCase());
            if (imp != null) {
                message.append(" | Working resolution: ").append(imp.getWidth()).append("x").append(imp.getHeight());
            }
            message.append("\nFound ").append(cachedFiles.size()).append(" compatible cached file(s):\n\n");
            
            for (int i = 0; i < Math.min(cachedFiles.size(), 5); i++) {
                File f = cachedFiles.get(i);
                boolean isMatch = flowFileMatchesCurrentSettings(f, flowMethod);
                message.append(isMatch ? "  ► " : "  • ");
                message.append(describeFlowFile(f, flowMethod));
                if (isMatch) {
                    message.append(" ← matches current settings");
                }
                message.append("\n");
            }
            if (cachedFiles.size() > 5) {
                message.append("  ... and ").append(cachedFiles.size() - 5).append(" more\n");
            }
            
            if (incompatibleCount > 0) {
                message.append("\nNote: ").append(incompatibleCount).append(" cached file(s) ignored (different resolution)\n");
            }
            
            message.append("\n");
            if (matchingFile != null) {
                message.append("A cached file matches your current settings.\n");
            } else {
                message.append("No cached file matches your current settings.\n");
            }
            message.append("\nLoad Existing: Use cached file (fast)\n");
            message.append("Recalculate: Compute with current settings (creates new file)");
            
            String[] options = {"Load Existing", "Recalculate", "Cancel"};
            int choice = JOptionPane.showOptionDialog(
                frame,
                message.toString(),
                "Optical Flow Available",
                JOptionPane.YES_NO_CANCEL_OPTION,
                JOptionPane.QUESTION_MESSAGE,
                null,
                options,
                matchingFile != null ? options[0] : options[1]
            );
            
            if (choice == 0) { // Load Existing
                // If multiple files available, let user choose; otherwise use best match
                File fileToLoad;
                if (cachedFiles.size() > 1) {
                    fileToLoad = showFlowFileSelectionDialog(cachedFiles, flowMethod, matchingFile);
                    if (fileToLoad == null) {
                        return; // User cancelled selection
                    }
                } else {
                    fileToLoad = (matchingFile != null) ? matchingFile : cachedFiles.get(0);
                }
                loadExistingOpticalFlow(fileToLoad);
            } else if (choice == 1) { // Recalculate
                int confirmResult = JOptionPane.showConfirmDialog(frame,
                    "This will compute a new optical flow file with current settings.\n" +
                    "Existing files will NOT be deleted (new file will have different name).\n\n" +
                    "Continue?",
                    "Confirm Computation",
                    JOptionPane.YES_NO_OPTION,
                    JOptionPane.WARNING_MESSAGE);
                
                if (confirmResult == JOptionPane.YES_OPTION) {
                    opticalFlowComputed = false;
                    computeOpticalFlowRemote(true);
                }
            }
            // choice == 2 or CLOSED_OPTION: Cancel
        } else {
            // No existing optical flow file, just compute
            int result = JOptionPane.showConfirmDialog(frame,
                "This will compute the optical flow for this video.\n" +
                "Current method: " + flowMethod.toUpperCase() + "\n\n" +
                "This may take a few minutes depending on video size.\n\n" +
                "Continue?",
                "Compute Optical Flow",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.QUESTION_MESSAGE);
            
            if (result == JOptionPane.YES_OPTION) {
                opticalFlowComputed = false;
                computeOpticalFlowRemote();
            }
        }
    }

    private void switchFlowMethod() {
        if (batchCoordinator.isEnabled() && !batchCoordinator.allowsOpticalFlow()) {
            JOptionPane.showMessageDialog(frame,
                "Switch to a clip before changing the optical flow method.",
                "Clip preview",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        if (currentVideoPath == null || imp == null) {
            JOptionPane.showMessageDialog(frame,
                "No video loaded.",
                "Error",
                JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        String outputDir = getOutputDirectory();
        String videoName = new File(currentVideoPath).getName();
        String baseName = videoName.replaceFirst("\\.[^.]+$", "");
        String currentMethod = getConfiguredFlowMethod();
        
        File dir = new File(outputDir);
        int workingWidth = imp.getWidth();
        int workingHeight = imp.getHeight();
        boolean isCompressed = (scaleFactorX != 1.0 || scaleFactorY != 1.0);
        
        // Check which flow files exist using pattern matching
        // CRITICAL: Filter by resolution to prevent using wrong-resolution flow data
        String[] methods = {"dis", "dis_fast"};
        java.util.List<String> availableMethods = new java.util.ArrayList<>();
        java.util.Map<String, java.util.List<File>> methodFiles = new java.util.HashMap<>();
        int totalIncompatible = 0;
        
        for (String method : methods) {
            java.util.List<File> allFiles = findCachedFlowFiles(currentVideoPath, method);
            java.util.List<File> compatibleFiles = filterFlowFilesByResolution(allFiles);
            totalIncompatible += (allFiles.size() - compatibleFiles.size());
            
            if (!compatibleFiles.isEmpty()) {
                availableMethods.add(method);
                methodFiles.put(method, compatibleFiles);
            }
        }
        
        if (availableMethods.isEmpty()) {
            StringBuilder errorMsg = new StringBuilder();
            errorMsg.append("No compatible optical flow files found for this video.\n\n");
            errorMsg.append("Working resolution: ").append(workingWidth).append("x").append(workingHeight).append("\n");
            if (totalIncompatible > 0) {
                errorMsg.append("\nNote: found ").append(totalIncompatible).append(" cached file(s) at DIFFERENT resolution(s).\n");
                errorMsg.append("These cannot be used - resolution must match exactly.");
            }
            errorMsg.append("\n\nUse 'Recalculate Optical Flow' to compute one at the current resolution.");
            
            JOptionPane.showMessageDialog(frame,
                errorMsg.toString(),
                "No Compatible Flow Files",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        // Build selection dialog with file details
        StringBuilder message = new StringBuilder();
        message.append("Available optical flow files for this video:\n");
        message.append("Working resolution: ").append(workingWidth).append("x").append(workingHeight).append("\n\n");
        
        for (String method : availableMethods) {
            String marker = method.equals(currentMethod) ? " ← current" : "";
            java.util.List<File> files = methodFiles.get(method);
            message.append("  • ").append(method.toUpperCase()).append(marker);
            if (files.size() == 1) {
                message.append(" (").append(files.get(0).getName()).append(")");
            } else {
                message.append(" (").append(files.size()).append(" files)");
            }
            message.append("\n");
        }
        
        if (totalIncompatible > 0) {
            message.append("\nNote: ").append(totalIncompatible).append(" cached file(s) ignored (different resolution)\n");
        }
        
        message.append("\nCurrent method: ").append(currentMethod.toUpperCase());
        message.append("\n\nSelect a method to switch to:");
        
        String[] options = availableMethods.toArray(new String[0]);
        for (int i = 0; i < options.length; i++) {
            options[i] = options[i].toUpperCase();
        }
        
        String selected = (String) JOptionPane.showInputDialog(
            frame,
            message.toString(),
            "Switch Flow Method",
            JOptionPane.QUESTION_MESSAGE,
            null,
            options,
            currentMethod.toUpperCase()
        );
        
        if (selected == null) {
            return; // User cancelled
        }
        
        String selectedMethod = selected.toLowerCase();
        
        if (selectedMethod.equals(currentMethod)) {
            setStatus("Already using " + selectedMethod.toUpperCase() + " flow method");
            return;
        }
        
        // CRITICAL: Clear flow visualization FIRST before any other operations
        // This frees memory and switches user back to video view immediately
        clearFlowVisualizationAndSwitchToVideo();
        
        // Update configuration
        config.setProperty("flow.method", selectedMethod);
        
        saveConfig();
        
        // Free the previous flow cache before loading new flow
        clearMemoryBeforeSwitch();
        
        // CRITICAL: Actually load the new flow into the server's memory cache
        // Without this, tracking would still use the old flow field
        final String finalSelectedMethod = selectedMethod;
        setStatus("Loading " + selectedMethod.toUpperCase() + " flow into server...");
        
        SwingWorker<Boolean, Void> loadWorker = new SwingWorker<Boolean, Void>() {
            @Override
            protected Boolean doInBackground() throws Exception {
                return loadFlowIntoServer(finalSelectedMethod);
            }
            
            @Override
            protected void done() {
                try {
                    Boolean success = get();
                    if (success) {
                        opticalFlowComputed = true;
                        markWorkingClipFlowComputed();
                        setStatus("Switched to " + finalSelectedMethod.toUpperCase() + " flow method");
                        
                        // IMPORTANT: Clear cached data from the previous flow field
                        // This ensures tracks created with the new flow are consistent
                        // We do this AFTER successful load so cancel can revert without data loss
                        clearFlowDependentCaches();
                        
                        // Notify user of successful switch (no auto-prompt for visualization)
                        JOptionPane.showMessageDialog(frame,
                            "Switched to " + finalSelectedMethod.toUpperCase() + " flow method.\n\n" +
                            "The new flow field is now active for tracking.\n" +
                            "Note: Existing tracks may not align perfectly with the new flow.\n\n" +
                            "Click 'Flow Viz' to view the motion field visualization.",
                            "Flow Method Changed",
                            JOptionPane.INFORMATION_MESSAGE);
                    } else {
                        // Revert the config change on failure
                        config.setProperty("flow.method", currentMethod);
                        setStatus("Failed to load " + finalSelectedMethod.toUpperCase() + " flow");
                        JOptionPane.showMessageDialog(frame,
                            "Failed to load the selected flow into the server.\n" +
                            "Reverting to previous flow method: " + currentMethod.toUpperCase() + "\n\n" +
                            "Try reloading the video or restarting the server.",
                            "Warning",
                            JOptionPane.WARNING_MESSAGE);
                    }
                } catch (Exception ex) {
                    // Revert on exception too
                    config.setProperty("flow.method", currentMethod);
                    setStatus("Error switching flow: " + ex.getMessage());
                }
            }
        };
        loadWorker.execute();
    }
    
    /**
     * Clear the flow visualization and switch back to video view if needed.
     * This properly disposes the ImagePlus to free memory.
     * 
     * Called when:
     * - Switching optical flow methods
     * - Recalculating optical flow
     * - Loading a different flow file
     */
    private void clearFlowVisualizationAndSwitchToVideo() {
        // Properly dispose the flow visualization ImagePlus to free memory
        if (flowVisualization != null) {
            try {
                flowVisualization.close();
            } catch (Exception e) {
                // Ignore close errors - may already be disposed
            }
            flowVisualization = null;
            System.out.println("[FlowViz] Cleared flow visualization from memory");
        }
        
        // If currently showing flow visualization, switch back to video view
        if (showingFlowViz) {
            showingFlowViz = false;
            if (flowVizToggle != null) {
                flowVizToggle.setText("Flow Viz");
                flowVizToggle.setToolTipText("Toggle optical flow visualization");
            }
            // Refresh the display to show video instead
            loadSliceImage();
            imageLabel.repaint();
            System.out.println("[FlowViz] Switched back to video view");
        }
    }
    
    /**
     * Clear caches that depend on the currently loaded optical flow.
     * Called when switching flow methods to ensure consistency.
     */
    private void clearFlowDependentCaches() {
        // Clear the flow visualization and switch to video view
        clearFlowVisualizationAndSwitchToVideo();
        
        // Note: We do NOT clear tracks as they may still be useful for reference
        // The user can manually delete tracks if desired
        
        // Refresh the display (in case showingFlowViz was already false)
        loadSliceImage();
        imageLabel.repaint();
        
        System.out.println("[FlowSwitch] Cleared flow-dependent caches");
    }
    
    /**
     * Load a specific flow method's cached file into the server's memory.
     * This is necessary when switching flow methods to ensure tracking uses the correct flow field.
     */
    private boolean loadFlowIntoServer(String flowMethod) {
        try {
            String outputDir = getOutputDirectory();
            String videoBaseName = new File(currentVideoPath).getName().replaceFirst("\\.[^.]+$", "");
            java.util.List<File> cached = filterFlowFilesByResolution(
                findCachedFlowFiles(currentVideoPath, flowMethod));
            File preferred = cached.isEmpty() ? null : cached.get(0);
            
            List<String> args = new ArrayList<>();
            args.add("load_flow");
            args.add("--tiff");
            args.add(workingVideoPath);
            appendBatchFrameArgs(args);
            if (preferred != null) {
                args.add("--flow-path");
                args.add(preferred.getAbsolutePath());
            }
            args.add("--output-dir");
            args.add(outputDir);
            args.add("--flow-method");
            args.add(flowMethod);
            args.add("--video-name");
            args.add(videoBaseName);  // Pass original video name for pattern matching
            
            JSONObject response = runServerCommand(args);
            System.out.println("[SwitchFlow] " + response.optString("message"));
            return true;
        } catch (Exception e) {
            System.err.println("Error loading flow into server: " + e.getMessage());
            return false;
        }
    }

    private void editConfiguration() {
        JDialog configDialog = new JDialog(frame, "Edit Configuration", true);
        configDialog.setLayout(new BorderLayout(10, 10));
        configDialog.getContentPane().setBackground(SECONDARY_DARK);
        
        JPanel mainPanel = new JPanel();
        mainPanel.setLayout(new BoxLayout(mainPanel, BoxLayout.Y_AXIS));
        mainPanel.setBackground(SECONDARY_DARK);
        mainPanel.setBorder(BorderFactory.createEmptyBorder(15, 20, 15, 20));
        
        // =====================================================================
        // SECTION 1: Environment Settings (Collapsible)
        // =====================================================================
        JPanel envSection = createCollapsibleSection("Environment Settings", true);
        JPanel envContent = (JPanel) ((BorderLayout) envSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        GridBagConstraints egbc = new GridBagConstraints();
        egbc.insets = new Insets(4, 4, 4, 4);
        egbc.fill = GridBagConstraints.HORIZONTAL;
        egbc.anchor = GridBagConstraints.WEST;
        int erow = 0;
        
        // Bash script path
        egbc.gridx = 0; egbc.gridy = erow; egbc.weightx = 0.3;
        envContent.add(createConfigLabel("Bash Script Path:"), egbc);
        egbc.gridx = 1; egbc.weightx = 0.7;
        JTextField bashScriptField = createConfigTextField(config.getProperty("bash.script.path", ""), 25);
        JPanel bashScriptPanel = createPathFieldWithBrowse(bashScriptField, configDialog, false, 
            new String[]{"Shell Scripts", "sh", "bash"}, "Select Bash Script");
        envContent.add(bashScriptPanel, egbc);
        erow++;
        
        // Conda environment
        egbc.gridx = 0; egbc.gridy = erow; egbc.weightx = 0.3;
        envContent.add(createConfigLabel("Conda Environment:"), egbc);
        egbc.gridx = 1; egbc.weightx = 0.7;
        JTextField condaEnvField = createConfigTextField(config.getProperty("local.conda.env", "ripple-env"), 30);
        envContent.add(condaEnvField, egbc);
        erow++;
        
        // Socket path (Unix domain socket for IPC)
        egbc.gridx = 0; egbc.gridy = erow; egbc.weightx = 0.3;
        JLabel socketLabel = createConfigLabel("Socket Path:");
        socketLabel.setToolTipText("<html>Unix domain socket path for internal communication.<br>" +
            "Change this if you run multiple instances or have permission issues.</html>");
        envContent.add(socketLabel, egbc);
        egbc.gridx = 1; egbc.weightx = 0.7;
        JTextField socketPathField = createConfigTextField(config.getProperty("local.socket.path", "/tmp/ripple-env.sock"), 25);
        JPanel socketPathPanel = createPathFieldWithBrowse(socketPathField, configDialog, true, null, "Select Socket Location");
        envContent.add(socketPathPanel, egbc);
        erow++;
        
        // Output directory
        egbc.gridx = 0; egbc.gridy = erow; egbc.weightx = 0.3;
        JLabel outputLabel = createConfigLabel("Output Directory:");
        outputLabel.setToolTipText("<html>Output directory for annotations and flow files.<br>" +
            "Use {VIDEO_DIR} to save in the same folder as the video.<br>" +
            "Use {VIDEO_NAME} to include the video name in the path.</html>");
        envContent.add(outputLabel, egbc);
        egbc.gridx = 1; egbc.weightx = 0.7;
        JTextField outputField = createConfigTextField(config.getProperty("output.directory", "{VIDEO_DIR}"), 25);
        JPanel outputPanel = createPathFieldWithBrowse(outputField, configDialog, true, null, "Select Output Directory");
        envContent.add(outputPanel, egbc);
        erow++;
        
        // Cache optical flow to disk checkbox
        egbc.gridx = 0; egbc.gridy = erow; egbc.gridwidth = 2; egbc.weightx = 1.0;
        JCheckBox cacheFlowCheckbox = new JCheckBox("Cache optical flow files to disk (.npz)");
        cacheFlowCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cacheFlowCheckbox.setForeground(TEXT_PRIMARY);
        cacheFlowCheckbox.setBackground(PANEL_DARK);
        cacheFlowCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("cache.flow.to.disk", "false")));
        cacheFlowCheckbox.setToolTipText("<html>When enabled, computed optical flow fields will be saved to disk<br>" +
            "as .npz files for faster loading on subsequent runs.<br>" +
            "Disable to reduce disk writes if you don't need caching.</html>");
        envContent.add(cacheFlowCheckbox, egbc);
        egbc.gridwidth = 1;
        erow++;
        
        mainPanel.add(envSection);
        mainPanel.add(Box.createVerticalStrut(10));
        
        // =====================================================================
        // SECTION 2: Optical Flow Settings (Always visible, controls sub-panels)
        // =====================================================================
        JPanel flowSection = createCollapsibleSection("Optical Flow Settings", true);
        JPanel flowContent = (JPanel) ((BorderLayout) flowSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        GridBagConstraints fgbc = new GridBagConstraints();
        fgbc.insets = new Insets(4, 4, 4, 4);
        fgbc.fill = GridBagConstraints.HORIZONTAL;
        fgbc.anchor = GridBagConstraints.WEST;
        int frow = 0;
        
        // Optical flow method selector
        fgbc.gridx = 0; fgbc.gridy = frow; fgbc.weightx = 0.3;
        JLabel flowMethodLabel = createConfigLabel("Flow Method:");
        flowMethodLabel.setToolTipText("<html>How motion between frames is measured.<br>" +
            "<b>dis:</b> DIS optical flow (OpenCV), with the Downsample factor below.<br>" +
            "<b>dis_fast:</b> DIS Ultrafast preset, always at full resolution.</html>");
        flowContent.add(flowMethodLabel, fgbc);
        fgbc.gridx = 1; fgbc.weightx = 0.7;
        String[] advFlowMethods = {"dis", "dis_fast"};
        JComboBox<String> flowMethodCombo = createConfigComboBox(advFlowMethods);
        flowMethodCombo.setSelectedItem(getConfiguredFlowMethod()); // Use normalized method name
        flowContent.add(flowMethodCombo, fgbc);
        frow++;
        
        // --- DIS Settings Panel (shown when dis is selected) ---
        fgbc.gridx = 0; fgbc.gridy = frow; fgbc.gridwidth = 2;
        JPanel disPanel = new JPanel(new GridBagLayout());
        disPanel.setBackground(PANEL_DARK);
        disPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createTitledBorder(
                BorderFactory.createLineBorder(BORDER_DARK),
                "DIS Settings (OpenCV CPU-based)",
                javax.swing.border.TitledBorder.DEFAULT_JUSTIFICATION,
                javax.swing.border.TitledBorder.DEFAULT_POSITION,
                new Font("Segoe UI", Font.BOLD, 11),
                TEXT_SECONDARY
            ),
            BorderFactory.createEmptyBorder(6, 8, 6, 8)
        ));
        GridBagConstraints dgbc = new GridBagConstraints();
        dgbc.insets = new Insets(4, 4, 4, 4);
        dgbc.fill = GridBagConstraints.HORIZONTAL;
        
        // Downsample factor
        dgbc.gridx = 0; dgbc.gridy = 0; dgbc.weightx = 0.4;
        JLabel dsLabel = createConfigLabel("Downsample Factor:");
        dsLabel.setToolTipText("<html>Factor to downsample the image before computing flow.<br>" +
            "Higher values = faster computation but less accuracy.<br>" +
            "<b>1:</b> Full resolution (slowest, most accurate)<br>" +
            "<b>2:</b> Half resolution (recommended)<br>" +
            "<b>4:</b> Quarter resolution (fastest)</html>");
        disPanel.add(dsLabel, dgbc);
        dgbc.gridx = 1; dgbc.weightx = 0.6;
        JSpinner disDownsampleSpinner = new JSpinner(new SpinnerNumberModel(
            Integer.parseInt(config.getProperty("dis.downsample.factor", "2")), 1, 8, 1));
        disDownsampleSpinner.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        ((JSpinner.DefaultEditor) disDownsampleSpinner.getEditor()).getTextField().setBackground(PANEL_DARK);
        ((JSpinner.DefaultEditor) disDownsampleSpinner.getEditor()).getTextField().setForeground(TEXT_PRIMARY);
        disPanel.add(disDownsampleSpinner, dgbc);
        
        // Blob Detection Checkbox
        dgbc.gridx = 0; dgbc.gridy = 1; dgbc.gridwidth = 2;
        JCheckBox disBlobDetectionCheckbox = new JCheckBox("Use Blob Detection for Rough Track");
        disBlobDetectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("dis.use.blob.detection", "false")));
        disBlobDetectionCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        disBlobDetectionCheckbox.setBackground(PANEL_DARK);
        disBlobDetectionCheckbox.setForeground(TEXT_PRIMARY);
        disBlobDetectionCheckbox.setToolTipText("<html>When enabled, rough track propagation uses optical flow<br>" +
            "+ blob detection for more accurate tracking of bright objects.<br>" +
            "Combines flow prediction with local blob search.</html>");
        disPanel.add(disBlobDetectionCheckbox, dgbc);
        
        // Blob Detection Parameters Panel (shown when checkbox is checked)
        dgbc.gridx = 0; dgbc.gridy = 2; dgbc.gridwidth = 2;
        JPanel blobParamsPanel = new JPanel(new GridBagLayout());
        blobParamsPanel.setBackground(PANEL_DARK);
        blobParamsPanel.setBorder(BorderFactory.createEmptyBorder(4, 20, 4, 4));
        GridBagConstraints bgbc = new GridBagConstraints();
        bgbc.insets = new Insets(2, 4, 2, 4);
        bgbc.fill = GridBagConstraints.HORIZONTAL;
        
        // Search Radius
        bgbc.gridx = 0; bgbc.gridy = 0; bgbc.weightx = 0.5;
        JLabel searchRadiusLabel = createConfigLabel("Search Radius (px):");
        searchRadiusLabel.setToolTipText("<html>Radius in pixels around the flow-predicted position to search for blobs.<br>" +
            "Smaller values help separate nearby structures but require less frame-to-frame motion.<br>" +
            "Larger values tolerate bigger displacements but may snap to the wrong neighbor.</html>");
        blobParamsPanel.add(searchRadiusLabel, bgbc);
        bgbc.gridx = 1; bgbc.weightx = 0.5;
        int blobSearchRadiusDefault = TrackingParameters.validateBlobSearchRadiusPixels(
            config.getProperty("dis.blob.search.radius", String.valueOf((int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS)),
            (int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS);
        JSpinner disBlobSearchRadiusSpinner = new JSpinner(new SpinnerNumberModel(
            blobSearchRadiusDefault,
            (int) TrackingParameters.MIN_BLOB_SEARCH_RADIUS,
            (int) TrackingParameters.MAX_BLOB_SEARCH_RADIUS,
            1));
        disBlobSearchRadiusSpinner.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        ((JSpinner.DefaultEditor) disBlobSearchRadiusSpinner.getEditor()).getTextField().setBackground(PANEL_DARK);
        ((JSpinner.DefaultEditor) disBlobSearchRadiusSpinner.getEditor()).getTextField().setForeground(TEXT_PRIMARY);
        blobParamsPanel.add(disBlobSearchRadiusSpinner, bgbc);
        
        // Blob Radius
        bgbc.gridx = 0; bgbc.gridy = 1; bgbc.weightx = 0.5;
        JLabel blobRadiusLabel = createConfigLabel("Blob Radius (px):");
        blobRadiusLabel.setToolTipText("<html>Expected radius of the blob/object being tracked.<br>" +
            "Should match the approximate size of the tracked object.</html>");
        blobParamsPanel.add(blobRadiusLabel, bgbc);
        bgbc.gridx = 1; bgbc.weightx = 0.5;
        JSpinner disBlobRadiusSpinner = new JSpinner(new SpinnerNumberModel(
            Double.parseDouble(config.getProperty("dis.blob.radius", "5.0")), 1.0, 50.0, 0.5));
        disBlobRadiusSpinner.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        ((JSpinner.DefaultEditor) disBlobRadiusSpinner.getEditor()).getTextField().setBackground(PANEL_DARK);
        ((JSpinner.DefaultEditor) disBlobRadiusSpinner.getEditor()).getTextField().setForeground(TEXT_PRIMARY);
        blobParamsPanel.add(disBlobRadiusSpinner, bgbc);
        
        disPanel.add(blobParamsPanel, dgbc);
        
        // Show/hide blob params based on checkbox
        blobParamsPanel.setVisible(disBlobDetectionCheckbox.isSelected());
        disBlobDetectionCheckbox.addActionListener(e -> {
            blobParamsPanel.setVisible(disBlobDetectionCheckbox.isSelected());
            disPanel.revalidate();
            disPanel.repaint();
        });
        
        // Advanced section
        dgbc.gridx = 0; dgbc.gridy = 3; dgbc.gridwidth = 2;
        JPanel disAdvancedPanel = new JPanel(new GridBagLayout());
        disAdvancedPanel.setBackground(PANEL_DARK);
        disAdvancedPanel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createTitledBorder(
                BorderFactory.createLineBorder(BORDER_DARK),
                "Advanced",
                javax.swing.border.TitledBorder.DEFAULT_JUSTIFICATION,
                javax.swing.border.TitledBorder.DEFAULT_POSITION,
                new Font("Segoe UI", Font.PLAIN, 10),
                TEXT_SECONDARY
            ),
            BorderFactory.createEmptyBorder(2, 4, 2, 4)
        ));
        GridBagConstraints agbc = new GridBagConstraints();
        agbc.insets = new Insets(2, 4, 2, 4);
        agbc.fill = GridBagConstraints.HORIZONTAL;
        agbc.gridx = 0; agbc.gridy = 0; agbc.gridwidth = 2;
        
        JCheckBox disCacheVideoCheckbox = new JCheckBox("Cache video in memory for blob detection");
        disCacheVideoCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("dis.cache.video", "false")));
        disCacheVideoCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        disCacheVideoCheckbox.setBackground(PANEL_DARK);
        disCacheVideoCheckbox.setForeground(TEXT_PRIMARY);
        disCacheVideoCheckbox.setToolTipText("<html>When enabled, keeps the video in memory between blob detection calls.<br>" +
            "<b>Pros:</b> Faster repeated operations (avoids reloading AVI/TIFF each time)<br>" +
            "<b>Cons:</b> Uses more memory (up to ~1GB for large videos)<br>" +
            "Recommended for intensive blob-assisted tracking sessions.</html>");
        disAdvancedPanel.add(disCacheVideoCheckbox, agbc);
        
        disPanel.add(disAdvancedPanel, dgbc);
        
        // Info label
        dgbc.gridx = 0; dgbc.gridy = 4; dgbc.gridwidth = 2;
        JLabel disInfoLabel = createConfigLabel("<html><i>DIS uses OpenCV's Dense Inverse Search algorithm.<br>" +
            "Fast CPU-based method, good for general motion tracking.</i></html>");
        disInfoLabel.setForeground(TEXT_SECONDARY);
        disPanel.add(disInfoLabel, dgbc);
        dgbc.gridwidth = 1;
        
        flowContent.add(disPanel, fgbc);
        frow++;
        fgbc.gridwidth = 1;
        
        // The DIS settings apply to "dis" only (DIS Ultrafast has none)
        Runnable updateFlowPanelVisibility = () -> {
            disPanel.setVisible("dis".equals(flowMethodCombo.getSelectedItem()));
            configDialog.pack();
        };
        flowMethodCombo.addActionListener(e -> updateFlowPanelVisibility.run());
        updateFlowPanelVisibility.run();
        
        // Auto compute checkbox
        fgbc.gridx = 0; fgbc.gridy = frow; fgbc.gridwidth = 2;
        JCheckBox autoComputeCheck = createStyledCheckbox("Auto-prompt to compute optical flow on video load");
        autoComputeCheck.setSelected(Boolean.parseBoolean(config.getProperty("auto.compute.optical.flow", "true")));
        flowContent.add(autoComputeCheck, fgbc);
        
        mainPanel.add(flowSection);
        mainPanel.add(Box.createVerticalStrut(10));
        
        // =====================================================================
        // SECTION 3: Tracking Settings (Collapsible)
        // =====================================================================
        JPanel trackSection = createCollapsibleSection("Tracking Settings", true);
        JPanel trackContent = (JPanel) ((BorderLayout) trackSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        GridBagConstraints trgbc = new GridBagConstraints();
        trgbc.insets = new Insets(4, 4, 4, 4);
        trgbc.fill = GridBagConstraints.HORIZONTAL;
        trgbc.anchor = GridBagConstraints.WEST;
        int trow = 0;
        
        // Tracking mode
        trgbc.gridx = 0; trgbc.gridy = trow; trgbc.weightx = 0.3;
        trackContent.add(createConfigLabel("Tracking Mode:"), trgbc);
        trgbc.gridx = 1; trgbc.weightx = 0.7;
        JComboBox<String> trackingModeCombo = createConfigComboBox(new String[]{"single-seed", "multi-seed"});
        trackingModeCombo.setSelectedItem(config.getProperty("tracking.mode", "single-seed"));
        trackContent.add(trackingModeCombo, trgbc);
        trow++;
        
        // Local Correction Mode
        trgbc.gridx = 0; trgbc.gridy = trow; trgbc.gridwidth = 2;
        JCheckBox localCorrectionCheckbox = new JCheckBox("Use Local Correction Mode");
        localCorrectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("correction.local.mode", "false")));
        localCorrectionCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        localCorrectionCheckbox.setBackground(PANEL_DARK);
        localCorrectionCheckbox.setForeground(TEXT_PRIMARY);
        localCorrectionCheckbox.setToolTipText("<html>When enabled, corrections only affect a local window around the correction point.<br>" +
            "Existing track positions at window boundaries act as virtual anchors.<br>" +
            "This preserves the rest of the track and is useful for minor fixes.</html>");
        trackContent.add(localCorrectionCheckbox, trgbc);
        trgbc.gridwidth = 1;
        trow++;
        
        // Local Correction Window Size
        trgbc.gridx = 0; trgbc.gridy = trow; trgbc.weightx = 0.3;
        JLabel windowLabel = createConfigLabel("Correction Window (frames):");
        windowLabel.setToolTipText("<html>Total number of frames affected by a local correction.<br>" +
            "Must be an odd number (for example 11 means ±5 frames around the correction).<br>" +
            "Even values are rounded up to the next odd number.</html>");
        trackContent.add(windowLabel, trgbc);
        trgbc.gridx = 1; trgbc.weightx = 0.7;
        JPanel windowPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 0));
        windowPanel.setBackground(PANEL_DARK);
        int localWindowMax = TrackingParameters.getLocalWindowMaximum(getVideoFrameCount(selectedTrackId));
        int localWindowDefault = TrackingParameters.normalizeLocalWindow(
            config.getProperty("correction.local.window", String.valueOf(TrackingParameters.DEFAULT_LOCAL_WINDOW)),
            localWindowMax,
            TrackingParameters.DEFAULT_LOCAL_WINDOW);
        JSpinner localWindowSpinner = new JSpinner(new SpinnerNumberModel(
            localWindowDefault, TrackingParameters.MIN_LOCAL_WINDOW, localWindowMax, 2));
        localWindowSpinner.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        ((JSpinner.DefaultEditor) localWindowSpinner.getEditor()).getTextField().setBackground(PANEL_DARK);
        ((JSpinner.DefaultEditor) localWindowSpinner.getEditor()).getTextField().setForeground(TEXT_PRIMARY);
        windowPanel.add(localWindowSpinner);
        JLabel framesLabel = createConfigLabel("frames");
        framesLabel.setForeground(TEXT_SECONDARY);
        windowPanel.add(framesLabel);
        trackContent.add(windowPanel, trgbc);
        trow++;
        
        // Show/hide window spinner based on checkbox
        windowLabel.setEnabled(localCorrectionCheckbox.isSelected());
        localWindowSpinner.setEnabled(localCorrectionCheckbox.isSelected());
        localCorrectionCheckbox.addActionListener(e -> {
            windowLabel.setEnabled(localCorrectionCheckbox.isSelected());
            localWindowSpinner.setEnabled(localCorrectionCheckbox.isSelected());
        });
        
        mainPanel.add(trackSection);
        mainPanel.add(Box.createVerticalStrut(10));
        
        // =====================================================================
        // SCROLL PANE AND BUTTONS
        // =====================================================================
        JScrollPane scrollPane = new JScrollPane(mainPanel);
        scrollPane.setBorder(null);
        scrollPane.getViewport().setBackground(SECONDARY_DARK);
        scrollPane.setVerticalScrollBarPolicy(JScrollPane.VERTICAL_SCROLLBAR_AS_NEEDED);
        scrollPane.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_AS_NEEDED);
        styleScrollPane(scrollPane);
        configDialog.add(scrollPane, BorderLayout.CENTER);
        
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 12, 12));
        buttonPanel.setBackground(PANEL_DARK);
        buttonPanel.setBorder(BorderFactory.createMatteBorder(1, 0, 0, 0, BORDER_DARK));
        
        JButton saveButton = createAccentButton("Save", null);
        JButton cancelButton = createStyledButton("Cancel");
        
        saveButton.addActionListener(e -> {
            String oldTrackingMode = config.getProperty("tracking.mode", "single-seed");
            String newTrackingMode = (String) trackingModeCombo.getSelectedItem();
            
            // Environment settings
            config.setProperty("bash.script.path", bashScriptField.getText().trim());
            config.setProperty("local.conda.env", condaEnvField.getText().trim());
            config.setProperty("local.socket.path", socketPathField.getText().trim());
            config.setProperty("output.directory", outputField.getText().trim());
            config.setProperty("cache.flow.to.disk", String.valueOf(cacheFlowCheckbox.isSelected()));
            
            // Optical flow settings
            config.setProperty("flow.method", (String) flowMethodCombo.getSelectedItem());
            // DIS parameters
            config.setProperty("dis.downsample.factor", disDownsampleSpinner.getValue().toString());
            config.setProperty("dis.use.blob.detection", String.valueOf(disBlobDetectionCheckbox.isSelected()));
            config.setProperty("dis.blob.search.radius", String.valueOf(
                TrackingParameters.validateBlobSearchRadiusPixels(
                    disBlobSearchRadiusSpinner.getValue().toString(),
                    (int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS)));
            config.setProperty("dis.blob.radius", disBlobRadiusSpinner.getValue().toString());
            config.setProperty("dis.cache.video", String.valueOf(disCacheVideoCheckbox.isSelected()));
            config.setProperty("auto.compute.optical.flow", String.valueOf(autoComputeCheck.isSelected()));
            
            // Tracking settings
            config.setProperty("tracking.mode", newTrackingMode);
            config.setProperty("correction.local.mode", String.valueOf(localCorrectionCheckbox.isSelected()));
            int windowVal = TrackingParameters.normalizeLocalWindow(
                (Integer) localWindowSpinner.getValue(),
                TrackingParameters.getLocalWindowMaximum(getVideoFrameCount(selectedTrackId)));
            config.setProperty("correction.local.window", String.valueOf(windowVal));
            
            saveConfig();
            handleTrackingModeChange(oldTrackingMode, newTrackingMode);
            
            // Sync left panel with updated config
            reloadConfigurationPanel();
            
            setStatus("Configuration saved");
            JOptionPane.showMessageDialog(configDialog, "Configuration saved successfully!", "Success", JOptionPane.INFORMATION_MESSAGE);
            configDialog.dispose();
        });
        
        cancelButton.addActionListener(e -> configDialog.dispose());
        
        buttonPanel.add(saveButton);
        buttonPanel.add(cancelButton);
        configDialog.add(buttonPanel, BorderLayout.SOUTH);
        
        // Let the dialog size itself to fit content, then apply reasonable constraints
        configDialog.pack();
        
        // Get screen size for maximum bounds
        Dimension screenSize = Toolkit.getDefaultToolkit().getScreenSize();
        int maxWidth = (int)(screenSize.width * 0.8);
        int maxHeight = (int)(screenSize.height * 0.85);
        
        // Ensure minimum size and cap at screen bounds
        int dialogWidth = Math.max(550, Math.min(configDialog.getWidth() + 40, maxWidth));
        int dialogHeight = Math.max(500, Math.min(configDialog.getHeight() + 20, maxHeight));
        
        configDialog.setSize(dialogWidth, dialogHeight);
        configDialog.setMinimumSize(new Dimension(500, 400));
        configDialog.setLocationRelativeTo(frame);
        configDialog.setVisible(true);
    }
    
    /**
     * Creates a simple section panel with a header (non-collapsible).
     */
    private JPanel createCollapsibleSection(String title, boolean initiallyExpanded) {
        JPanel section = new JPanel(new BorderLayout());
        section.setBackground(SECONDARY_DARK);
        section.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK),
            BorderFactory.createEmptyBorder(0, 0, 0, 0)
        ));
        
        // Header (no toggle functionality)
        JPanel header = new JPanel(new BorderLayout());
        header.setBackground(PANEL_DARK);
        header.setBorder(BorderFactory.createEmptyBorder(8, 12, 8, 12));
        
        JLabel titleLabel = new JLabel(title);
        titleLabel.setFont(new Font("Segoe UI", Font.BOLD, 12));
        titleLabel.setForeground(TEXT_PRIMARY);
        
        header.add(titleLabel, BorderLayout.CENTER);
        
        // Content panel (always visible)
        JPanel content = new JPanel(new GridBagLayout());
        content.setBackground(PANEL_DARK);
        content.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        
        section.add(header, BorderLayout.NORTH);
        section.add(content, BorderLayout.CENTER);
        
        return section;
    }
    
    /**
     * Creates the left-side configuration panel with all settings.
     * This panel is collapsible and contains all options previously in the Options menu.
     */
    private JPanel createConfigurationPanel() {
        // Main container panel
        configurationSection = new JPanel(new BorderLayout());
        configurationSection.setBackground(SECONDARY_DARK);
        configurationSection.setBorder(BorderFactory.createMatteBorder(0, 0, 0, 1, BORDER_DARK));
        configurationSection.setPreferredSize(new Dimension(configPanelWidth, 0));
        configurationSection.setMinimumSize(new Dimension(40, 0)); // Allow collapse to 40px
        
        // Header panel with title - modern gradient style
        JPanel headerPanel = new JPanel(new BorderLayout()) {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                GradientPaint gradient = new GradientPaint(0, 0, new Color(40, 40, 45), 0, getHeight(), new Color(35, 35, 40));
                g2d.setPaint(gradient);
                g2d.fillRect(0, 0, getWidth(), getHeight());
                // Bottom accent line
                g2d.setColor(ACCENT_BLUE);
                g2d.fillRect(0, getHeight() - 2, getWidth(), 2);
                g2d.dispose();
            }
        };
        headerPanel.setOpaque(false);
        headerPanel.setBorder(BorderFactory.createEmptyBorder(12, 16, 14, 16));
        
        JLabel configTitle = new JLabel("SETTINGS");
        configTitle.setFont(new Font("Segoe UI", Font.BOLD, 13));
        configTitle.setForeground(TEXT_PRIMARY);
        
        headerPanel.add(configTitle, BorderLayout.CENTER);
        
        // Scrollable content area
        JPanel mainPanel = new JPanel();
        mainPanel.setLayout(new BoxLayout(mainPanel, BoxLayout.Y_AXIS));
        mainPanel.setBackground(SECONDARY_DARK);
        mainPanel.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        
        // =====================================================================
        // SECTION 1: Quick Actions (always visible, most common operations)
        // =====================================================================
        JPanel actionsSection = createCollapsibleSection("Quick Actions", true);
        JPanel actionsContent = (JPanel) ((BorderLayout) actionsSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        actionsContent.setLayout(new BoxLayout(actionsContent, BoxLayout.Y_AXIS));
        
        JButton recalculateFlowBtn = createAccentButton("Recalculate Motion Field", null);
        recalculateFlowBtn.setMaximumSize(new Dimension(Integer.MAX_VALUE, 32));
        recalculateFlowBtn.setAlignmentX(Component.LEFT_ALIGNMENT);
        recalculateFlowBtn.setToolTipText("Recompute motion tracking data for the current video");
        recalculateFlowBtn.addActionListener(e -> recalculateOpticalFlow());
        actionsContent.add(recalculateFlowBtn);
        actionsContent.add(Box.createVerticalStrut(6));
        
        JButton switchFlowBtn = createStyledButton("Change Tracking Method", null);
        switchFlowBtn.setMaximumSize(new Dimension(Integer.MAX_VALUE, 32));
        switchFlowBtn.setAlignmentX(Component.LEFT_ALIGNMENT);
        switchFlowBtn.setToolTipText("Switch to a different tracking algorithm");
        switchFlowBtn.addActionListener(e -> switchFlowMethod());
        actionsContent.add(switchFlowBtn);
        
        mainPanel.add(actionsSection);
        mainPanel.add(Box.createVerticalStrut(8));
        
        // =====================================================================
        // SECTION 2: Tracking Method (simplified view for biologists)
        // =====================================================================
        JPanel methodSection = createCollapsibleSection("Tracking Method", true);
        JPanel methodContent = (JPanel) ((BorderLayout) methodSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        GridBagConstraints mgbc = new GridBagConstraints();
        mgbc.insets = new Insets(4, 4, 4, 4);
        mgbc.fill = GridBagConstraints.HORIZONTAL;
        mgbc.anchor = GridBagConstraints.WEST;
        int mrow = 0;
        
        // Main method selection with user-friendly names
        mgbc.gridx = 0; mgbc.gridy = mrow; mgbc.weightx = 0.35;
        JLabel methodLabel = createConfigLabel("Method:");
        methodLabel.setToolTipText("Choose how points are tracked across frames");
        methodContent.add(methodLabel, mgbc);
        mgbc.gridx = 1; mgbc.weightx = 0.65;
        
        cfgFlowMethodCombo = createModernComboBox(new String[]{"DIS (Fast)", "DIS (Ultrafast)"});
        cfgFlowMethodCombo.setSelectedItem(mapMethodToDisplay(getConfiguredFlowMethod()));
        cfgFlowMethodCombo.setToolTipText("<html><b>DIS:</b> Dense motion on the CPU; set Downsample under Advanced Settings<br>" +
            "(1 = full resolution, most accurate)<br>" +
            "<b>DIS (Ultrafast):</b> Fastest DIS preset, always at full resolution</html>");
        methodContent.add(cfgFlowMethodCombo, mgbc);
        mrow++;
        
        // Auto compute checkbox
        mgbc.gridx = 0; mgbc.gridy = mrow; mgbc.gridwidth = 2;
        cfgAutoComputeCheck = createStyledCheckbox("Auto-compute on video load");
        cfgAutoComputeCheck.setSelected(Boolean.parseBoolean(config.getProperty("auto.compute.optical.flow", "true")));
        cfgAutoComputeCheck.setToolTipText("Automatically compute motion field when opening a video");
        methodContent.add(cfgAutoComputeCheck, mgbc);
        mrow++;
        mgbc.gridwidth = 1;
        
        mainPanel.add(methodSection);
        mainPanel.add(Box.createVerticalStrut(8));
        
        // =====================================================================
        // SECTION 3: Advanced Method Settings (collapsed by default)
        // =====================================================================
        JPanel advancedSection = createCollapsibleSection("Advanced Settings", false);
        JPanel advancedContent = (JPanel) ((BorderLayout) advancedSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        advancedContent.setLayout(new BoxLayout(advancedContent, BoxLayout.Y_AXIS));
        
        // --- DIS Settings Panel ---
        JPanel disPanel = createMethodSettingsPanel("DIS Options");
        GridBagConstraints dgbc = new GridBagConstraints();
        dgbc.insets = new Insets(3, 3, 3, 3);
        dgbc.fill = GridBagConstraints.HORIZONTAL;
        
        dgbc.gridx = 0; dgbc.gridy = 0; dgbc.weightx = 0.4;
        disPanel.add(createConfigLabel("Downsample:"), dgbc);
        dgbc.gridx = 1; dgbc.weightx = 0.6;
        cfgDisDownsampleSpinner = new JSpinner(new SpinnerNumberModel(
            Integer.parseInt(config.getProperty("dis.downsample.factor", "2")), 1, 8, 1));
        styleSpinner(cfgDisDownsampleSpinner);
        cfgDisDownsampleSpinner.setToolTipText("Higher = faster but less precise");
        disPanel.add(cfgDisDownsampleSpinner, dgbc);
        
        disPanel.setAlignmentX(Component.LEFT_ALIGNMENT);
        advancedContent.add(disPanel);
        advancedContent.add(Box.createVerticalStrut(6));

        // DIS Ultrafast has no options; say so instead of showing an empty section.
        JLabel ultrafastNote = createConfigLabel(
            "<html><i>DIS (Ultrafast) has no options: it always runs at full resolution.</i></html>");
        ultrafastNote.setForeground(TEXT_SECONDARY);
        ultrafastNote.setAlignmentX(Component.LEFT_ALIGNMENT);
        advancedContent.add(ultrafastNote);

        Runnable updateMethodPanels = () -> {
            boolean dis = "dis".equals(mapDisplayToMethod((String) cfgFlowMethodCombo.getSelectedItem()));
            disPanel.setVisible(dis);
            ultrafastNote.setVisible(!dis);
            advancedSection.revalidate();
            advancedSection.repaint();
        };
        cfgFlowMethodCombo.addActionListener(e -> updateMethodPanels.run());
        updateMethodPanels.run();
        
        mainPanel.add(advancedSection);
        mainPanel.add(Box.createVerticalStrut(8));
        
        // =====================================================================
        // SECTION 4: Track Refinement (correction & optimization settings)
        // =====================================================================
        JPanel refinementSection = createCollapsibleSection("Track Refinement", false);
        JPanel refinementContent = (JPanel) ((BorderLayout) refinementSection.getLayout()).getLayoutComponent(BorderLayout.CENTER);
        GridBagConstraints rgbc = new GridBagConstraints();
        rgbc.insets = new Insets(3, 3, 3, 3);
        rgbc.fill = GridBagConstraints.HORIZONTAL;
        rgbc.anchor = GridBagConstraints.WEST;
        int rrow = 0;
        
        // Tracking mode
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.weightx = 0.35;
        refinementContent.add(createConfigLabel("Seed Mode:"), rgbc);
        rgbc.gridx = 1; rgbc.weightx = 0.65;
        cfgTrackingModeCombo = createModernComboBox(new String[]{"single-seed", "multi-seed"});
        cfgTrackingModeCombo.setSelectedItem(config.getProperty("tracking.mode", "single-seed"));
        cfgTrackingModeCombo.setToolTipText("<html><b>Single-seed:</b> One click per track<br><b>Multi-seed:</b> Multiple clicks define anchor points</html>");
        refinementContent.add(cfgTrackingModeCombo, rgbc);
        rrow++;
        
        // Correction method
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.weightx = 0.35;
        refinementContent.add(createConfigLabel("Correction Style:"), rgbc);
        rgbc.gridx = 1; rgbc.weightx = 0.65;
        cfgCorrectionMethodCombo = createModernComboBox(TrackingParameters.CORRECTION_METHOD_LABELS);
        cfgCorrectionMethodCombo.setSelectedItem(TrackingParameters.correctionMethodLabel(
            config.getProperty("correction.method", Constants.CORRECTION_METHOD_FULL_BLEND)));
        cfgCorrectionMethodCombo.setToolTipText("<html><b>Full-Blend</b> (recommended): Smooth motion-based correction<br>" +
            "<b>Blob-Assisted:</b> Snaps to detected particles<br>" +
            "<b>AnchorTrack:</b> Also matches what the object looks like at your clicks, so the<br>" +
            "track stays on fast, small or blinking objects with fewer corrections.<br>" +
            "Used for the first click of a track too. Set the Object Radius below.</html>");
        refinementContent.add(cfgCorrectionMethodCombo, rgbc);
        rrow++;

        // AnchorTrack object radius (shown only when AnchorTrack is selected)
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.weightx = 0.35;
        JLabel objectRadiusLabel = createConfigLabel("Object Radius:");
        refinementContent.add(objectRadiusLabel, rgbc);
        rgbc.gridx = 1; rgbc.weightx = 0.65;
        cfgObjectRadiusSpinner = new JSpinner(new SpinnerNumberModel(
            TrackingParameters.normalizeObjectRadius(config.getProperty(
                TrackingParameters.KEY_ANCHORTRACK_OBJECT_RADIUS,
                String.valueOf(TrackingParameters.DEFAULT_OBJECT_RADIUS))),
            TrackingParameters.MIN_OBJECT_RADIUS, TrackingParameters.MAX_OBJECT_RADIUS, 0.5));
        styleSpinner(cfgObjectRadiusSpinner);
        cfgObjectRadiusSpinner.setToolTipText("<html>Rough radius of the tracked object in pixels (AnchorTrack).<br>" +
            "It sets the size of the appearance template and of the blob detector.</html>");
        refinementContent.add(cfgObjectRadiusSpinner, rgbc);
        rrow++;

        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.gridwidth = 2;
        cfgCropDetectionCheckbox = createStyledCheckbox("Search window only (faster on large videos)");
        cfgCropDetectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty(
            TrackingParameters.KEY_ANCHORTRACK_CROP_DETECTION, "false")));
        cfgCropDetectionCheckbox.setToolTipText("<html>When the optical flow misses the object, AnchorTrack looks for it<br>" +
            "among detected blobs. Off: it detects blobs in the whole frame.<br>" +
            "On: only near where the object should be. Same results on videos up<br>" +
            "to 512&times;512; on larger videos it is several times faster and can<br>" +
            "differ slightly.</html>");
        refinementContent.add(cfgCropDetectionCheckbox, rgbc);
        rgbc.gridwidth = 1;
        rrow++;
        Runnable updateObjectRadiusVisibility = () -> {
            boolean anchorTrack = Constants.CORRECTION_METHOD_ANCHORTRACK.equals(
                TrackingParameters.correctionMethodId((String) cfgCorrectionMethodCombo.getSelectedItem()));
            objectRadiusLabel.setVisible(anchorTrack);
            cfgObjectRadiusSpinner.setVisible(anchorTrack);
            cfgCropDetectionCheckbox.setVisible(anchorTrack);
            refinementContent.revalidate();
            refinementContent.repaint();
        };
        updateObjectRadiusVisibility.run();
        cfgCorrectionMethodCombo.addActionListener(e -> updateObjectRadiusVisibility.run());
        
        // Local correction mode
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.gridwidth = 2;
        cfgLocalCorrectionCheckbox = createStyledCheckbox("Local correction only");
        cfgLocalCorrectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("correction.local.mode", "false")));
        cfgLocalCorrectionCheckbox.setToolTipText("Corrections only affect nearby frames, not the whole track");
        refinementContent.add(cfgLocalCorrectionCheckbox, rgbc);
        rgbc.gridwidth = 1;
        rrow++;
        
        // Local window size
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.weightx = 0.35;
        JLabel windowLabel = createConfigLabel("Local Window:");
        refinementContent.add(windowLabel, rgbc);
        rgbc.gridx = 1; rgbc.weightx = 0.65;
        cfgLocalWindowSpinner = new JSpinner(new SpinnerNumberModel(
            TrackingParameters.normalizeLocalWindow(
                config.getProperty("correction.local.window", String.valueOf(TrackingParameters.DEFAULT_LOCAL_WINDOW)),
                TrackingParameters.getLocalWindowMaximum(getVideoFrameCount(selectedTrackId)),
                TrackingParameters.DEFAULT_LOCAL_WINDOW),
            TrackingParameters.MIN_LOCAL_WINDOW,
            TrackingParameters.getLocalWindowMaximum(getVideoFrameCount(selectedTrackId)),
            2));
        styleSpinner(cfgLocalWindowSpinner);
        cfgLocalWindowSpinner.setToolTipText("<html>Number of frames affected by a local correction (must be odd).<br>" +
            "Even values are rounded up automatically.</html>");
        refinementContent.add(cfgLocalWindowSpinner, rgbc);
        rrow++;
        
        windowLabel.setEnabled(cfgLocalCorrectionCheckbox.isSelected());
        cfgLocalWindowSpinner.setEnabled(cfgLocalCorrectionCheckbox.isSelected());
        cfgLocalCorrectionCheckbox.addActionListener(e -> {
            windowLabel.setEnabled(cfgLocalCorrectionCheckbox.isSelected());
            cfgLocalWindowSpinner.setEnabled(cfgLocalCorrectionCheckbox.isSelected());
        });
        
        // Blob detection for rough tracks
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.gridwidth = 2;
        cfgBlobDetectionCheckbox = createStyledCheckbox("Use blob snapping for rough tracks");
        cfgBlobDetectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("dis.use.blob.detection", "false")));
        cfgBlobDetectionCheckbox.setToolTipText("Snap points to nearest detected particle during initial propagation");
        refinementContent.add(cfgBlobDetectionCheckbox, rgbc);
        rgbc.gridwidth = 1;
        rrow++;
        
        // Blob parameters panel
        cfgBlobParamsPanel = new JPanel(new GridBagLayout());
        cfgBlobParamsPanel.setBackground(PANEL_DARK);
        cfgBlobParamsPanel.setBorder(BorderFactory.createEmptyBorder(4, 16, 4, 4));
        GridBagConstraints bpgbc = new GridBagConstraints();
        bpgbc.insets = new Insets(2, 3, 2, 3);
        bpgbc.fill = GridBagConstraints.HORIZONTAL;
        
        bpgbc.gridx = 0; bpgbc.gridy = 0; bpgbc.weightx = 0.5;
        cfgBlobParamsPanel.add(createConfigLabel("Search Radius:"), bpgbc);
        bpgbc.gridx = 1; bpgbc.weightx = 0.5;
        cfgBlobSearchRadiusSpinner = new JSpinner(new SpinnerNumberModel(
            TrackingParameters.validateBlobSearchRadiusPixels(
                config.getProperty("dis.blob.search.radius", String.valueOf((int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS)),
                (int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS),
            (int) TrackingParameters.MIN_BLOB_SEARCH_RADIUS,
            (int) TrackingParameters.MAX_BLOB_SEARCH_RADIUS,
            1));
        styleSpinner(cfgBlobSearchRadiusSpinner);
        cfgBlobSearchRadiusSpinner.setToolTipText("<html>Search radius in pixels around the predicted position.<br>" +
            "Smaller values help separate nearby structures but require less frame-to-frame motion.<br>" +
            "Larger values tolerate bigger displacements but may snap to the wrong neighbor.</html>");
        cfgBlobParamsPanel.add(cfgBlobSearchRadiusSpinner, bpgbc);
        
        bpgbc.gridx = 0; bpgbc.gridy = 1;
        cfgBlobParamsPanel.add(createConfigLabel("Blob Radius:"), bpgbc);
        bpgbc.gridx = 1;
        cfgBlobRadiusSpinner = new JSpinner(new SpinnerNumberModel(
            Double.parseDouble(config.getProperty("dis.blob.radius", "5.0")), 1.0, 50.0, 0.5));
        styleSpinner(cfgBlobRadiusSpinner);
        cfgBlobRadiusSpinner.setToolTipText("Expected size of particles to detect");
        cfgBlobParamsPanel.add(cfgBlobRadiusSpinner, bpgbc);
        
        rgbc.gridx = 0; rgbc.gridy = rrow; rgbc.gridwidth = 2;
        refinementContent.add(cfgBlobParamsPanel, rgbc);
        
        cfgBlobParamsPanel.setVisible(cfgBlobDetectionCheckbox.isSelected());
        cfgBlobDetectionCheckbox.addActionListener(e -> {
            cfgBlobParamsPanel.setVisible(cfgBlobDetectionCheckbox.isSelected());
            refinementSection.revalidate();
        });
        
        mainPanel.add(refinementSection);
        mainPanel.add(Box.createVerticalStrut(8));
        
        // Add change listeners to auto-save configuration
        addConfigPanelChangeListeners();
        
        // Scroll pane for content with modern styling
        JScrollPane scrollPane = new JScrollPane(mainPanel);
        scrollPane.setVerticalScrollBarPolicy(JScrollPane.VERTICAL_SCROLLBAR_AS_NEEDED);
        scrollPane.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_AS_NEEDED);
        styleScrollPane(scrollPane);
        
        configurationContent = mainPanel;
        configurationSection.add(headerPanel, BorderLayout.NORTH);
        configurationSection.add(scrollPane, BorderLayout.CENTER);
        
        return configurationSection;
    }
    
    /**
     * Maps an internal flow method name to its display name. Methods RIPPLE no
     * longer offers (RAFT, LocoTrack, Trackpy in an old config) show as DIS.
     */
    private String mapMethodToDisplay(String method) {
        return "dis_fast".equals(mapDisplayToMethod(method)) ? "DIS (Ultrafast)" : "DIS (Fast)";
    }

    /**
     * Maps a display name, internal name or old config value to the internal
     * method name: "dis_fast" for DIS Ultrafast, otherwise "dis".
     */
    private String mapDisplayToMethod(String display) {
        if (display == null) return Constants.FLOW_METHOD_DIS;
        String lower = display.toLowerCase().trim();
        if (lower.equals("dis_fast") || lower.startsWith("dis_fast ") || lower.startsWith("dis (ultrafast)")) {
            return "dis_fast";
        }
        return Constants.FLOW_METHOD_DIS;
    }
    
    /**
     * Toggle the configuration panel collapsed/expanded state.
     */
    private void toggleConfigPanel() {
        configPanelCollapsed = !configPanelCollapsed;
        if (configPanelCollapsed) {
            configurationSection.setPreferredSize(new Dimension(40, 0));
            // Hide content
            for (Component c : configurationSection.getComponents()) {
                if (c instanceof JScrollPane) {
                    c.setVisible(false);
                }
            }
            // Update split pane divider to collapsed position
            if (leftSplitPane != null) {
                leftSplitPane.setDividerLocation(40);
            }
        } else {
            configurationSection.setPreferredSize(new Dimension(configPanelWidth, 0));
            // Show content
            for (Component c : configurationSection.getComponents()) {
                if (c instanceof JScrollPane) {
                    c.setVisible(true);
                }
            }
            // Update split pane divider to expanded position
            if (leftSplitPane != null) {
                leftSplitPane.setDividerLocation(configPanelWidth);
            }
        }
        configurationSection.revalidate();
        if (leftSplitPane != null) {
            leftSplitPane.revalidate();
        }
        frame.revalidate();
    }
    
    /**
     * Creates the right-side annotation panel with tracks list.
     * This panel is collapsible and resizable.
     */
    private JPanel createAnnotationPanel() {
        // Main container panel with gradient background
        annotationSection = new JPanel(new BorderLayout()) {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                // Subtle gradient background
                GradientPaint gradient = new GradientPaint(0, 0, new Color(32, 32, 36), 0, getHeight(), new Color(26, 26, 30));
                g2d.setPaint(gradient);
                g2d.fillRect(0, 0, getWidth(), getHeight());
                g2d.dispose();
            }
        };
        annotationSection.setOpaque(false);
        annotationSection.setBorder(BorderFactory.createMatteBorder(0, 1, 0, 0, new Color(50, 50, 55)));
        annotationSection.setPreferredSize(new Dimension(annotationPanelWidth, 0));
        annotationSection.setMinimumSize(new Dimension(40, 0));
        
        // Modern header panel
        JPanel headerPanel = new JPanel(new BorderLayout(8, 0)) {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                // Header gradient
                GradientPaint gradient = new GradientPaint(0, 0, new Color(40, 40, 45), 0, getHeight(), new Color(35, 35, 40));
                g2d.setPaint(gradient);
                g2d.fillRect(0, 0, getWidth(), getHeight());
                // Bottom accent line
                g2d.setColor(ACCENT_BLUE);
                g2d.fillRect(0, getHeight() - 2, getWidth(), 2);
                g2d.dispose();
            }
        };
        headerPanel.setOpaque(false);
        headerPanel.setBorder(BorderFactory.createEmptyBorder(12, 16, 14, 16));
        
        // Title with track count
        JLabel annotationTitle = new JLabel("TRACKS");
        annotationTitle.setFont(new Font("Segoe UI", Font.BOLD, 13));
        annotationTitle.setForeground(TEXT_PRIMARY);
        
        // Batch operations toolbar - compact pill buttons
        JPanel batchToolbar = new JPanel(new FlowLayout(FlowLayout.RIGHT, 3, 0));
        batchToolbar.setOpaque(false);
        
        JButton selectAllBtn = createPillButton("All", "Select all tracks", new Color(70, 130, 180));
        selectAllBtn.addActionListener(e -> selectAllTracks());
        
        JButton deselectAllBtn = createPillButton("None", "Deselect all", new Color(100, 100, 105));
        deselectAllBtn.addActionListener(e -> deselectAllTracks());
        
        batchCompleteBtn = createPillButton("", "Mark selected complete", ACCENT_GREEN);
        batchCompleteBtn.setIcon(Icons.of(Icons.Kind.CHECK, 12, Color.WHITE));
        batchCompleteBtn.setFont(new Font("Segoe UI", Font.BOLD, 12));
        batchCompleteBtn.addActionListener(e -> markSelectedTracksComplete());
        
        JButton removeSelBtn = createPillButton("−", "Delete selected", ACCENT_RED);
        removeSelBtn.setFont(new Font("Segoe UI", Font.BOLD, 14));
        removeSelBtn.addActionListener(e -> removeSelectedTracks());
        
        JButton removeAllBtn = createPillButton("Clear", "Delete ALL tracks", new Color(180, 60, 60));
        removeAllBtn.addActionListener(e -> removeAllTracks());
        
        batchToolbar.add(selectAllBtn);
        batchToolbar.add(deselectAllBtn);
        batchToolbar.add(Box.createHorizontalStrut(6));
        batchToolbar.add(batchCompleteBtn);
        batchToolbar.add(removeSelBtn);
        batchToolbar.add(Box.createHorizontalStrut(6));
        batchToolbar.add(removeAllBtn);
        
        headerPanel.add(annotationTitle, BorderLayout.WEST);
        headerPanel.add(batchToolbar, BorderLayout.EAST);
        
        // Tracks list panel - use custom panel that supports proper scrolling
        annotationPanel = new JPanel() {
            @Override
            public Dimension getPreferredSize() {
                // Calculate preferred size based on children
                Dimension d = super.getPreferredSize();
                // Ensure minimum width for horizontal scroll to work
                int minWidth = 200;
                for (Component c : getComponents()) {
                    minWidth = Math.max(minWidth, c.getPreferredSize().width);
                }
                return new Dimension(Math.max(d.width, minWidth), d.height);
            }
        };
        annotationPanel.setLayout(new BoxLayout(annotationPanel, BoxLayout.Y_AXIS));
        annotationPanel.setOpaque(false);
        annotationPanel.setBorder(BorderFactory.createEmptyBorder(4, 4, 4, 4));
        
        annotationScrollPane = new JScrollPane(annotationPanel);
        annotationScrollPane.setBorder(null);
        annotationScrollPane.setOpaque(false);
        annotationScrollPane.getViewport().setOpaque(false);
        annotationScrollPane.setVerticalScrollBarPolicy(JScrollPane.VERTICAL_SCROLLBAR_AS_NEEDED);
        annotationScrollPane.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_AS_NEEDED);
        styleScrollPane(annotationScrollPane);
        
        annotationSection.add(headerPanel, BorderLayout.NORTH);
        annotationSection.add(annotationScrollPane, BorderLayout.CENTER);
        
        // Bottom optimization button panel
        JPanel optimizationButtonPanel = new JPanel(new FlowLayout(FlowLayout.CENTER, 10, 10)) {
            @Override
            protected void paintComponent(Graphics g) {
                super.paintComponent(g);
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setColor(new Color(35, 35, 40));
                g2d.fillRect(0, 0, getWidth(), getHeight());
                g2d.setColor(new Color(50, 50, 55));
                g2d.drawLine(0, 0, getWidth(), 0);
                g2d.dispose();
            }
        };
        optimizationButtonPanel.setOpaque(false);
        
        JButton runOptimizationButton = createAccentButton("Run Track Optimization", "play");
        runOptimizationButton.setToolTipText("Optimize all selected tracks using optical flow");
        runOptimizationButton.addActionListener(e -> runBatchTrackOptimization());
        optimizationButtonPanel.add(runOptimizationButton);
        
        optimizationButtonPanel.setVisible(isMultiSeedMode());
        annotationSection.add(optimizationButtonPanel, BorderLayout.SOUTH);
        
        return annotationSection;
    }
    
    /**
     * Creates a small pill-shaped button for the tracks toolbar.
     */
    private JButton createPillButton(String text, String tooltip, Color accentColor) {
        JButton button = new JButton(text) {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                
                if (!isEnabled()) {
                    g2d.setColor(new Color(70, 70, 75));
                } else if (getModel().isPressed()) {
                    g2d.setColor(accentColor.darker());
                } else if (getModel().isRollover()) {
                    g2d.setColor(accentColor);
                } else {
                    g2d.setColor(new Color(accentColor.getRed(), accentColor.getGreen(), accentColor.getBlue(), 180));
                }
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 12, 12);
                g2d.dispose();
                
                super.paintComponent(g);
            }
        };
        button.setFont(new Font("Segoe UI", Font.BOLD, 9));
        button.setForeground(Color.WHITE);
        button.setBorder(BorderFactory.createEmptyBorder(3, 8, 3, 8));
        button.setFocusPainted(false);
        button.setContentAreaFilled(false);
        button.setOpaque(false);
        button.setCursor(new Cursor(Cursor.HAND_CURSOR));
        button.setToolTipText(tooltip);
        // Change foreground color when disabled
        button.addPropertyChangeListener("enabled", evt -> {
            button.setForeground(button.isEnabled() ? Color.WHITE : new Color(120, 120, 125));
        });
        return button;
    }
    
    /**
     * Creates a small info badge for track stats display.
     */
    private JLabel createInfoBadge(String text, Color bgColor) {
        JLabel badge = new JLabel(text) {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2d.setColor(bgColor);
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 8, 8);
                g2d.dispose();
                super.paintComponent(g);
            }
        };
        badge.setFont(new Font("Segoe UI", Font.PLAIN, 9));
        badge.setForeground(new Color(200, 200, 210));
        badge.setBorder(BorderFactory.createEmptyBorder(2, 5, 2, 5));
        badge.setOpaque(false);
        return badge;
    }
    
    /**
     * Toggle the annotation panel collapsed/expanded state.
     */
    private void toggleAnnotationPanel() {
        annotationPanelCollapsed = !annotationPanelCollapsed;
        if (annotationPanelCollapsed) {
            annotationSection.setPreferredSize(new Dimension(40, 0));
            // Hide content (skip header which is first component)
            for (int i = 1; i < annotationSection.getComponentCount(); i++) {
                Component c = annotationSection.getComponent(i);
                if (c instanceof JScrollPane || c instanceof JPanel) {
                    c.setVisible(false);
                }
            }
            // Update split pane divider - move to show only collapsed panel
            if (rightSplitPane != null) {
                rightSplitPane.setDividerLocation(rightSplitPane.getWidth() - 40 - rightSplitPane.getDividerSize());
            }
        } else {
            annotationSection.setPreferredSize(new Dimension(annotationPanelWidth, 0));
            // Show content
            for (Component c : annotationSection.getComponents()) {
                c.setVisible(true);
            }
            // Update split pane divider - move to show expanded panel
            if (rightSplitPane != null) {
                rightSplitPane.setDividerLocation(rightSplitPane.getWidth() - annotationPanelWidth - rightSplitPane.getDividerSize());
            }
        }
        annotationSection.revalidate();
        if (rightSplitPane != null) {
            rightSplitPane.revalidate();
        }
        frame.revalidate();
    }
    
    /**
     * Creates a styled panel for method-specific settings.
     */
    private JPanel createMethodSettingsPanel(String title) {
        JPanel panel = new JPanel(new GridBagLayout());
        panel.setBackground(PANEL_DARK);
        panel.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createTitledBorder(
                BorderFactory.createLineBorder(BORDER_DARK),
                title,
                javax.swing.border.TitledBorder.DEFAULT_JUSTIFICATION,
                javax.swing.border.TitledBorder.DEFAULT_POSITION,
                new Font("Segoe UI", Font.BOLD, 10),
                TEXT_SECONDARY
            ),
            BorderFactory.createEmptyBorder(4, 6, 4, 6)
        ));
        return panel;
    }
    
    /**
     * Creates a modern-styled combo box with improved appearance.
     */
    private JComboBox<String> createModernComboBox(String[] items) {
        JComboBox<String> combo = new JComboBox<>(items);
        combo.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        combo.setBackground(SECONDARY_DARK);
        combo.setForeground(TEXT_PRIMARY);
        combo.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(2, 6, 2, 6)
        ));
        combo.setFocusable(false);
        
        // Modern flat renderer
        combo.setRenderer(new DefaultListCellRenderer() {
            @Override
            public Component getListCellRendererComponent(JList<?> list, Object value,
                    int index, boolean isSelected, boolean cellHasFocus) {
                super.getListCellRendererComponent(list, value, index, isSelected, cellHasFocus);
                setFont(new Font("Segoe UI", Font.PLAIN, 12));
                if (isSelected) {
                    setBackground(ACCENT_BLUE);
                    setForeground(Color.WHITE);
                } else {
                    setBackground(SECONDARY_DARK);
                    setForeground(TEXT_PRIMARY);
                }
                setBorder(BorderFactory.createEmptyBorder(6, 10, 6, 10));
                return this;
            }
        });
        
        // Style popup
        forceStyleComboPopup(combo);
        combo.addPopupMenuListener(new PopupMenuListener() {
            @Override
            public void popupMenuWillBecomeVisible(PopupMenuEvent e) {
                SwingUtilities.invokeLater(() -> forceStyleComboPopup(combo));
            }
            @Override
            public void popupMenuWillBecomeInvisible(PopupMenuEvent e) {}
            @Override
            public void popupMenuCanceled(PopupMenuEvent e) {}
        });
        
        return combo;
    }
    
    /**
     * Save configuration from the left panel fields.
     * Note: Environment settings are only in Advanced Configuration dialog.
     */
    /** Settings that change how tracks come out; changes to them are logged. */
    private static final String[] LOGGED_SETTINGS = {"flow.method", "dis.downsample.factor", "correction.method",
        "tracking.mode", "correction.local.mode", "correction.local.window", "dis.use.blob.detection",
        "dis.blob.search.radius", "dis.blob.radius", TrackingParameters.KEY_ANCHORTRACK_OBJECT_RADIUS,
        TrackingParameters.KEY_ANCHORTRACK_CROP_DETECTION};

    private void saveConfigurationFromPanel() {
        Map<String, String> settingsBefore = new HashMap<>();
        for (String key : LOGGED_SETTINGS) {
            settingsBefore.put(key, config.getProperty(key));
        }
        String oldTrackingMode = config.getProperty("tracking.mode", "single-seed");
        String newTrackingMode = (String) cfgTrackingModeCombo.getSelectedItem();
        
        // Environment settings are NOT in the left panel - they remain in Advanced Configuration only
        // So we don't modify them here
        
        // Optical flow settings - save internal name, not display name
        String displayMethod = (String) cfgFlowMethodCombo.getSelectedItem();
        config.setProperty("flow.method", mapDisplayToMethod(displayMethod));
        config.setProperty("dis.downsample.factor", cfgDisDownsampleSpinner.getValue().toString());
        
        config.setProperty("auto.compute.optical.flow", String.valueOf(cfgAutoComputeCheck.isSelected()));
        
        // Blob detection settings (now separate)
        config.setProperty("dis.use.blob.detection", String.valueOf(cfgBlobDetectionCheckbox.isSelected()));
        config.setProperty("dis.blob.search.radius", String.valueOf(
            TrackingParameters.validateBlobSearchRadiusPixels(
                cfgBlobSearchRadiusSpinner.getValue().toString(),
                (int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS)));
        config.setProperty("dis.blob.radius", cfgBlobRadiusSpinner.getValue().toString());
        
        // Correction method setting
        config.setProperty("correction.method",
            TrackingParameters.correctionMethodId((String) cfgCorrectionMethodCombo.getSelectedItem()));
        config.setProperty(TrackingParameters.KEY_ANCHORTRACK_OBJECT_RADIUS,
            String.valueOf(TrackingParameters.normalizeObjectRadius(cfgObjectRadiusSpinner.getValue().toString())));
        config.setProperty(TrackingParameters.KEY_ANCHORTRACK_CROP_DETECTION,
            String.valueOf(cfgCropDetectionCheckbox.isSelected()));
        
        // Tracking settings
        config.setProperty("tracking.mode", newTrackingMode);
        config.setProperty("correction.local.mode", String.valueOf(cfgLocalCorrectionCheckbox.isSelected()));
        int windowVal = TrackingParameters.normalizeLocalWindow(
            (Integer) cfgLocalWindowSpinner.getValue(),
            TrackingParameters.getLocalWindowMaximum(getVideoFrameCount(selectedTrackId)));
        config.setProperty("correction.local.window", String.valueOf(windowVal));
        
        saveConfig();
        for (String key : LOGGED_SETTINGS) {
            String now = config.getProperty(key);
            if (!Objects.equals(settingsBefore.get(key), now)) {
                events.emit(AnnotationEvents.Type.SETTING_CHANGED, "key", key, "from", settingsBefore.get(key), "to", now);
            }
        }
        handleTrackingModeChange(oldTrackingMode, newTrackingMode);
        
        // No status message for auto-save (would be too noisy)
    }
    
    /**
     * Reload configuration panel values from config properties.
     * Called when config file is reloaded or settings change externally.
     */
    private void reloadConfigurationPanel() {
        if (cfgFlowMethodCombo == null) return; // Panel not created yet
        
        isUpdatingConfigPanel = true; // Prevent auto-save during reload
        
        // Environment settings are only in Advanced Configuration dialog
        // Not reloaded here
        
        cfgFlowMethodCombo.setSelectedItem(mapMethodToDisplay(getConfiguredFlowMethod()));
        cfgDisDownsampleSpinner.setValue(Integer.parseInt(config.getProperty("dis.downsample.factor", "2")));
        
        cfgAutoComputeCheck.setSelected(Boolean.parseBoolean(config.getProperty("auto.compute.optical.flow", "true")));
        
        cfgBlobDetectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("dis.use.blob.detection", "false")));
        cfgBlobSearchRadiusSpinner.setValue(TrackingParameters.validateBlobSearchRadiusPixels(
            config.getProperty("dis.blob.search.radius", String.valueOf((int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS)),
            (int) TrackingParameters.DEFAULT_BLOB_SEARCH_RADIUS));
        cfgBlobRadiusSpinner.setValue(Double.parseDouble(config.getProperty("dis.blob.radius", "5.0")));
        cfgBlobParamsPanel.setVisible(cfgBlobDetectionCheckbox.isSelected());
        
        // Correction method - all methods are CPU-based
        cfgCorrectionMethodCombo.setSelectedItem(TrackingParameters.correctionMethodLabel(
            config.getProperty("correction.method", Constants.CORRECTION_METHOD_FULL_BLEND)));
        cfgObjectRadiusSpinner.setValue(TrackingParameters.normalizeObjectRadius(config.getProperty(
            TrackingParameters.KEY_ANCHORTRACK_OBJECT_RADIUS, String.valueOf(TrackingParameters.DEFAULT_OBJECT_RADIUS))));
        cfgCropDetectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty(
            TrackingParameters.KEY_ANCHORTRACK_CROP_DETECTION, "false")));
        
        cfgTrackingModeCombo.setSelectedItem(config.getProperty("tracking.mode", "single-seed"));
        cfgLocalCorrectionCheckbox.setSelected(Boolean.parseBoolean(config.getProperty("correction.local.mode", "false")));
        int localWindowMax = TrackingParameters.getLocalWindowMaximum(getVideoFrameCount(selectedTrackId));
        cfgLocalWindowSpinner.setModel(new SpinnerNumberModel(
            TrackingParameters.normalizeLocalWindow(
                config.getProperty("correction.local.window", String.valueOf(TrackingParameters.DEFAULT_LOCAL_WINDOW)),
                localWindowMax,
                TrackingParameters.DEFAULT_LOCAL_WINDOW),
            TrackingParameters.MIN_LOCAL_WINDOW,
            localWindowMax,
            2));
        cfgLocalWindowSpinner.setValue(TrackingParameters.normalizeLocalWindow(
            config.getProperty("correction.local.window", String.valueOf(TrackingParameters.DEFAULT_LOCAL_WINDOW)),
            localWindowMax,
            TrackingParameters.DEFAULT_LOCAL_WINDOW));
        
        isUpdatingConfigPanel = false;
    }
    
    /**
     * Add change listeners to all config panel components for auto-save functionality.
     * When any setting changes in the left panel, it automatically saves and syncs.
     */
    private void addConfigPanelChangeListeners() {
        // Helper to create an action listener that auto-saves
        java.awt.event.ActionListener autoSaveAction = e -> {
            if (!isUpdatingConfigPanel) {
                saveConfigurationFromPanel();
            }
        };
        
        // Helper for spinner change listener
        javax.swing.event.ChangeListener autoSaveChange = e -> {
            if (!isUpdatingConfigPanel) {
                saveConfigurationFromPanel();
            }
        };
        
        // Combo boxes
        cfgFlowMethodCombo.addActionListener(autoSaveAction);
        cfgTrackingModeCombo.addActionListener(autoSaveAction);
        
        // Spinners
        cfgDisDownsampleSpinner.addChangeListener(autoSaveChange);
        cfgLocalWindowSpinner.addChangeListener(autoSaveChange);
        cfgBlobSearchRadiusSpinner.addChangeListener(autoSaveChange);
        cfgBlobRadiusSpinner.addChangeListener(autoSaveChange);
        cfgObjectRadiusSpinner.addChangeListener(autoSaveChange);
        cfgCropDetectionCheckbox.addActionListener(autoSaveAction);
        
        // Checkboxes
        cfgAutoComputeCheck.addActionListener(autoSaveAction);
        cfgLocalCorrectionCheckbox.addActionListener(autoSaveAction);
        cfgBlobDetectionCheckbox.addActionListener(autoSaveAction);
        
        // Correction method combo
        cfgCorrectionMethodCombo.addActionListener(autoSaveAction);
    }

    // KEEP ALL REMAINING METHODS FROM ORIGINAL (deleteSelectedPoint, deleteSelectedTrack, refreshAnnotationList, etc.)
    private void deleteSelectedPoint() {
        if (selectedTrackId == null) {
            setStatus("No track selected");
            return;
        }
        
        Map<Integer, Point> frameMap = trackAnnotations.get(selectedTrackId);
        // Convert currentSlice (1-indexed UI) to 0-indexed frame
        int frameIndex = currentSlice - 1;
        if (frameMap == null || !frameMap.containsKey(frameIndex)) {
            setStatus("No point on this frame for " + selectedTrackId);
            return;
        }
        
        saveState("Delete point from " + selectedTrackId);
        frameMap.remove(frameIndex);
        List<Anchor> anchors = trackAnchors.get(selectedTrackId);
        if (anchors != null) {
            anchors.removeIf(anchor -> anchor != null && anchor.frame == frameIndex);
        }
        imageLabel.repaint();
        refreshAnnotationList();
        frameSlider.repaint();
        setStatus("Deleted point on " + selectedTrackId + " at frame " + currentSlice);
    }

    private void deleteSelectedTrack() {
        if (selectedTrackId == null) {
            JOptionPane.showMessageDialog(frame, "No track selected.", "Info", JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        boolean deleteAllClips = false;
        if (batchCoordinator.isEnabled()) {
            int confirm = JOptionPane.showOptionDialog(
                frame,
                "Delete track \"" + selectedTrackId + "\" only in this clip, or in every clip JSON?",
                "Confirm Delete",
                JOptionPane.YES_NO_CANCEL_OPTION,
                JOptionPane.QUESTION_MESSAGE,
                null,
                new String[]{"This clip only", "All clips", "Cancel"},
                "This clip only");
            if (confirm == 2 || confirm == JOptionPane.CLOSED_OPTION) {
                return;
            }
            deleteAllClips = (confirm == 1);
        } else {
            int confirm = JOptionPane.showConfirmDialog(frame, "Delete entire track \"" + selectedTrackId + "\"?",
                "Confirm Delete", JOptionPane.YES_NO_OPTION);
            if (confirm != JOptionPane.YES_OPTION) {
                return;
            }
        }

        {
            // Pause timer for the track being deleted to properly accumulate time
            pauseTrackTimer(selectedTrackId);
            saveState("Delete " + selectedTrackId);
            events.emit(AnnotationEvents.Type.TRACKS_DELETED, "tracks", new JSONArray(List.of(selectedTrackId)));
            trackAnnotations.remove(selectedTrackId);
            trackColors.remove(selectedTrackId);
            trackAnchors.remove(selectedTrackId);
            trackOptimized.remove(selectedTrackId);
            trackSelected.remove(selectedTrackId);
            // Clean up time tracking data
            trackTotalTime.remove(selectedTrackId);
            trackStartTime.remove(selectedTrackId);
            trackCompleted.remove(selectedTrackId);
            // Clean up trim data
            trackUntrimmedAnnotations.remove(selectedTrackId);
            trackUntrimmedAnchors.remove(selectedTrackId);
            trackTrimRange.remove(selectedTrackId);
            // Clean up occlusion data
            trackOcclusionSegments.remove(selectedTrackId);
            trackLabels.remove(selectedTrackId);
            trackNotes.remove(selectedTrackId);
            if (deleteAllClips) {
                deleteTrackFromAllClipFiles(selectedTrackId);
            }
            selectedTrackId = null;
            
            // Ensure first track is selected after deletion
            ensureFirstTrackSelected();
            
            imageLabel.repaint();
            refreshAnnotationList();
        }
    }
    
    /**
     * Find the lowest available track number.
     * This allows reusing track numbers after deletion.
     * E.g., if Track1, Track2, Track3 exist and Track2 is deleted,
     * the next new track will be Track2.
     */
    private int findNextAvailableTrackNumber() {
        java.util.Set<Integer> usedNumbers = new java.util.HashSet<>();
        for (String trackId : trackAnnotations.keySet()) {
            if (trackId.startsWith("Track")) {
                try {
                    int num = Integer.parseInt(trackId.substring(5));
                    usedNumbers.add(num);
                } catch (NumberFormatException e) {
                    // Ignore non-numeric track IDs
                }
            }
        }
        
        // Find the lowest available number starting from 1
        int nextNum = 1;
        while (usedNumbers.contains(nextNum)) {
            nextNum++;
        }
        return nextNum;
    }
    
    /**
     * Create a new track. Handles optical flow checks and initializes all track data.
     */
    private void createNewTrack() {
        if (!allowBatchAnnotation("create a track")) {
            return;
        }
        if (!opticalFlowComputed) {
            String flowMethod = getConfiguredFlowMethod();
            java.util.List<File> allCachedFiles = findCachedFlowFiles(currentVideoPath, flowMethod);
            // CRITICAL: Filter by resolution to prevent using wrong-resolution flow data
            java.util.List<File> cachedFiles = filterFlowFilesByResolution(allCachedFiles);
            
            if (!cachedFiles.isEmpty()) {
                // Find if any file matches current settings
                File matchingFile = null;
                for (File f : cachedFiles) {
                    if (flowFileMatchesCurrentSettings(f, flowMethod)) {
                        matchingFile = f;
                        break;
                    }
                }
                
                // Build informative message
                StringBuilder message = new StringBuilder();
                message.append("Optical flow is required for tracking.\n\n");
                message.append("Current method: ").append(flowMethod.toUpperCase()).append("\n");
                message.append("Found ").append(cachedFiles.size()).append(" cached file(s):\n\n");
                
                for (int i = 0; i < Math.min(cachedFiles.size(), 5); i++) {
                    File f = cachedFiles.get(i);
                    boolean isMatch = flowFileMatchesCurrentSettings(f, flowMethod);
                    message.append(isMatch ? "  ► " : "  • ");
                    message.append(describeFlowFile(f, flowMethod));
                    if (isMatch) {
                        message.append(" ← matches");
                    }
                    message.append("\n");
                }
                
                message.append("\n");
                if (matchingFile != null) {
                    message.append("A cached file matches your settings.\n");
                } else {
                    message.append("No cached file matches your settings.\n");
                }
                
                String[] options = {"Load Existing", "Recalculate", "Cancel"};
                int choice = JOptionPane.showOptionDialog(
                    frame,
                    message.toString(),
                    "Optical Flow Required",
                    JOptionPane.YES_NO_CANCEL_OPTION,
                    JOptionPane.QUESTION_MESSAGE,
                    null,
                    options,
                    matchingFile != null ? options[0] : options[1]
                );
                
                if (choice == 0) { // Load Existing
                    // If multiple files available, let user choose; otherwise use best match
                    File fileToLoad;
                    if (cachedFiles.size() > 1) {
                        fileToLoad = showFlowFileSelectionDialog(cachedFiles, flowMethod, matchingFile);
                        if (fileToLoad == null) {
                            return; // User cancelled selection
                        }
                    } else {
                        fileToLoad = (matchingFile != null) ? matchingFile : cachedFiles.get(0);
                    }
                    loadExistingOpticalFlow(fileToLoad);
                } else if (choice == 1) { // Recalculate
                    computeOpticalFlowRemote(true);
                }
                return; // Wait for flow to be ready
            } else {
                // No existing optical flow file, prompt to compute
                int result = JOptionPane.showConfirmDialog(frame,
                    "Optical flow has not been computed yet.\n" +
                    "Would you like to compute it now?\n\n" +
                    "Current method: " + flowMethod.toUpperCase() + "\n" +
                    "This is required for automatic track propagation.",
                    "Optical Flow Required",
                    JOptionPane.YES_NO_OPTION,
                    JOptionPane.QUESTION_MESSAGE);
                
                if (result == JOptionPane.YES_OPTION) {
                    computeOpticalFlowRemote();
                }
                return;
            }
        }
        
        // Pause the timer for the previously selected track before switching
        if (selectedTrackId != null) {
            pauseTrackTimer(selectedTrackId);
        }
        int nextNum = findNextAvailableTrackNumber();
        selectedTrackId = "Track" + nextNum;
        trackAnnotations.put(selectedTrackId, new HashMap<>());
        trackColors.put(selectedTrackId, generateRandomColor());
        trackAnchors.put(selectedTrackId, new ArrayList<>());
        trackOptimized.put(selectedTrackId, false);
        // Only the current track should be selected - deselect all others
        for (String trackId : trackSelected.keySet()) {
            trackSelected.put(trackId, false);
        }
        trackSelected.put(selectedTrackId, true);
        events.emit(AnnotationEvents.Type.TRACK_CREATED, "track", selectedTrackId);
        // Initialize time tracking for new track
        trackTotalTime.put(selectedTrackId, 0L);
        trackStartTime.put(selectedTrackId, 0L);
        trackCompleted.put(selectedTrackId, false);
        startTrackTimer(selectedTrackId);
        // Update trackCounter to be at least nextNum + 1 for compatibility
        if (nextNum >= trackCounter) {
            trackCounter = nextNum + 1;
        }
        if (batchCoordinator.getManifest() != null) {
            batchCoordinator.getManifest().trackCounter = Math.max(
                batchCoordinator.getManifest().trackCounter, trackCounter);
        }
        refreshAnnotationList();
        imageLabel.repaint();
        frameSlider.repaint(); // Clear anchor annotations from previous track
    }
    
    /**
     * Get a sorted list of track IDs, sorted numerically by track number.
     * E.g., Track1, Track2, Track10 (not Track1, Track10, Track2)
     */
    private java.util.List<String> getSortedTrackIds() {
        java.util.List<String> trackIds = new java.util.ArrayList<>(trackAnnotations.keySet());
        trackIds.sort((a, b) -> {
            // Extract numeric parts for proper sorting
            int numA = 0, numB = 0;
            try {
                if (a.startsWith("Track")) numA = Integer.parseInt(a.substring(5));
            } catch (NumberFormatException e) { /* use 0 */ }
            try {
                if (b.startsWith("Track")) numB = Integer.parseInt(b.substring(5));
            } catch (NumberFormatException e) { /* use 0 */ }
            return Integer.compare(numA, numB);
        });
        return trackIds;
    }

    private void refreshAnnotationList() {
        annotationPanel.removeAll();
        
        boolean multiSeedMode = isMultiSeedMode();
        
        // Track card height - larger for better visibility
        final int cardHeight = 70;
        
        // Add New Track button at the TOP of the list
        JButton newTrackButton = createAccentButton("+ New Track", null);
        newTrackButton.setName("new-track");  // the tutorial points at it
        newTrackButton.setMaximumSize(new Dimension(Integer.MAX_VALUE, rowHeight + 14));
        newTrackButton.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(ACCENT_BLUE, 1),
            BorderFactory.createEmptyBorder(10, 15, 10, 15)
        ));
        newTrackButton.setAlignmentX(Component.CENTER_ALIGNMENT);
        newTrackButton.addActionListener(e -> createNewTrack());
        annotationPanel.add(newTrackButton);
        annotationPanel.add(Box.createVerticalStrut(8));
        
        // Iterate over tracks in sorted order (Track1, Track2, Track3, ...)
        for (String trackId : getSortedTrackIds()) {
            Map<Integer, Point> frameMap = trackAnnotations.get(trackId);
            // Convert currentSlice (1-indexed UI) to 0-indexed frame
            Point p = frameMap.get(currentSlice - 1);
            
            // Check if track is completed
            final boolean isCompleted = trackCompleted.getOrDefault(trackId, false);
            final boolean isOptimized = trackOptimized.getOrDefault(trackId, false);
            final boolean isSelected = trackId.equals(selectedTrackId);
            final boolean isMultiSelected = trackSelected.getOrDefault(trackId, false);
            final Color trackColor = getTrackColor(trackId);
            
            // Modern card-style track row
            JPanel row = new JPanel(new BorderLayout(8, 0)) {
                @Override
                protected void paintComponent(Graphics g) {
                    Graphics2D g2d = (Graphics2D) g.create();
                    g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                    
                    // Card background with rounded corners
                    Color bgColor;
                    if (isSelected) {
                        bgColor = new Color(35, 50, 75);
                    } else if (isMultiSelected) {
                        bgColor = new Color(50, 45, 65); // Purple tint for multi-selected
                    } else if (isCompleted) {
                        bgColor = new Color(45, 50, 55);
                    } else if (multiSeedMode && isOptimized) {
                        bgColor = new Color(30, 55, 40);
                    } else if (multiSeedMode && !isOptimized) {
                        bgColor = new Color(60, 35, 35);
                    } else {
                        bgColor = new Color(38, 38, 43);
                    }
                    g2d.setColor(bgColor);
                    g2d.fillRoundRect(4, 2, getWidth() - 8, getHeight() - 4, 10, 10);
                    
                    // Left color accent bar
                    g2d.setColor(trackColor);
                    g2d.fillRoundRect(4, 2, 6, getHeight() - 4, 3, 3);
                    
                    // Selection highlight border
                    if (isSelected) {
                        g2d.setColor(ACCENT_BLUE);
                        g2d.setStroke(new BasicStroke(2));
                        g2d.drawRoundRect(4, 2, getWidth() - 9, getHeight() - 5, 10, 10);
                    } else if (isMultiSelected) {
                        // Purple border for multi-selected tracks
                        g2d.setColor(new Color(150, 100, 180));
                        g2d.setStroke(new BasicStroke(2));
                        g2d.drawRoundRect(4, 2, getWidth() - 9, getHeight() - 5, 10, 10);
                    }
                    
                    g2d.dispose();
                }
            };
            row.setOpaque(false);
            row.setMaximumSize(new Dimension(Integer.MAX_VALUE, cardHeight));
            row.setPreferredSize(new Dimension(280, cardHeight));
            row.setMinimumSize(new Dimension(200, cardHeight));
            row.setBorder(BorderFactory.createEmptyBorder(8, 16, 8, 12));
            
            // Check completion status for this track (captured for use in lambdas)
            final boolean trackIsCompleted = trackCompleted.getOrDefault(trackId, false);
            
            // Calculate track stats
            int currentFrameIndex = currentSlice - 1;
            boolean hasAnchor = false;
            List<Anchor> anchors = trackAnchors.get(trackId);
            int anchorCount = (anchors != null) ? anchors.size() : 0;
            if (anchors != null) {
                for (Anchor anchor : anchors) {
                    if (anchor.frame == currentFrameIndex) {
                        hasAnchor = true;
                        break;
                    }
                }
            }
            int occludedFrames = calculateOccludedFrames(trackId);
            long totalTime = getTrackTotalTime(trackId); // Use live time including running timer
            
            // Create content panel with two rows: title + info line
            JPanel contentPanel = new JPanel();
            contentPanel.setLayout(new BoxLayout(contentPanel, BoxLayout.Y_AXIS));
            contentPanel.setOpaque(false);
            contentPanel.setBorder(BorderFactory.createEmptyBorder(2, 0, 2, 0));
            
            // Title row: Track name + coordinate
            JLabel titleLabel = new JLabel();
            titleLabel.setFont(new Font("Segoe UI", Font.BOLD, 13));
            titleLabel.setForeground(trackIsCompleted ? TEXT_DISABLED : TEXT_PRIMARY);
            if (p != null) {
                titleLabel.setText(trackId + "  (" + p.x + ", " + p.y + ")");
            } else {
                titleLabel.setText(trackId);
                titleLabel.setForeground(TEXT_DISABLED);
            }
            if (hasAnchor) {
                titleLabel.setIcon(createAnchorIcon(8, trackColor));
                titleLabel.setIconTextGap(4);
            }
            titleLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
            contentPanel.add(titleLabel);
            
            // Info row: Stats and badges
            JPanel infoRow = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 0));
            infoRow.setOpaque(false);
            infoRow.setAlignmentX(Component.LEFT_ALIGNMENT);
            
            // Points badge - for completed tracks show visible points (total - occluded)
            int frameCount = frameMap.size();
            if (trackIsCompleted) {
                int visiblePoints = frameCount - occludedFrames;
                JLabel pointsBadge = createInfoBadge(visiblePoints + " visible", new Color(80, 80, 90));
                infoRow.add(pointsBadge);
            } else {
                // For tracks in edit mode, frames badge is redundant - skip it
                // (the frame count is already visible in the track info)
            }
            
            // Anchor count badge
            if (anchorCount > 0) {
                JLabel anchorBadge = createInfoBadge(String.valueOf(anchorCount), new Color(70, 100, 130));
                anchorBadge.setIcon(Icons.of(Icons.Kind.ANCHOR, 10, null));
                anchorBadge.setToolTipText("Anchors: the points you clicked");
                infoRow.add(anchorBadge);
            }
            
            // Occlusion badges (separate counts per type)
            int oopFrames = calculateOccludedFramesByType(trackId, OCCLUSION_OUT_OF_PLANE);
            int objFrames = calculateOccludedFramesByType(trackId, OCCLUSION_OBJECT);
            int lqFrames = calculateOccludedFramesByType(trackId, OCCLUSION_LOW_QUALITY);
            if (oopFrames > 0) {
                JLabel oopBadge = createInfoBadge(oopFrames + " " + occlusionTypeShortLabel(OCCLUSION_OUT_OF_PLANE),
                        occlusionTypeBadgeColor(OCCLUSION_OUT_OF_PLANE));
                oopBadge.setIcon(Icons.of(Icons.Kind.EYE, 10, null));
                infoRow.add(oopBadge);
            }
            if (objFrames > 0) {
                JLabel objBadge = createInfoBadge(objFrames + " " + occlusionTypeShortLabel(OCCLUSION_OBJECT),
                        occlusionTypeBadgeColor(OCCLUSION_OBJECT));
                objBadge.setIcon(Icons.of(Icons.Kind.EYE, 10, null));
                infoRow.add(objBadge);
            }
            if (lqFrames > 0) {
                JLabel lqBadge = createInfoBadge(lqFrames + " " + occlusionTypeShortLabel(OCCLUSION_LOW_QUALITY),
                        occlusionTypeBadgeColor(OCCLUSION_LOW_QUALITY));
                lqBadge.setIcon(Icons.of(Icons.Kind.EYE, 10, null));
                infoRow.add(lqBadge);
            }
            
            // Optimized badge
            if (multiSeedMode && isOptimized) {
                JLabel optBadge = createInfoBadge("", ACCENT_GREEN.darker());
                optBadge.setIcon(Icons.of(Icons.Kind.CHECK, 10, null));
                infoRow.add(optBadge);
            }
            
            // Time badge - show for all tracks with recorded time
            if (totalTime > 0) {
                // Different color for active vs completed
                Color timeColor = trackIsCompleted ? new Color(90, 90, 100) : new Color(70, 100, 70);
                JLabel timeBadge = createInfoBadge(formatTime(totalTime), timeColor);
                infoRow.add(timeBadge);
            }
            
            String label = trackLabels.get(trackId);
            if (label != null) {
                infoRow.add(createInfoBadge(label, labelColor(label)));
            }
            String note = trackNotes.get(trackId);
            if (note != null) {
                JLabel noteBadge = createInfoBadge("note", new Color(90, 80, 60));
                noteBadge.setIcon(Icons.of(Icons.Kind.NOTE, 10, null));
                noteBadge.setToolTipText("<html>" + escapeHtml(note).replace("\n", "<br>") + "</html>");
                infoRow.add(noteBadge);
            }
            row.setToolTipText(note == null ? "Right-click to label the track or add a note"
                : "<html>" + escapeHtml(note).replace("\n", "<br>") + "</html>");

            contentPanel.add(Box.createVerticalStrut(2));
            contentPanel.add(infoRow);
            
            // Mouse handlers for the row
            final JPanel rowRef = row;
            row.addMouseListener(new MouseAdapter() {
                @Override
                public void mouseClicked(MouseEvent e) {
                    if (SwingUtilities.isRightMouseButton(e)) {
                        showTrackContextMenu(trackId, rowRef, e.getX(), e.getY());
                        return;
                    }
                    // Block track switching during trim mode
                    if (trimModeActive) {
                        setStatus("Complete or cancel trim mode before switching tracks");
                        return;
                    }
                    
                    // Ctrl+click: Toggle multi-selection without changing active track
                    if (e.isControlDown()) {
                        boolean currentlySelected = trackSelected.getOrDefault(trackId, false);
                        trackSelected.put(trackId, !currentlySelected);
                        refreshAnnotationList();
                        imageLabel.repaint();
                        
                        String action = !currentlySelected ? "Selected" : "Deselected";
                        int selectedCount = (int) trackSelected.values().stream().filter(v -> v).count();
                        setStatus(action + " " + trackId + " (" + selectedCount + " tracks selected)");
                        return;
                    }
                    
                    // Double-click: Focus view on the track's point
                    if (e.getClickCount() == 2) {
                        // First select the track if not already selected
                        if (!trackId.equals(selectedTrackId)) {
                            if (selectedTrackId != null) {
                                pauseTrackTimer(selectedTrackId);
                            }
                            selectedTrackId = trackId;
                            for (String tid : trackSelected.keySet()) {
                                trackSelected.put(tid, false);
                            }
                            trackSelected.put(trackId, true);
                            if (!trackCompleted.getOrDefault(trackId, false)) {
                                startTrackTimer(trackId);
                            }
                            refreshAnnotationList();
                        }
                        // Focus the view on this track
                        focusOnTrack(trackId);
                        imageLabel.repaint();
                        frameSlider.repaint();
                        setStatus("Focused on " + trackId);
                        return;
                    }
                    
                    // Single click: Select the track
                    // Pause timer for the previously selected track
                    if (selectedTrackId != null && !selectedTrackId.equals(trackId)) {
                        pauseTrackTimer(selectedTrackId);
                    }
                    if (!trackId.equals(selectedTrackId)) {
                        events.emit(AnnotationEvents.Type.TRACK_SELECTED, "track", trackId, "previous", selectedTrackId,
                            "via", "list");
                    }
                    selectedTrackId = trackId;
                    // Only the current track should be selected - deselect all others
                    for (String tid : trackSelected.keySet()) {
                        trackSelected.put(tid, false);
                    }
                    trackSelected.put(trackId, true);
                    // Start timer for the newly selected track if it's not completed
                    if (!trackCompleted.getOrDefault(trackId, false)) {
                        startTrackTimer(trackId);
                    }
                    refreshAnnotationList();
                    imageLabel.repaint();
                    frameSlider.repaint(); // Immediately refresh slider to show selected track's anchors
                }
                
                @Override
                public void mouseEntered(MouseEvent e) {
                    // Hover effect handled by repaint (paintComponent checks rollover)
                    rowRef.repaint();
                }
                
                @Override
                public void mouseExited(MouseEvent e) {
                    rowRef.repaint();
                }
            });
            row.setCursor(new Cursor(Cursor.HAND_CURSOR));
            
            // Action buttons panel (right side)
            JPanel buttonsPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 4, 0));
            buttonsPanel.setOpaque(false);
            
            // Create Complete/Resume button for time tracking
            JButton actionButton = new JButton();
            actionButton.setPreferredSize(new Dimension(28, 28));
            actionButton.setBorderPainted(false);
            actionButton.setContentAreaFilled(false);
            actionButton.setFocusPainted(false);
            actionButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
            
            final String currentTrackId = trackId;
            final boolean trackHasOcclusions = trackOcclusionSegments.containsKey(trackId) && 
                                               !trackOcclusionSegments.get(trackId).isEmpty();
            if (trackIsCompleted) {
                // Show edit/resume icon for completed tracks
                String tooltip = trackHasOcclusions 
                    ? "Resume editing (will clear occlusion markings)"
                    : "Resume editing this track";
                actionButton.setToolTipText(tooltip);
                actionButton.setIcon(new javax.swing.Icon() {
                    @Override
                    public void paintIcon(Component c, Graphics g, int x, int y) {
                        Graphics2D g2 = (Graphics2D) g.create();
                        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                        // Draw pencil/edit icon
                        g2.setColor(ACCENT_YELLOW);
                        g2.setStroke(new BasicStroke(2, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                        // Pencil body
                        g2.drawLine(x + 4, y + 18, x + 18, y + 4);
                        // Pencil tip
                        g2.drawLine(x + 18, y + 4, x + 20, y + 6);
                        // Eraser
                        g2.fillOval(x + 2, y + 16, 5, 5);
                        g2.dispose();
                    }
                    @Override public int getIconWidth() { return 24; }
                    @Override public int getIconHeight() { return 24; }
                });
                actionButton.addActionListener(ev -> {
                    resumeTrackEditing(currentTrackId);
                });
            } else {
                // Show checkmark icon for incomplete tracks
                actionButton.setToolTipText("Mark this track as complete");
                actionButton.setName("complete:" + currentTrackId);  // the tutorial points at it
                actionButton.setIcon(new javax.swing.Icon() {
                    @Override
                    public void paintIcon(Component c, Graphics g, int x, int y) {
                        Graphics2D g2 = (Graphics2D) g.create();
                        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                        // Draw circle outline
                        g2.setColor(ACCENT_GREEN);
                        g2.setStroke(new BasicStroke(2));
                        g2.drawOval(x + 2, y + 2, 18, 18);
                        // Draw checkmark inside
                        g2.setStroke(new BasicStroke(2, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                        int[] xPoints = {x + 6, x + 10, x + 17};
                        int[] yPoints = {y + 11, y + 15, y + 7};
                        for (int i = 0; i < xPoints.length - 1; i++) {
                            g2.drawLine(xPoints[i], yPoints[i], xPoints[i + 1], yPoints[i + 1]);
                        }
                        g2.dispose();
                    }
                    @Override public int getIconWidth() { return 24; }
                    @Override public int getIconHeight() { return 24; }
                });
                actionButton.addActionListener(ev -> {
                    markTrackComplete(currentTrackId);
                });
            }
            
            // Right panel for the action button
            JPanel rightPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 2, 0));
            rightPanel.setOpaque(false);
            rightPanel.add(actionButton);
            
            // Assemble the row: content in center, buttons on right
            // (left color bar is drawn in paintComponent)
            row.add(contentPanel, BorderLayout.CENTER);
            row.add(rightPanel, BorderLayout.EAST);
            
            annotationPanel.add(row);
        }
        
        // Update batch complete button state - disabled when all selected tracks are already complete
        if (batchCompleteBtn != null) {
            boolean hasIncompleteSelected = false;
            int selectedCount = 0;
            for (String trackId : trackAnnotations.keySet()) {
                if (trackSelected.getOrDefault(trackId, false)) {
                    selectedCount++;
                    if (!trackCompleted.getOrDefault(trackId, false)) {
                        hasIncompleteSelected = true;
                    }
                }
            }
            // Enable if there's at least one incomplete selected track
            boolean shouldEnable = hasIncompleteSelected;
            batchCompleteBtn.setEnabled(shouldEnable);
            if (!shouldEnable && selectedCount > 0) {
                batchCompleteBtn.setToolTipText("All selected tracks are already complete");
            } else if (selectedCount == 0) {
                batchCompleteBtn.setToolTipText("Select tracks to mark complete");
            } else {
                batchCompleteBtn.setToolTipText("Mark selected complete");
            }
        }
        
        annotationPanel.revalidate();
        annotationPanel.repaint();
    }
    
    /**
     * Select all tracks for batch operations.
     */
    private void selectAllTracks() {
        if (trackAnnotations.isEmpty()) {
            setStatus("No tracks to select");
            return;
        }
        for (String tid : trackAnnotations.keySet()) {
            trackSelected.put(tid, true);
        }
        refreshAnnotationList();
        imageLabel.repaint();
        setStatus("All " + trackAnnotations.size() + " tracks selected");
    }
    
    /**
     * Deselect all tracks.
     */
    private void deselectAllTracks() {
        for (String tid : trackAnnotations.keySet()) {
            trackSelected.put(tid, false);
        }
        refreshAnnotationList();
        imageLabel.repaint();
        setStatus("All tracks deselected");
    }
    
    /**
     * Scroll the annotation panel to make the specified track visible.
     * Uses the track index to calculate scroll position based on row height.
     * 
     * @param trackId The track ID to scroll to
     */
    private void scrollToTrack(String trackId) {
        if (trackId == null || annotationScrollPane == null) {
            return;
        }
        
        // Find the index of this track in the sorted list
        java.util.List<String> sortedIds = getSortedTrackIds();
        int trackIndex = sortedIds.indexOf(trackId);
        if (trackIndex < 0) {
            return;
        }
        
        // Calculate the Y position of this track's row
        // Each row has height (rowHeight + 12) plus borders
        int estimatedRowHeight = rowHeight + 12 + 21;  // 21 for padding/border margins
        int targetY = trackIndex * estimatedRowHeight;
        
        // Get viewport dimensions
        int viewportHeight = annotationScrollPane.getViewport().getHeight();
        
        // Center the track in the viewport if possible
        int scrollY = Math.max(0, targetY - (viewportHeight / 2) + (estimatedRowHeight / 2));
        
        // Scroll to position
        SwingUtilities.invokeLater(() -> {
            annotationScrollPane.getVerticalScrollBar().setValue(scrollY);
        });
    }
    
    /**
     * Ensure that at least the first track is selected when tracks exist but none is selected.
     * Called after deletion, import, and other operations that may leave no track selected.
     */
    private void ensureFirstTrackSelected() {
        if (trackAnnotations.isEmpty()) {
            selectedTrackId = null;
            return;
        }
        
        // If a track is already selected and still exists, keep it
        if (selectedTrackId != null && trackAnnotations.containsKey(selectedTrackId)) {
            return;
        }
        
        // Select the first track
        java.util.List<String> sortedIds = getSortedTrackIds();
        if (!sortedIds.isEmpty()) {
            selectedTrackId = sortedIds.get(0);
            // Ensure selection state is set
            for (String tid : trackSelected.keySet()) {
                trackSelected.put(tid, false);
            }
            trackSelected.put(selectedTrackId, true);
            // Start timer if track is not completed
            if (!trackCompleted.getOrDefault(selectedTrackId, false)) {
                startTrackTimer(selectedTrackId);
            }
        }
    }
    
    /**
     * Focus the view on a track's position at the current frame.
     * Centers the view on the track's point if it exists at this frame.
     * 
     * @param trackId The track to focus on
     */
    private void focusOnTrack(String trackId) {
        if (trackId == null || currentImage == null) {
            return;
        }
        
        Map<Integer, Point> trackData = trackAnnotations.get(trackId);
        if (trackData == null) {
            return;
        }
        
        // Get the point at the current frame
        Point p = trackData.get(currentSlice - 1);
        if (p == null) {
            // No point at current frame - find the first frame with a point
            java.util.List<Integer> frames = new ArrayList<>(trackData.keySet());
            Collections.sort(frames);
            if (!frames.isEmpty()) {
                // Navigate to the first frame that has a point
                int targetFrame = frames.get(0);
                goToFrame(targetFrame + 1);  // goToFrame uses 1-indexed
                p = trackData.get(targetFrame);
            }
        }
        
        if (p == null) {
            return;
        }
        
        // Center the view on this point while preserving the current zoom level
        // The coordinate system is simple:
        // - Image is drawn at position (imageOffsetX, imageOffsetY)
        // - Point at image coordinate (imgX, imgY) appears on screen at:
        //   screenX = imageOffsetX + imgX * zoomFactor
        // So to center point p at screen center:
        //   panelCenter = imageOffsetX + p.x * zoomFactor
        //   imageOffsetX = panelCenter - p.x * zoomFactor
        
        int panelWidth = imageLabel.getWidth();
        int panelHeight = imageLabel.getHeight();
        
        double targetScreenX = panelWidth / 2.0;
        double targetScreenY = panelHeight / 2.0;
        
        imageOffsetX = targetScreenX - p.x * zoomFactor;
        imageOffsetY = targetScreenY - p.y * zoomFactor;
        
        imageLabel.repaint();
    }
    
    /**
     * Mark all selected tracks as complete.
     * Edge cases handled:
     * - No tracks selected: Shows message
     * - All selected tracks already complete: Shows message
     * - Some tracks already complete: Skips them and marks the rest
     */
    private void markSelectedTracksComplete() {
        // Count selected tracks that are not complete
        List<String> toComplete = new ArrayList<>();
        for (String trackId : trackAnnotations.keySet()) {
            if (trackSelected.getOrDefault(trackId, false) && 
                !trackCompleted.getOrDefault(trackId, false)) {
                toComplete.add(trackId);
            }
        }
        
        if (toComplete.isEmpty()) {
            int selectedCount = (int) trackSelected.values().stream().filter(v -> v).count();
            if (selectedCount == 0) {
                JOptionPane.showMessageDialog(frame,
                    "No tracks selected.\n\n" +
                    "Select tracks using:\n" +
                    "• Checkboxes next to each track\n" +
                    "• Ctrl+click on tracks in the video\n" +
                    "• 'Select All' button",
                    "No Selection",
                    JOptionPane.INFORMATION_MESSAGE);
            } else {
                JOptionPane.showMessageDialog(frame,
                    "All selected tracks are already marked as complete.",
                    "Already Complete",
                    JOptionPane.INFORMATION_MESSAGE);
            }
            return;
        }
        
        // For single track, use the standard flow with occlusion marking
        if (toComplete.size() == 1) {
            markTrackComplete(toComplete.get(0));
            return;
        }
        
        // For multiple tracks, offer batch completion options
        String[] options = {"Mark All Complete", "Mark with Occlusions (one by one)", "Cancel"};
        int choice = JOptionPane.showOptionDialog(frame,
            "Mark " + toComplete.size() + " selected track(s) as complete?\n\n" +
            "Choose how to complete:\n" +
            "• Mark All Complete: Quickly mark all as fully visible\n" +
            "• Mark with Occlusions: Mark occlusions for each track one by one\n\n" +
            "You can resume editing later using the edit button on each track.",
            "Mark Tracks Complete",
            JOptionPane.YES_NO_CANCEL_OPTION,
            JOptionPane.QUESTION_MESSAGE,
            null,
            options,
            options[0]);
        
        if (choice == 2 || choice == JOptionPane.CLOSED_OPTION) {
            return; // Cancel
        }
        
        if (choice == 1) {
            // Mark with occlusions - process one by one
            // Start with first track, after occlusion mode completes, continue with next
            pendingCompleteTracks = new ArrayList<>(toComplete);
            processNextPendingCompleteTrack();
            return;
        }
        
        // Choice 0: Mark all complete immediately (no occlusions)
        saveState("Mark " + toComplete.size() + " tracks complete");
        
        for (String trackId : toComplete) {
            pauseTrackTimer(trackId);
            trackCompleted.put(trackId, true);
                events.emit(AnnotationEvents.Type.TRACK_COMPLETED, "track", trackId, "batch", true,
                    "time_ms", getTrackTotalTime(trackId));
        }
        
        refreshAnnotationList();
        imageLabel.repaint();
        setStatus("Marked " + toComplete.size() + " track(s) as complete (fully visible)");
    }
    
    // List of tracks waiting to be completed with occlusion marking
    private List<String> pendingCompleteTracks = null;
    
    /**
     * Process the next track in the pending complete list.
     * Called after each track's occlusion mode completes.
     */
    private void processNextPendingCompleteTrack() {
        if (pendingCompleteTracks == null || pendingCompleteTracks.isEmpty()) {
            pendingCompleteTracks = null;
            return;
        }
        
        String nextTrack = pendingCompleteTracks.remove(0);
        int remaining = pendingCompleteTracks.size();
        
        if (remaining > 0) {
            setStatus("Completing " + nextTrack + " (" + remaining + " more after this)");
        }
        
        markTrackComplete(nextTrack);
    }
    
    /**
     * Remove all selected tracks.
     * Edge cases handled:
     * - No tracks selected: Shows message
     * - Confirmation required before deletion
     */
    private void removeSelectedTracks() {
        List<String> toRemove = new ArrayList<>();
        for (String trackId : trackAnnotations.keySet()) {
            if (trackSelected.getOrDefault(trackId, false)) {
                toRemove.add(trackId);
            }
        }
        
        if (toRemove.isEmpty()) {
            JOptionPane.showMessageDialog(frame,
                "No tracks selected.\n\n" +
                "Select tracks using:\n" +
                "• Checkboxes next to each track\n" +
                "• Ctrl+click on tracks in the video\n" +
                "• 'Select All' button",
                "No Selection",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        int confirm = JOptionPane.showConfirmDialog(frame,
            "Delete " + toRemove.size() + " selected track(s)?\n\n" +
            "This action can be undone with Ctrl+Z.",
            "Confirm Delete",
            JOptionPane.YES_NO_OPTION,
            JOptionPane.WARNING_MESSAGE);
        
        if (confirm != JOptionPane.YES_OPTION) {
            return;
        }
        
        // Pause timer for the selected track if it will be removed
        if (toRemove.contains(selectedTrackId)) {
            pauseTrackTimer(selectedTrackId);
        }
        
        saveState("Delete " + toRemove.size() + " selected tracks");
        
        events.emit(AnnotationEvents.Type.TRACKS_DELETED, "tracks", new JSONArray(toRemove));
        for (String trackId : toRemove) {
            trackAnnotations.remove(trackId);
            trackColors.remove(trackId);
            trackAnchors.remove(trackId);
            trackOptimized.remove(trackId);
            trackSelected.remove(trackId);
            trackTotalTime.remove(trackId);
            trackStartTime.remove(trackId);
            trackCompleted.remove(trackId);
            trackUntrimmedAnnotations.remove(trackId);
            trackUntrimmedAnchors.remove(trackId);
            trackTrimRange.remove(trackId);
            // Clean up occlusion data
            trackOcclusionSegments.remove(trackId);
            trackLabels.remove(trackId);
            trackNotes.remove(trackId);
            
            if (trackId.equals(selectedTrackId)) {
                selectedTrackId = null;
            }
        }
        
        // Ensure first track is selected after deletion
        ensureFirstTrackSelected();
        
        refreshAnnotationList();
        imageLabel.repaint();
        setStatus("Removed " + toRemove.size() + " track(s)");
    }
    
    /**
     * Remove all tracks.
     * Edge cases handled:
     * - No tracks exist: Shows message
     * - Confirmation required before deletion
     */
    private void removeAllTracks() {
        if (trackAnnotations.isEmpty()) {
            JOptionPane.showMessageDialog(frame,
                "No tracks to remove.",
                "No Tracks",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        int trackCount = trackAnnotations.size();
        int confirm = JOptionPane.showConfirmDialog(frame,
            "Delete ALL " + trackCount + " track(s)?\n\n" +
            "This will remove all annotation data.\n" +
            "This action can be undone with Ctrl+Z.",
            "Confirm Delete All",
            JOptionPane.YES_NO_OPTION,
            JOptionPane.WARNING_MESSAGE);
        
        if (confirm != JOptionPane.YES_OPTION) {
            return;
        }
        
        // Pause all active track timers before clearing
        for (String trackId : trackStartTime.keySet()) {
            pauseTrackTimer(trackId);
        }
        
        saveState("Remove all tracks");
        
        events.emit(AnnotationEvents.Type.TRACKS_DELETED, "tracks", new JSONArray(trackAnnotations.keySet()),
            "all", true);
        trackAnnotations.clear();
        trackColors.clear();
        trackAnchors.clear();
        trackOptimized.clear();
        trackSelected.clear();
        trackTotalTime.clear();
        trackStartTime.clear();
        trackCompleted.clear();
        trackUntrimmedAnnotations.clear();
        trackUntrimmedAnchors.clear();
        trackTrimRange.clear();
        // Clean up occlusion data
        trackOcclusionSegments.clear();
        trackLabels.clear();
        trackNotes.clear();
        selectedTrackId = null;
        trackCounter = 1;
        
        refreshAnnotationList();
        imageLabel.repaint();
        setStatus("Removed all " + trackCount + " track(s)");
    }

    /**
     * Start/restart the background thread for async slice loading.
     * This is ImageJ's approach in StackWindow - it uses a separate thread
     * that waits on notify() to load slices, keeping the slider responsive.
     */
    private void startSliceLoaderThread() {
        // Stop existing thread if any
        if (sliceLoaderThread != null && sliceLoaderThread.isAlive()) {
            sliceLoaderDone = true;
            synchronized (sliceLoaderLock) {
                sliceLoaderLock.notify();
            }
            try {
                sliceLoaderThread.join(100);
            } catch (InterruptedException ignored) {}
        }
        
        sliceLoaderDone = false;
        pendingSlice = 0;
        
        sliceLoaderThread = new Thread(() -> {
            while (!sliceLoaderDone) {
                synchronized (sliceLoaderLock) {
                    try {
                        sliceLoaderLock.wait();
                    } catch (InterruptedException e) {
                        break;
                    }
                }
                if (sliceLoaderDone) break;
                
                // Get and reset pending slice (like ImageJ's run() method)
                int sliceToLoad;
                synchronized (sliceLoaderLock) {
                    sliceToLoad = pendingSlice;
                    pendingSlice = 0;
                }
                
                if (sliceToLoad > 0 && sliceToLoad != currentSlice && imp != null) {
                    currentSlice = sliceToLoad;
                    // Load the slice on this background thread
                    loadSliceImageAsync();
                }
            }
        }, "SliceLoader");
        sliceLoaderThread.setDaemon(true);
        sliceLoaderThread.start();
    }
    
    /**
     * Load slice image - called from background thread.
     * Minimal work: just load pixels and repaint (like ImageJ).
     */
    private void loadSliceImageAsync() {
        if (imp == null) return;
        
        ImagePlus sourceImage = showingFlowViz && flowVisualization != null ? flowVisualization : imp;
        
        sourceImage.setSlice(currentSlice);
        ImageProcessor ip = sourceImage.getProcessor().duplicate();
        
        if (!showingFlowViz && viewMin != null && viewMax != null) {
            ip.setMinAndMax(viewMin, viewMax);
        }
        
        BufferedImage newImage = ip.getBufferedImage();
        
        // Update UI on EDT - minimal work, just repaint
        SwingUtilities.invokeLater(() -> {
            currentImage = newImage;
            imageLabel.repaint();
        });
    }
    
    // Timer for delayed annotation refresh (avoids blocking during rapid scrolling)
    private javax.swing.Timer annotationRefreshTimer;
    
    // Timer for live time counter updates (updates every second when a track is being timed)
    private javax.swing.Timer liveTimeUpdateTimer;
    
    /**
     * Start the live time update timer that refreshes track time badges every second.
     */
    private void startLiveTimeUpdateTimer() {
        if (liveTimeUpdateTimer == null) {
            liveTimeUpdateTimer = new javax.swing.Timer(1000, e -> {
                // Only refresh if there's an actively timed track
                for (String trackId : trackStartTime.keySet()) {
                    Long startTime = trackStartTime.get(trackId);
                    if (startTime != null && startTime > 0) {
                        // There's an active timer, refresh the annotation list
                        refreshAnnotationList();
                        break;
                    }
                }
            });
            liveTimeUpdateTimer.setRepeats(true);
        }
        if (!liveTimeUpdateTimer.isRunning()) {
            liveTimeUpdateTimer.start();
        }
    }
    
    /**
     * Stop the live time update timer.
     */
    private void stopLiveTimeUpdateTimer() {
        if (liveTimeUpdateTimer != null && liveTimeUpdateTimer.isRunning()) {
            liveTimeUpdateTimer.stop();
        }
    }
    
    /**
     * Fast slice loading - minimal work for responsive scrolling (like ImageJ).
     * Uses ImageJ's cached image to avoid creating new BufferedImage objects.
     */
    private void loadSliceImageFast() {
        if (imp == null) return;
        
        ImagePlus sourceImage = showingFlowViz && flowVisualization != null ? flowVisualization : imp;
        
        sourceImage.setSlice(currentSlice);
        
        // Apply view settings if set
        if (!showingFlowViz && viewMin != null && viewMax != null) {
            sourceImage.getProcessor().setMinAndMax(viewMin, viewMax);
        }
        
        // Tell ImageJ to update its cached image after slice change
        sourceImage.updateImage();
        
        // Use ImageJ's cached image - this reuses existing BufferedImage/raster
        // Much faster than getBufferedImage() which creates new objects
        Image img = sourceImage.getImage();
        if (img instanceof BufferedImage) {
            currentImage = (BufferedImage) img;
        } else if (img != null) {
            // Convert AWT Image to BufferedImage only if needed
            if (currentImage == null || 
                currentImage.getWidth() != img.getWidth(null) || 
                currentImage.getHeight() != img.getHeight(null)) {
                currentImage = new BufferedImage(img.getWidth(null), img.getHeight(null), BufferedImage.TYPE_INT_RGB);
            }
            Graphics2D g = currentImage.createGraphics();
            g.drawImage(img, 0, 0, null);
            g.dispose();
        }
        refreshOnionSkin();
        
        imageLabel.repaint();
    }
    
    /**
     * Schedule annotation list refresh with delay.
     * Coalesces rapid updates during scrolling.
     */
    private void scheduleAnnotationRefresh() {
        if (annotationRefreshTimer == null) {
            annotationRefreshTimer = new javax.swing.Timer(150, e -> {
                refreshAnnotationList();
            });
            annotationRefreshTimer.setRepeats(false);
        }
        annotationRefreshTimer.restart();
    }

    private void loadSliceImage() {
        if (imp == null) return;
        
        ImagePlus sourceImage = showingFlowViz && flowVisualization != null ? flowVisualization : imp;
        
        sourceImage.setSlice(currentSlice);
        ImageProcessor ip = sourceImage.getProcessor().duplicate();
        
        if (!showingFlowViz && viewMin != null && viewMax != null) {
            ip.setMinAndMax(viewMin, viewMax);
        }
        
        // Force auto-contrast for AVI files if the image appears to be blank
        // This handles cases where AVI files have unusual pixel value ranges
        if (currentVideoPath != null && currentVideoPath.toLowerCase().endsWith(".avi")) {
            double min = ip.getMin();
            double max = ip.getMax();
            
            // If range is invalid or image appears blank, auto-adjust
            if (max <= min || max == 0) {
                ip.resetMinAndMax();
                min = ip.getMin();
                max = ip.getMax();
                
                // If still problematic, use percentile-based adjustment
                if (max <= min || max < 10) {
                    double[] range = computePercentileWindow(ip, 0.01, 0.99, 4);
                    if (range[1] > range[0]) {
                        ip.setMinAndMax(range[0], range[1]);
                    }
                }
            }
        }
        
        currentImage = ip.getBufferedImage();
        refreshOnionSkin();
        
        imageLabel.repaint();
    }
    
    /**
     * Get video dimensions without loading the full image into memory.
     * Uses TIFF metadata for TIFF files, and reads only first frame header for AVI.
     * @param path Path to video file
     * @return int array [width, height] or null if failed
     */
    private int[] getVideoDimensionsLightweight(String path) {
        try {
            String lowerPath = path.toLowerCase();
            
            if (lowerPath.endsWith(".tif") || lowerPath.endsWith(".tiff")) {
                // For TIFF files, use FileInfo which reads only metadata
                FileInfo[] info = Opener.getTiffFileInfo(path);
                if (info != null && info.length > 0) {
                    return new int[] { info[0].width, info[0].height };
                }
            } else if (lowerPath.endsWith(".avi")) {
                // For AVI files, we need to read just the header
                // ImageJ's AVI reader unfortunately loads frames, so we use a minimal approach
                // Try to read just the first frame to get dimensions
                try {
                    // Use RandomAccessFile to read AVI header directly
                    try (RandomAccessFile raf = new RandomAccessFile(path, "r")) {
                        // AVI header structure: RIFF....AVI LIST....hdrl avih
                        byte[] buffer = new byte[64];
                        raf.read(buffer);
                        
                        // Check for RIFF header
                        String riff = new String(buffer, 0, 4);
                        String avi = new String(buffer, 8, 4);
                        
                        if ("RIFF".equals(riff) && "AVI ".equals(avi)) {
                            // Search for avih chunk (main AVI header)
                            raf.seek(32); // Skip to approximate location
                            byte[] searchBuffer = new byte[1024];
                            raf.read(searchBuffer);
                            
                            String searchStr = new String(searchBuffer);
                            int avihPos = searchStr.indexOf("avih");
                            
                            if (avihPos >= 0) {
                                // avih chunk found, width and height are at offsets 32 and 36 from chunk start
                                raf.seek(32 + avihPos + 8 + 32); // +8 for chunk header, +32 for dwWidth offset
                                
                                // Read width (little-endian int)
                                int width = raf.read() | (raf.read() << 8) | (raf.read() << 16) | (raf.read() << 24);
                                int height = raf.read() | (raf.read() << 8) | (raf.read() << 16) | (raf.read() << 24);
                                
                                if (width > 0 && height > 0 && width < 50000 && height < 50000) {
                                    return new int[] { width, height };
                                }
                            }
                        }
                    }
                } catch (Exception e) {
                    // If direct header reading fails, fall through to slow method
                    System.err.println("Direct AVI header read failed: " + e.getMessage());
                }
                
                // Fallback: try to get dimensions via ImageJ's Virtual Stack (doesn't load all frames)
                try {
                    ij.plugin.AVI_Reader reader = new ij.plugin.AVI_Reader();
                    // Use virtual stack to avoid loading all frames
                    ImagePlus aviImp = reader.openVirtual(path);
                    if (aviImp != null) {
                        int[] dims = new int[] { aviImp.getWidth(), aviImp.getHeight() };
                        aviImp.close();
                        return dims;
                    }
                } catch (Exception e) {
                    System.err.println("Virtual AVI open failed: " + e.getMessage());
                }
            }
            
            // Fallback for other formats or if above methods fail
            // This is the slow method that loads the image
            setStatus("Reading dimensions (fallback method)...");
            ImagePlus tempImp = new Opener().openImage(path);
            if (tempImp != null) {
                int[] dims = new int[] { tempImp.getWidth(), tempImp.getHeight() };
                tempImp.close(); // Free memory immediately
                return dims;
            }
            
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Error reading dimensions: " + e.getMessage());
        }
        
        return null;
    }

    private ImagePlus loadWithOptionalResize(String videoPath, int targetWidth, int targetHeight) {
        /**
         * Load video file and optionally resize it to target dimensions.
         * First tries fast Python compression (OpenCV + tifffile), then falls back to
         * memory-efficient frame-by-frame loading if Python is unavailable.
         * If targetWidth or targetHeight is <= 0, no resizing is performed.
         */
        boolean shouldResize = (targetWidth > 0 && targetHeight > 0);
        
        if (!shouldResize) {
            // No resizing - just load normally
            setStatus("Loading video at original resolution...");
            ImagePlus imp = new Opener().openImage(videoPath);
            if (imp != null) {
                scaleFactorX = 1.0;
                scaleFactorY = 1.0;
                isAviDownsampled = false;
                setStatus(String.format("Loaded at original resolution: %dx%d (%d frames)", 
                    imp.getWidth(), imp.getHeight(), imp.getStackSize()));
            }
            return imp;
        }
        
        // Try fast Python compression first (10-50x faster than Java)
        try {
            String compressedPath = compressVideoFast(videoPath, targetWidth, targetHeight);
            if (compressedPath != null) {
                setStatus("Loading compressed video...");
                ImagePlus imp = new Opener().openImage(compressedPath);
                if (imp != null) {
                    // Get original dimensions for scale factors
                    int[] dims = getVideoDimensionsLightweight(videoPath);
                    if (dims != null) {
                        scaleFactorX = (double) dims[0] / targetWidth;
                        scaleFactorY = (double) dims[1] / targetHeight;
                    } else {
                        scaleFactorX = 1.0;
                        scaleFactorY = 1.0;
                    }
                    isAviDownsampled = true;
                    setStatus(String.format("Loaded compressed video: %dx%d (%d frames)", 
                        imp.getWidth(), imp.getHeight(), imp.getStackSize()));
                    return imp;
                }
            }
        } catch (Exception e) {
            System.err.println("[FastCompress] Failed, falling back to Java: " + e.getMessage());
        }
        
        // Fall back to Java frame-by-frame loading
        setStatus("Loading and resizing video frame-by-frame...");
        
        try {
            String lowerPath = videoPath.toLowerCase();
            
            // Get dimensions first (lightweight)
            int[] dims = getVideoDimensionsLightweight(videoPath);
            if (dims == null) {
                setStatus("Could not read video dimensions");
                return null;
            }
            int origWidth = dims[0];
            int origHeight = dims[1];
            
            // Calculate scale factors for coordinate mapping
            scaleFactorX = (double) origWidth / targetWidth;
            scaleFactorY = (double) origHeight / targetHeight;
            isAviDownsampled = true;
            
            setStatus(String.format("Resizing %dx%d -> %dx%d (scale: %.2fx, %.2fx)", 
                origWidth, origHeight, targetWidth, targetHeight, scaleFactorX, scaleFactorY));
            
            // Create output stack
            ij.ImageStack resizedStack = new ij.ImageStack(targetWidth, targetHeight);
            
            if (lowerPath.endsWith(".tif") || lowerPath.endsWith(".tiff")) {
                // For TIFF: Use TiffDecoder to read frames one at a time
                return loadAndResizeTiffFrameByFrame(videoPath, targetWidth, targetHeight, resizedStack);
            } else if (lowerPath.endsWith(".avi")) {
                // For AVI: Use virtual stack to load frames one at a time
                return loadAndResizeAviFrameByFrame(videoPath, targetWidth, targetHeight, resizedStack);
            } else {
                // Unknown format - try normal loading as fallback
                setStatus("Unknown format, using standard loading...");
                ImagePlus origImp = new Opener().openImage(videoPath);
                if (origImp == null) return null;
                
                int nSlices = origImp.getStackSize();
                for (int i = 1; i <= nSlices; i++) {
                    origImp.setSlice(i);
                    ImageProcessor ip = origImp.getProcessor().duplicate();
                    ImageProcessor resizedIp = ip.resize(targetWidth, targetHeight, true);
                    resizedStack.addSlice("", resizedIp);
                    
                    if (i % 50 == 0) {
                        setStatus(String.format("Resizing frame %d/%d...", i, nSlices));
                    }
                }
                origImp.close();
                
                ImagePlus resizedImp = new ImagePlus(videoPath, resizedStack);
                setStatus("Resizing complete");
                return resizedImp;
            }
            
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Error loading/resizing video: " + e.getMessage());
            return null;
        }
    }
    
    /**
     * Load and resize TIFF file frame-by-frame using TiffDecoder.
     * This avoids loading the entire stack into memory at once.
     */
    private ImagePlus loadAndResizeTiffFrameByFrame(String tiffPath, int targetWidth, int targetHeight, 
                                                     ij.ImageStack resizedStack) {
        try {
            // Get file info to know how many frames and their structure
            FileInfo[] infos = Opener.getTiffFileInfo(tiffPath);
            if (infos == null || infos.length == 0) {
                setStatus("Could not read TIFF file info");
                return null;
            }
            
            int nFrames = infos.length;
            if (nFrames == 1 && infos[0].nImages > 1) {
                // Single FileInfo with multiple images (common for stacks)
                nFrames = infos[0].nImages;
            }
            
            setStatus(String.format("Processing %d frames...", nFrames));
            
            // Use Opener to load one frame at a time
            Opener opener = new Opener();
            
            for (int i = 1; i <= nFrames; i++) {
                // Load single frame using the (path, frameNumber) variant
                ImagePlus singleFrame = opener.openImage(tiffPath, i);
                
                if (singleFrame == null) {
                    setStatus(String.format("Warning: Could not load frame %d", i));
                    continue;
                }
                
                // Get processor and resize
                ImageProcessor ip = singleFrame.getProcessor();
                ImageProcessor resizedIp = ip.resize(targetWidth, targetHeight, true);
                resizedStack.addSlice("", resizedIp);
                
                // Close the single frame to free memory immediately
                singleFrame.close();
                singleFrame = null;
                
                if (i % 20 == 0) {
                    setStatus(String.format("Resizing frame %d/%d...", i, nFrames));
                    // Suggest garbage collection periodically
                    System.gc();
                }
            }
            
            if (resizedStack.size() == 0) {
                setStatus("No frames were loaded successfully");
                return null;
            }
            
            ImagePlus resizedImp = new ImagePlus(tiffPath, resizedStack);
            setStatus(String.format("Resizing complete (%d frames)", resizedStack.size()));
            return resizedImp;
            
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Error loading TIFF: " + e.getMessage());
            return null;
        }
    }
    
    /**
     * Load TIFF file with correct frame count detection.
     * Uses virtual stack for large files to avoid memory issues.
     * ImageJ TiffDecoder correctly parses the "images=" property from ImageJ-style TIFFs.
     */
    private ImagePlus loadTiffWithCorrectFrameCount(String tiffPath) {
        try {
            File tiffFile = new File(tiffPath);
            String directory = tiffFile.getParent();
            String name = tiffFile.getName();
            long fileSize = tiffFile.length();
            
            if (directory != null && !directory.endsWith(File.separator)) {
                directory = directory + File.separator;
            }
            
            // Get expected frame count from FileInfo first
            FileInfo[] infos = Opener.getTiffFileInfo(tiffPath);
            int expectedFrames = 0;
            if (infos != null && infos.length > 0) {
                expectedFrames = infos.length;
                if (expectedFrames == 1 && infos[0].nImages > 1) {
                    expectedFrames = infos[0].nImages;
                }
            }
            System.out.println("[TIFF] Expected " + expectedFrames + " frames based on FileInfo (file size: " + 
                (fileSize / (1024*1024)) + " MB)");
            
            // For large files (> 500MB), use virtual stack to avoid OutOfMemoryError
            // Virtual stack reads frames on-demand from disk
            if (fileSize > 500L * 1024 * 1024) {
                System.out.println("[TIFF] Large file detected, using virtual stack for memory efficiency");
                try {
                    setStatus("Loading with virtual stack (memory-efficient)...");
                    ImagePlus imp = IJ.openVirtual(tiffPath);
                    if (imp != null && imp.getStackSize() > 0) {
                        int loadedFrames = imp.getStackSize();
                        System.out.println("[TIFF] Virtual stack loaded " + loadedFrames + " frames");
                        setStatus(String.format("Loaded (virtual): %dx%d (%d frames)", 
                            imp.getWidth(), imp.getHeight(), loadedFrames));
                        return imp;
                    }
                } catch (Exception e) {
                    System.out.println("[TIFF] Virtual stack failed: " + e.getMessage());
                }
            }
            
            // Method 1: Use native ImageJ Opener.openTiff() for smaller files
            try {
                setStatus("Loading with ImageJ TiffDecoder...");
                Opener opener = new Opener();
                ImagePlus imp = opener.openTiff(directory, name);
                
                if (imp != null && imp.getStackSize() > 0) {
                    int loadedFrames = imp.getStackSize();
                    System.out.println("[TIFF] ImageJ TiffDecoder loaded " + loadedFrames + " frames");
                    
                    // Check if we got all expected frames (OutOfMemoryError causes partial loading)
                    if (expectedFrames > 0 && loadedFrames < expectedFrames) {
                        System.out.println("[TIFF] Warning: Only loaded " + loadedFrames + " of " + expectedFrames + 
                            " frames - likely out of memory. Trying virtual stack...");
                        imp.close();
                        
                        // Retry with virtual stack
                        setStatus("Retrying with virtual stack...");
                        ImagePlus virtualImp = IJ.openVirtual(tiffPath);
                        if (virtualImp != null && virtualImp.getStackSize() >= expectedFrames) {
                            System.out.println("[TIFF] Virtual stack recovered all " + virtualImp.getStackSize() + " frames");
                            setStatus(String.format("Loaded (virtual): %dx%d (%d frames)", 
                                virtualImp.getWidth(), virtualImp.getHeight(), virtualImp.getStackSize()));
                            return virtualImp;
                        }
                    }
                    
                    setStatus(String.format("Loaded: %dx%d (%d frames)", 
                        imp.getWidth(), imp.getHeight(), loadedFrames));
                    return imp;
                }
            } catch (OutOfMemoryError oom) {
                System.out.println("[TIFF] OutOfMemoryError - trying virtual stack");
                setStatus("Memory limit reached, trying virtual stack...");
                ImagePlus virtualImp = IJ.openVirtual(tiffPath);
                if (virtualImp != null && virtualImp.getStackSize() > 0) {
                    System.out.println("[TIFF] Virtual stack loaded " + virtualImp.getStackSize() + " frames");
                    return virtualImp;
                }
            } catch (Exception e) {
                System.out.println("[TIFF] TiffDecoder failed: " + e.getMessage());
            }
            
            // Method 2: Try Bio-Formats with virtual stack
            try {
                setStatus("Loading with Bio-Formats (virtual)...");
                String options = "open=[" + tiffPath + "] view=Hyperstack stack_order=XYCZT use_virtual_stack";
                IJ.run("Bio-Formats Importer", options);
                ImagePlus imp = IJ.getImage();
                if (imp != null && imp.getStackSize() > 0) {
                    int loadedFrames = imp.getStackSize();
                    System.out.println("[TIFF] Bio-Formats loaded " + loadedFrames + " frames");
                    setStatus(String.format("Loaded via Bio-Formats: %dx%d (%d frames)", 
                        imp.getWidth(), imp.getHeight(), loadedFrames));
                    return imp;
                }
            } catch (Exception e) {
                System.out.println("[TIFF] Bio-Formats not available: " + e.getMessage());
            }
            
            // Method 3: Fall back to standard IJ.openImage
            try {
                setStatus("Loading with standard ImageJ...");
                ImagePlus imp = IJ.openImage(tiffPath);
                if (imp != null && imp.getStackSize() > 0) {
                    System.out.println("[TIFF] Standard loader returned " + imp.getStackSize() + " frames");
                    setStatus(String.format("Loaded: %dx%d (%d frames)", 
                        imp.getWidth(), imp.getHeight(), imp.getStackSize()));
                    return imp;
                }
            } catch (Exception e) {
                System.err.println("[TIFF] Standard loading failed: " + e.getMessage());
            }
            
            // Final fallback: suggest compression
            setStatus("Could not load file - try compression option");
            JOptionPane.showMessageDialog(frame,
                "Could not load this TIFF file at full resolution.\n\n" +
                "Please use the compression option when loading.\n" +
                "The compression path correctly handles all frames.",
                "Load Error",
                JOptionPane.WARNING_MESSAGE);
            return null;
            
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Error loading TIFF: " + e.getMessage());
            return null;
        }
    }
    
    /**
     * Load and resize AVI file frame-by-frame using virtual stack.
     * This avoids loading the entire video into memory at once.
     */
    private ImagePlus loadAndResizeAviFrameByFrame(String aviPath, int targetWidth, int targetHeight,
                                                    ij.ImageStack resizedStack) {
        try {
            // Use AVI_Reader with virtual stack
            ij.plugin.AVI_Reader reader = new ij.plugin.AVI_Reader();
            ImagePlus virtualAvi = reader.openVirtual(aviPath);
            
            if (virtualAvi == null) {
                setStatus("Could not open AVI as virtual stack");
                return null;
            }
            
            int nFrames = virtualAvi.getStackSize();
            setStatus(String.format("Processing %d frames...", nFrames));
            
            ij.ImageStack virtualStack = virtualAvi.getStack();
            
            for (int i = 1; i <= nFrames; i++) {
                // Get processor for this frame (virtual stack loads on demand)
                ImageProcessor ip = virtualStack.getProcessor(i);
                
                // Resize
                ImageProcessor resizedIp = ip.resize(targetWidth, targetHeight, true);
                resizedStack.addSlice("", resizedIp);
                
                if (i % 20 == 0) {
                    setStatus(String.format("Resizing frame %d/%d...", i, nFrames));
                    // Virtual stacks should manage memory, but help with GC
                    System.gc();
                }
            }
            
            // Close virtual stack
            virtualAvi.close();
            
            if (resizedStack.size() == 0) {
                setStatus("No frames were loaded successfully");
                return null;
            }
            
            ImagePlus resizedImp = new ImagePlus(aviPath, resizedStack);
            setStatus(String.format("Resizing complete (%d frames)", resizedStack.size()));
            return resizedImp;
            
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Error loading AVI: " + e.getMessage());
            return null;
        }
    }
    
    /**
     * Save the compressed/resized video to a temporary TIFF file for backend operations.
     * This ensures the Python backend works with the compressed data, not the original.
     * @param compressedImp The compressed ImagePlus
     * @param originalPath The original video path (used for naming)
     * @return Path to the temp file, or null on failure
     */
    private String saveCompressedVideoToTemp(ImagePlus compressedImp, String originalPath) {
        try {
            // Clean up any existing temp compressed file before creating a new one
            cleanupTempVideoFile();
            
            // Create temp file in same directory as original (for WSL path compatibility)
            File originalFile = new File(originalPath);
            String baseName = originalFile.getName().replaceFirst("\\.[^.]+$", "");
            String tempFileName = baseName + "_compressed_" + System.currentTimeMillis() + ".tif";
            File tempFile = new File(originalFile.getParent(), tempFileName);
            
            setStatus("Saving compressed video for backend processing...");
            
            // Use ImageJ's FileSaver to save as TIFF
            ij.io.FileSaver saver = new ij.io.FileSaver(compressedImp);
            boolean saved = saver.saveAsTiffStack(tempFile.getAbsolutePath());
            
            if (saved) {
                tempCompressedVideoPath = tempFile.getAbsolutePath();
                setStatus(String.format("Compressed video saved: %s", tempFileName));
                return tempFile.getAbsolutePath();
            } else {
                setStatus("Failed to save compressed video");
                return null;
            }
            
        } catch (Exception e) {
            e.printStackTrace();
            setStatus("Error saving compressed video: " + e.getMessage());
            return null;
        }
    }
    
    /**
     * Fast video compression using Python backend (OpenCV + tifffile).
     * This is 10-50x faster than ImageJ's frame-by-frame approach for large videos.
     * The bash script will automatically start the server if needed.
     * 
     * @param inputPath Path to the original video file
     * @param targetWidth Target width in pixels
     * @param targetHeight Target height in pixels
     * @return Path to the compressed temp file, or null on failure
     */
    private String compressVideoFast(String inputPath, int targetWidth, int targetHeight) {
        System.out.println("[FastCompress] === Starting fast compression ===");
        System.out.println("[FastCompress] serverAvailable: " + serverAvailable);
        
        // Clean up any existing temp compressed file before creating a new one
        cleanupTempVideoFile();
        
        try {
            // Create output path in same directory as input (for WSL compatibility)
            File inputFile = new File(inputPath);
            String baseName = inputFile.getName().replaceFirst("\\.[^.]+$", "");
            String tempFileName = baseName + "_compressed_" + System.currentTimeMillis() + ".tif";
            File tempFile = new File(inputFile.getParent(), tempFileName);
            String outputPath = tempFile.getAbsolutePath();
            
            System.out.println("[FastCompress] Input: " + inputPath);
            System.out.println("[FastCompress] Output: " + outputPath);
            System.out.println("[FastCompress] Target: " + targetWidth + "x" + targetHeight);
            
            setStatus("Fast compression via Python (OpenCV)...");
            
            List<String> args = new ArrayList<>();
            args.add("compress_video");
            args.add("--input");
            args.add(inputPath);
            args.add("--output");
            args.add(outputPath);
            args.add("--width");
            args.add(String.valueOf(targetWidth));
            args.add("--height");
            args.add(String.valueOf(targetHeight));
            
            long startTime = System.currentTimeMillis();
            JSONObject response = runServerCommand(args);
            long elapsedMs = System.currentTimeMillis() - startTime;
            if (!tempFile.exists()) {
                System.err.println("[FastCompress] Engine reported success but wrote no file: " + response);
                return null;
            }
            System.out.println("[FastCompress] Success in " + elapsedMs + "ms");
            setStatus(String.format("Fast compression complete in %.1fs", elapsedMs / 1000.0));
            tempCompressedVideoPath = outputPath;
            return outputPath;
            
        } catch (Exception e) {
            System.err.println("[FastCompress] Exception: " + e.getMessage());
            e.printStackTrace();
            return null;
        }
    }
    
    /**
     * Clean up temporary compressed video file.
     */
    private void cleanupTempVideoFile() {
        if (tempCompressedVideoPath != null) {
            try {
                File tempFile = new File(tempCompressedVideoPath);
                if (tempFile.exists()) {
                    boolean deleted = tempFile.delete();
                    if (deleted) {
                        System.out.println("Cleaned up temp file: " + tempCompressedVideoPath);
                    }
                }
            } catch (Exception e) {
                System.err.println("Failed to clean up temp file: " + e.getMessage());
            }
            tempCompressedVideoPath = null;
        }
    }
    
    /**
     * Send a clear_cache command to the tracking server to free memory from previous video.
     * This is called when opening a new video to ensure the old flow data is freed.
     */
    private void clearServerFlowCache() {
        if (!serverAvailable) return;
        try {
            // Nothing to clear when the engine is not running, so do not start it.
            JSONObject resp = requestServer(new JSONObject().put("command", "clear_cache"), false, 10_000);
            if ("ok".equals(resp.optString("status"))) {
                System.out.println("Server flow cache cleared: " + resp.optString("message"));
            } else {
                System.err.println("Cache clear response: " + resp);
            }
        } catch (IOException e) {
            // Silent fail - cache clearing is optional optimization
            System.err.println("Could not clear server cache: " + e.getMessage());
        }
    }
    
    /**
     * Free the engine's flow cache before another flow is computed or loaded.
     */
    private void clearMemoryBeforeSwitch() {
        if (!serverAvailable) {
            System.out.println("[Memory] Server not available, skipping cleanup");
            return;
        }
        try {
            // Nothing to free when the engine is not running, so do not start it.
            JSONObject resp = requestServer(new JSONObject().put("command", "clear_memory"), false, 15_000);
            if ("ok".equals(resp.optString("status"))) {
                System.out.println("[Memory] " + resp.optString("message", "Cleanup successful"));
            } else {
                System.err.println("[Memory] Unexpected response: " + resp);
            }
        } catch (InterruptedIOException e) {
            Thread.currentThread().interrupt();
            System.out.println("[Memory] Cleanup interrupted (operation cancelled)");
        } catch (TrackingServerClient.ServerUnavailableException e) {
            System.out.println("[Memory] Tracking engine not running; nothing to clear");
        } catch (IOException e) {
            System.err.println("[Memory] Could not clear memory: " + e.getMessage());
        }
    }
    
    /**
     * Shows a dialog asking the user if they want to compress/resize the video.
     * If yes, prompts for target resolution.
     * @return int array [targetWidth, targetHeight] or null if user cancels, [0,0] if no compression
     */
    // Special return values for compression dialog flow control
    private static final int COMPRESSION_RESULT_CANCELLED = -1;
    private static final int COMPRESSION_RESULT_KEEP_ORIGINAL = 0;
    private static final int COMPRESSION_RESULT_COMPRESS = 1;
    private static final int COMPRESSION_RESULT_FILE_EXPLORER = -2;
    
    /**
     * Shows compression dialog with options: Keep Original, Compress, or File Explorer.
     * @return int array with result codes:
     *         null = cancelled (closed dialog)
     *         [0, 0] = Keep original
     *         [1, 1] = User wants to compress (caller should show resolution dialog)
     *         [-2, -2] = User wants to go back to file explorer
     */
    private int[] showCompressionDialog(int origWidth, int origHeight) {
        // Create custom dialog with dark theme
        JDialog dialog = new JDialog(frame, "Video Compression", true);
        dialog.setLayout(new BorderLayout(10, 10));
        styleDialog(dialog);
        
        JPanel contentPanel = new JPanel(new BorderLayout(15, 15));
        contentPanel.setBackground(PANEL_BG);
        contentPanel.setBorder(BorderFactory.createEmptyBorder(20, 25, 20, 25));
        
        // Title and info
        JLabel titleLabel = new JLabel("Video Compression Options", Icons.of(Icons.Kind.INFO, 18, null), SwingConstants.LEADING);
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY_COLOR);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        // Info panel
        JPanel infoPanel = new JPanel();
        infoPanel.setLayout(new BoxLayout(infoPanel, BoxLayout.Y_AXIS));
        infoPanel.setBackground(PANEL_BG);
        infoPanel.setBorder(BorderFactory.createEmptyBorder(10, 0, 10, 0));
        
        JLabel sizeLabel = new JLabel(String.format("Original resolution: %d × %d pixels", origWidth, origHeight));
        sizeLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        sizeLabel.setForeground(TEXT_PRIMARY_COLOR);
        sizeLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        infoPanel.add(sizeLabel);
        infoPanel.add(Box.createVerticalStrut(15));
        
        JLabel questionLabel = new JLabel("Would you like to compress (resize) this video?");
        questionLabel.setFont(new Font("Segoe UI", Font.BOLD, 13));
        questionLabel.setForeground(TEXT_PRIMARY_COLOR);
        questionLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        infoPanel.add(questionLabel);
        infoPanel.add(Box.createVerticalStrut(10));
        
        // Pros/Cons explanation
        String explanation = "<html><body style='width: 350px;'>" +
            "<p style='color: " + String.format("#%02x%02x%02x", ACCENT_GREEN.getRed(), ACCENT_GREEN.getGreen(), ACCENT_GREEN.getBlue()) + ";'><b>Benefits of compression:</b></p>" +
            "<ul style='margin-left: 15px; color: " + String.format("#%02x%02x%02x", TEXT_SECONDARY_COLOR.getRed(), TEXT_SECONDARY_COLOR.getGreen(), TEXT_SECONDARY_COLOR.getBlue()) + ";'>" +
            "<li>Uses less memory</li>" +
            "<li>Faster algorithm execution (optical flow, tracking)</li>" +
            "<li>Quicker display updates</li>" +
            "</ul>" +
            "<p style='color: " + String.format("#%02x%02x%02x", ACCENT_RED.getRed(), ACCENT_RED.getGreen(), ACCENT_RED.getBlue()) + ";'><b>Drawbacks of compression:</b></p>" +
            "<ul style='margin-left: 15px; color: " + String.format("#%02x%02x%02x", TEXT_SECONDARY_COLOR.getRed(), TEXT_SECONDARY_COLOR.getGreen(), TEXT_SECONDARY_COLOR.getBlue()) + ";'>" +
            "<li>Loss of image detail and fine features</li>" +
            "<li>May affect tracking accuracy for small objects</li>" +
            "<li>Cannot recover original resolution later</li>" +
            "</ul></body></html>";
        JLabel explanationLabel = new JLabel(explanation);
        explanationLabel.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        explanationLabel.setForeground(TEXT_SECONDARY_COLOR);
        explanationLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        infoPanel.add(explanationLabel);
        
        contentPanel.add(infoPanel, BorderLayout.CENTER);
        
        // Button panel - use FlowLayout with CENTER alignment for better spacing
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.CENTER, 10, 0));
        buttonPanel.setBackground(PANEL_BG);
        
        final int[] result = new int[] {COMPRESSION_RESULT_CANCELLED, COMPRESSION_RESULT_CANCELLED}; // -1 means cancelled
        
        // File Explorer button - allows user to select a different video
        JButton fileExplorerButton = createStyledButton("File Explorer");
        fileExplorerButton.setToolTipText("Go back to file explorer to select a different video");
        fileExplorerButton.addActionListener(e -> {
            result[0] = COMPRESSION_RESULT_FILE_EXPLORER;
            result[1] = COMPRESSION_RESULT_FILE_EXPLORER;
            dialog.dispose();
        });
        
        JButton noButton = createStyledButton("Keep Original");
        noButton.setToolTipText("Load video at full resolution without compression");
        noButton.addActionListener(e -> {
            result[0] = COMPRESSION_RESULT_KEEP_ORIGINAL;
            result[1] = COMPRESSION_RESULT_KEEP_ORIGINAL;
            dialog.dispose();
        });
        
        JButton yesButton = createAccentButton("Compress", null);
        yesButton.setToolTipText("Choose a target resolution to reduce video size");
        yesButton.addActionListener(e -> {
            result[0] = COMPRESSION_RESULT_COMPRESS; // Flag to show resolution dialog
            result[1] = COMPRESSION_RESULT_COMPRESS;
            dialog.dispose();
        });
        
        buttonPanel.add(fileExplorerButton);
        buttonPanel.add(noButton);
        buttonPanel.add(yesButton);
        contentPanel.add(buttonPanel, BorderLayout.SOUTH);
        
        dialog.add(contentPanel);
        dialog.pack();
        dialog.setMinimumSize(new Dimension(500, 370));
        dialog.setLocationRelativeTo(frame);
        dialog.setVisible(true);
        
        // Return the result array directly - caller handles interpretation
        // null = closed dialog, [0,0] = keep original, [1,1] = compress, [-2,-2] = file explorer
        if (result[0] == COMPRESSION_RESULT_CANCELLED) {
            return null; // User closed dialog
        }
        
        return new int[] {result[0], result[1]};
    }
    
    /**
     * Shows a dialog for user to input target resolution.
     * @return int array [targetWidth, targetHeight] or null if cancelled
     */
    private int[] showResolutionInputDialog(int origWidth, int origHeight) {
        JDialog dialog = new JDialog(frame, "Enter Target Resolution", true);
        dialog.setLayout(new BorderLayout(10, 10));
        styleDialog(dialog);
        
        JPanel contentPanel = new JPanel(new BorderLayout(15, 15));
        contentPanel.setBackground(PANEL_BG);
        contentPanel.setBorder(BorderFactory.createEmptyBorder(20, 25, 20, 25));
        
        // Title
        JLabel titleLabel = new JLabel("Set Target Resolution", Icons.of(Icons.Kind.RESIZE, 18, null), SwingConstants.LEADING);
        titleLabel.setFont(new Font("Segoe UI Semibold", Font.BOLD, 16));
        titleLabel.setForeground(TEXT_PRIMARY_COLOR);
        contentPanel.add(titleLabel, BorderLayout.NORTH);
        
        // Input panel
        JPanel inputPanel = new JPanel(new GridBagLayout());
        inputPanel.setBackground(PANEL_BG);
        GridBagConstraints gbc = new GridBagConstraints();
        gbc.insets = new Insets(8, 5, 8, 5);
        gbc.anchor = GridBagConstraints.WEST;
        
        // Calculate aspect ratio for preset generation
        double aspectRatio = (double) origWidth / origHeight;
        
        JLabel origLabel = new JLabel(String.format("Original: %d × %d (aspect ratio: %.2f:1)", origWidth, origHeight, aspectRatio));
        origLabel.setForeground(TEXT_SECONDARY_COLOR);
        origLabel.setFont(new Font("Segoe UI", Font.ITALIC, 12));
        gbc.gridx = 0; gbc.gridy = 0; gbc.gridwidth = 4;
        inputPanel.add(origLabel, gbc);
        
        // Suggested resolutions (preserving aspect ratio)
        JLabel suggestLabel = new JLabel("Suggested resolutions (preserving aspect ratio):");
        suggestLabel.setForeground(TEXT_SECONDARY_COLOR);
        suggestLabel.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        gbc.gridy = 1;
        inputPanel.add(suggestLabel, gbc);
        
        // Generate default resolution preserving aspect ratio (target ~768 on larger dimension)
        int defaultWidth, defaultHeight;
        if (origWidth >= origHeight) {
            defaultWidth = Math.min(768, origWidth);
            defaultHeight = (int) Math.round((double) defaultWidth / aspectRatio);
        } else {
            defaultHeight = Math.min(768, origHeight);
            defaultWidth = (int) Math.round((double) defaultHeight * aspectRatio);
        }
        // Ensure dimensions are even (required by many video codecs)
        defaultWidth = (defaultWidth / 2) * 2;
        defaultHeight = (defaultHeight / 2) * 2;
        
        // Width input
        gbc.gridwidth = 1;
        gbc.gridy = 2;
        gbc.gridx = 0;
        JLabel widthLabel = new JLabel("Width:");
        widthLabel.setForeground(TEXT_PRIMARY_COLOR);
        inputPanel.add(widthLabel, gbc);
        
        gbc.gridx = 1;
        JTextField widthField = createConfigTextField(String.valueOf(defaultWidth), 6);
        inputPanel.add(widthField, gbc);
        
        gbc.gridx = 2;
        JLabel heightLabel = new JLabel("Height:");
        heightLabel.setForeground(TEXT_PRIMARY_COLOR);
        inputPanel.add(heightLabel, gbc);
        
        gbc.gridx = 3;
        JTextField heightField = createConfigTextField(String.valueOf(defaultHeight), 6);
        inputPanel.add(heightField, gbc);
        
        // Generate aspect-ratio preserving presets
        JPanel presetPanel = new JPanel(new FlowLayout(FlowLayout.LEFT, 5, 5));
        presetPanel.setBackground(PANEL_BG);
        
        // Generate presets at 75%, 50%, 33%, and 25% of original size
        double[] scaleFactors = {0.75, 0.5, 0.33, 0.25};
        List<int[]> validPresets = new ArrayList<>();
        
        for (double scale : scaleFactors) {
            int tw = (int) Math.round(origWidth * scale);
            int th = (int) Math.round(origHeight * scale);
            // Ensure even dimensions
            tw = (tw / 2) * 2;
            th = (th / 2) * 2;
            // Only add if reasonable size (at least 64 pixels)
            if (tw >= 64 && th >= 64) {
                validPresets.add(new int[]{tw, th});
            }
        }
        
        // Also add some fixed target sizes if they're smaller than original
        int[] targetSizes = {512, 768, 1024};
        for (int target : targetSizes) {
            int tw, th;
            if (origWidth >= origHeight) {
                tw = target;
                th = (int) Math.round((double) target / aspectRatio);
            } else {
                th = target;
                tw = (int) Math.round((double) target * aspectRatio);
            }
            tw = (tw / 2) * 2;
            th = (th / 2) * 2;
            if (tw < origWidth && th < origHeight && tw >= 64 && th >= 64) {
                // Check if not duplicate
                boolean isDup = false;
                for (int[] existing : validPresets) {
                    if (Math.abs(existing[0] - tw) < 10 && Math.abs(existing[1] - th) < 10) {
                        isDup = true;
                        break;
                    }
                }
                if (!isDup) {
                    validPresets.add(new int[]{tw, th});
                }
            }
        }
        
        // Sort by width
        validPresets.sort((a, b) -> Integer.compare(a[0], b[0]));
        
        // Limit to 5 presets, keeping diverse selection
        if (validPresets.size() > 5) {
            List<int[]> limited = new ArrayList<>();
            int step = Math.max(1, validPresets.size() / 5);
            for (int i = 0; i < validPresets.size() && limited.size() < 5; i += step) {
                limited.add(validPresets.get(i));
            }
            validPresets = limited;
        }
        
        for (int[] preset : validPresets) {
            JButton presetBtn = new JButton(preset[0] + "×" + preset[1]);
            presetBtn.setFont(new Font("Segoe UI", Font.PLAIN, 10));
            presetBtn.setBackground(SECONDARY_BG);
            presetBtn.setForeground(TEXT_SECONDARY_COLOR);
            presetBtn.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(BORDER_COLOR),
                BorderFactory.createEmptyBorder(3, 8, 3, 8)
            ));
            presetBtn.setFocusPainted(false);
            presetBtn.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
            final int w = preset[0], h = preset[1];
            presetBtn.addActionListener(e -> {
                widthField.setText(String.valueOf(w));
                heightField.setText(String.valueOf(h));
            });
            presetPanel.add(presetBtn);
        }
        
        gbc.gridx = 0; gbc.gridy = 3; gbc.gridwidth = 4;
        inputPanel.add(presetPanel, gbc);
        
        contentPanel.add(inputPanel, BorderLayout.CENTER);
        
        // Button panel
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 10, 0));
        buttonPanel.setBackground(PANEL_BG);
        
        final int[] result = new int[] {-1, -1};
        
        JButton cancelButton = createStyledButton("Cancel");
        cancelButton.setToolTipText("Go back to compression options");
        cancelButton.addActionListener(e -> dialog.dispose());
        
        JButton okButton = createAccentButton("Apply", null);
        okButton.setToolTipText("Apply compression with the specified resolution");
        okButton.addActionListener(e -> {
            try {
                int w = Integer.parseInt(widthField.getText().trim());
                int h = Integer.parseInt(heightField.getText().trim());
                if (w <= 0 || h <= 0) {
                    JOptionPane.showMessageDialog(dialog, "Width and height must be positive integers.", "Invalid Input", JOptionPane.ERROR_MESSAGE);
                    return;
                }
                if (w > origWidth || h > origHeight) {
                    int confirm = JOptionPane.showConfirmDialog(dialog, 
                        "Target resolution is larger than original. This will upscale the image.\nContinue?",
                        "Confirm Upscaling", JOptionPane.YES_NO_OPTION, JOptionPane.WARNING_MESSAGE);
                    if (confirm != JOptionPane.YES_OPTION) {
                        return;
                    }
                }
                result[0] = w;
                result[1] = h;
                dialog.dispose();
            } catch (NumberFormatException ex) {
                JOptionPane.showMessageDialog(dialog, "Please enter valid integers for width and height.", "Invalid Input", JOptionPane.ERROR_MESSAGE);
            }
        });
        
        buttonPanel.add(cancelButton);
        buttonPanel.add(okButton);
        contentPanel.add(buttonPanel, BorderLayout.SOUTH);
        
        dialog.add(contentPanel);
        dialog.pack();
        dialog.setMinimumSize(new Dimension(400, 280));
        dialog.setLocationRelativeTo(frame);
        dialog.setVisible(true);
        
        if (result[0] <= 0) {
            return null; // Cancelled
        }
        
        return result;
    }

    private void openTiff(JLabel pageLabel) {
        openTiff(pageLabel, null);
    }

    private void openTiff(JLabel pageLabel, File preselected) {
        // Outer loop: allows returning to file explorer from compression dialog
        fileExplorerLoop:
        while (true) {
            File selectedFile = preselected;
            preselected = null;
            if (selectedFile == null) {
                JFileChooser chooser = createStyledFileChooser();
                
                // Use last opened directory if available (overrides default repo directory)
                if (lastOpenedVideoDirectory != null && lastOpenedVideoDirectory.exists()) {
                    chooser.setCurrentDirectory(lastOpenedVideoDirectory);
                }
                // Otherwise keep the repo directory set by createStyledFileChooser()
                chooser.setFileFilter(new FileNameExtensionFilter("Video Files (TIFF, AVI)", "tif", "tiff", "avi"));
                
                if (chooser.showOpenDialog(frame) != JFileChooser.APPROVE_OPTION) {
                    // User cancelled file selection
                    return;
                }
                selectedFile = chooser.getSelectedFile();
            }

            if (!confirmDiscardOrSave("opening a new video")) {
                return;
            }
            
            String path = selectedFile.getAbsolutePath();
            
            // Remember this directory for next time (even before we confirm loading)
            File parentDir = selectedFile.getParentFile();
            if (parentDir != null && parentDir.exists()) {
                lastOpenedVideoDirectory = parentDir;
                persistChooserDirectories();
            }
            
            // Get dimensions WITHOUT loading the full image into memory
            setStatus("Reading video dimensions...");
            int[] dimensions = getVideoDimensionsLightweight(path);
            
            if (dimensions == null) {
                JOptionPane.showMessageDialog(frame, "Failed to read video dimensions.", "Error", JOptionPane.ERROR_MESSAGE);
                // Go back to file explorer
                continue fileExplorerLoop;
            }
            
            int origWidth = dimensions[0];
            int origHeight = dimensions[1];
            
            // The tutorial clip is 100 x 100 pixels: open it as it is, without asking about compression.
            int[] targetRes = tutorial != null && tutorial.isSampleFile(path) ? new int[] {0, 0} : null;
            // Inner loop: allows returning from resolution dialog to compression dialog
            compressionDialogLoop:
            while (targetRes == null) {
                // Show compression dialog
                int[] compressionResult = showCompressionDialog(origWidth, origHeight);
                
                if (compressionResult == null) {
                    // User closed the dialog (X button) - cancel everything
                    setStatus("Video loading cancelled.");
                    return;
                }
                
                if (compressionResult[0] == COMPRESSION_RESULT_FILE_EXPLORER) {
                    // User wants to go back to file explorer
                    continue fileExplorerLoop;
                }
                
                if (compressionResult[0] == COMPRESSION_RESULT_KEEP_ORIGINAL) {
                    // User chose to keep original - no compression
                    targetRes = new int[] {0, 0};
                    break compressionDialogLoop;
                }
                
                if (compressionResult[0] == COMPRESSION_RESULT_COMPRESS) {
                    // User wants to compress - show resolution dialog
                    int[] resolutionResult = showResolutionInputDialog(origWidth, origHeight);
                    
                    if (resolutionResult == null) {
                        // User cancelled resolution dialog - go back to compression dialog
                        continue compressionDialogLoop;
                    }
                    
                    // User selected a resolution
                    targetRes = resolutionResult;
                    break compressionDialogLoop;
                }
            }
            
            // If we get here, we have a valid selection - proceed with loading
            currentVideoPath = path;
            calibration = Calibration.readFromFile(path);
            
            // Clean up previous temp file if exists
            cleanupTempVideoFile();
            
            // Clear server flow cache to free memory from previous video
            clearServerFlowCache();
            
            // Reset scaling factors
            isAviDownsampled = false;
            scaleFactorX = 1.0;
            scaleFactorY = 1.0;
        
            // Load video with optional resizing
            if (targetRes[0] > 0 && targetRes[1] > 0) {
                // User chose to compress
                imp = loadWithOptionalResize(path, targetRes[0], targetRes[1]);
            
                if (imp != null) {
                    // Save compressed video to temp file for backend operations
                    workingVideoPath = saveCompressedVideoToTemp(imp, path);
                    if (workingVideoPath == null) {
                        // Failed to save temp file, use original (will be slow/may fail)
                        setStatus("Warning: Could not save compressed video, backend will use original file");
                        workingVideoPath = path;
                    } else {
                        setStatus(String.format("Compressed video saved for processing: %s", workingVideoPath));
                    }
                }
            } else {
                // No compression - load at original resolution
                // For large files, try to use virtual stack to avoid memory issues
                String lowerPath = path.toLowerCase();
                long fileSize = new File(path).length();
                long sizeThreshold = 500L * 1024 * 1024; // 500 MB threshold
                
                setStatus("Loading video at original resolution...");
                
                if (fileSize > sizeThreshold && lowerPath.endsWith(".avi")) {
                    // Use virtual stack for large AVI files
                    try {
                        ij.plugin.AVI_Reader reader = new ij.plugin.AVI_Reader();
                        imp = reader.openVirtual(path);
                        if (imp != null) {
                            setStatus(String.format("Loaded AVI as virtual stack: %dx%d (%d frames)", 
                                imp.getWidth(), imp.getHeight(), imp.getStackSize()));
                        }
                    } catch (Exception e) {
                        System.err.println("Virtual AVI loading failed: " + e.getMessage());
                        imp = null;
                    }
                } else if (fileSize > sizeThreshold && (lowerPath.endsWith(".tif") || lowerPath.endsWith(".tiff"))) {
                    // For large TIFF files, use frame-by-frame loading with correct frame count detection
                    imp = loadTiffWithCorrectFrameCount(path);
                } else {
                    // Normal sized file - still use correct frame count detection for TIFFs
                    if (lowerPath.endsWith(".tif") || lowerPath.endsWith(".tiff")) {
                        imp = loadTiffWithCorrectFrameCount(path);
                    } else {
                        imp = IJ.openImage(path);
                    }
                    if (imp != null) {
                        setStatus(String.format("Loaded: %dx%d (%d frames)", 
                            imp.getWidth(), imp.getHeight(), imp.getStackSize()));
                    }
                }
                
                if (imp != null) {
                    scaleFactorX = 1.0;
                    scaleFactorY = 1.0;
                    isAviDownsampled = false;
                    setStatus(String.format("Loaded at original resolution: %dx%d (%d frames)", 
                        origWidth, origHeight, imp.getStackSize()));
                }
                // Use original path for backend operations
                workingVideoPath = path;
            }
            
            if (imp == null) {
                JOptionPane.showMessageDialog(frame, "Failed to open video file.", "Error", JOptionPane.ERROR_MESSAGE);
                // Go back to file explorer on load failure
                continue fileExplorerLoop;
            }

            // Note: originalImp was removed - it was never used and doubled memory requirements
            totalSlices = imp.getStackSize();
            currentSlice = 1;
            
            // Pause any active track timer before clearing track data
            if (selectedTrackId != null) {
                pauseTrackTimer(selectedTrackId);
            }
            
            batchCoordinator.disable();
            refreshBatchUi();
            trackAnnotations.clear();
            trackColors.clear();
            selectedTrackId = null;
            trackCounter = 1;
            colorIndex = 0;
            undoStack.clear();
            redoStack.clear();
            updateUndoRedoMenuItems();
            zoomFactor = 1.0;
            opticalFlowComputed = false;
            
            // Exit trim mode if active (before clearing data)
            if (trimModeActive) {
                // Simple exit without restore - we're loading a new file anyway
                trimModeActive = false;
                trimModeTrackId = null;
                if (trimModeControlPanel != null) {
                    frameNavPanel.remove(trimModeControlPanel);
                    trimModeControlPanel = null;
                    trimModeInfoLabel = null;
                    frameNavPanel.add(pageLabel, BorderLayout.WEST);
                    frameNavPanel.revalidate();
                    frameNavPanel.repaint();
                }
            }
            
            // Clear flow visualization from previous video to free memory
            clearFlowVisualizationAndSwitchToVideo();
            
            // Clear time tracking data for new video
            trackTotalTime.clear();
            trackStartTime.clear();
            trackCompleted.clear();
            sessionStartTime = 0;
            
            // Clear trim data for new video
            trackUntrimmedAnnotations.clear();
            trackUntrimmedAnchors.clear();
            trackTrimRange.clear();
            
            // Reset brightness/contrast settings to avoid black screen issues
            viewMin = null;
            viewMax = null;
            
            trackAnchors.clear();
            trackOptimized.clear();
            trackSelected.clear();
            
            // Setup frame slider
            frameSlider.setMinimum(1);
            frameSlider.setMaximum(totalSlices);
            frameSlider.setValue(1);
            frameSlider.setEnabled(totalSlices > 1);
            
            // Reset slider zoom state
            sliderZoomed = false;
            sliderZoomStart = 1;
            sliderZoomEnd = totalSlices;
            if (sliderZoomLabel != null) {
                sliderZoomLabel.setVisible(false);
            }
            
            // Start background thread for slice loading (like ImageJ's StackWindow)
            startSliceLoaderThread();
            
            loadSliceImage();
            updateFrameStatus();
            refreshAnnotationList();
            
            SwingUtilities.invokeLater(() -> {
                JScrollPane scrollPane = (JScrollPane) imageLabel.getParent().getParent();
                fitImageToPanel(scrollPane);
            });
            
            rememberRecentVideo(path);
            annotationsDirty = false;
            updateWindowTitle();
            lastEventFrame = currentSlice - 1;
            events.emit(AnnotationEvents.Type.VIDEO_OPENED, "path", path, "name", new File(path).getName(),
                "frames", totalSlices, "width", (int) Math.round(imp.getWidth() * scaleFactorX),
                "height", (int) Math.round(imp.getHeight() * scaleFactorY), "working_width", imp.getWidth(),
                "working_height", imp.getHeight(), "calibration", calibration.toJson());
            offerAutosaveRestore();

            boolean startedBatches = maybeOfferOrResumeBatches();
            if (!startedBatches) {
                checkAndPromptOpticalFlow();
            }
            
            // Exit the outer loop - video loaded successfully
            break fileExplorerLoop;
        } // end of fileExplorerLoop while
    }

    private void checkAndPromptOpticalFlow() {
        boolean autoCompute = Boolean.parseBoolean(
            config.getProperty("auto.compute.optical.flow", "true"));
        
        if (!autoCompute) {
            return;
        }
        
        String flowMethod = getConfiguredFlowMethod();
        java.util.List<File> allCachedFiles = findCachedFlowFiles(currentVideoPath, flowMethod);
        
        // CRITICAL: Filter by resolution to prevent using wrong-resolution flow data
        java.util.List<File> cachedFiles = filterFlowFilesByResolution(allCachedFiles);
        int incompatibleCount = allCachedFiles.size() - cachedFiles.size();
        
        if (!cachedFiles.isEmpty()) {
            // Find if any file matches current settings
            File matchingFile = null;
            for (File f : cachedFiles) {
                if (flowFileMatchesCurrentSettings(f, flowMethod)) {
                    matchingFile = f;
                    break;
                }
            }
            
            // Build informative message
            StringBuilder message = new StringBuilder();
            message.append("Optical flow files found for this video.\n\n");
            message.append("Current method: ").append(flowMethod.toUpperCase());
            if (imp != null) {
                message.append(" | Working resolution: ").append(imp.getWidth()).append("x").append(imp.getHeight());
            }
            message.append("\nFound ").append(cachedFiles.size()).append(" compatible cached file(s):\n\n");
            
            for (int i = 0; i < Math.min(cachedFiles.size(), 5); i++) {
                File f = cachedFiles.get(i);
                boolean isMatch = flowFileMatchesCurrentSettings(f, flowMethod);
                message.append(isMatch ? "  ► " : "  • ");
                message.append(describeFlowFile(f, flowMethod));
                if (isMatch) {
                    message.append(" ← matches current settings");
                }
                message.append("\n");
            }
            if (cachedFiles.size() > 5) {
                message.append("  ... and ").append(cachedFiles.size() - 5).append(" more\n");
            }
            
            if (incompatibleCount > 0) {
                message.append("\nNote: ").append(incompatibleCount).append(" cached file(s) ignored (different resolution)\n");
            }
            
            message.append("\n");
            if (matchingFile != null) {
                message.append("A cached file matches your current settings.\n");
            } else {
                message.append("No cached file matches your current settings.\n");
            }
            message.append("\nLoad Existing: Use cached file (fast)\n");
            message.append("Recalculate: Compute with current settings (slow)\n");
            message.append("Skip: Don't load optical flow now");
            
            String[] options = {"Load Existing", "Recalculate", "Skip"};
            int choice = JOptionPane.showOptionDialog(
                frame,
                message.toString(),
                "Optical Flow Available",
                JOptionPane.YES_NO_CANCEL_OPTION,
                JOptionPane.QUESTION_MESSAGE,
                null,
                options,
                matchingFile != null ? options[0] : options[1]
            );
            
            if (choice == 0) { // Load Existing
                // If multiple files available, let user choose; otherwise use best match
                File fileToLoad;
                if (cachedFiles.size() > 1) {
                    fileToLoad = showFlowFileSelectionDialog(cachedFiles, flowMethod, matchingFile);
                    if (fileToLoad == null) {
                        return; // User cancelled selection
                    }
                } else {
                    fileToLoad = (matchingFile != null) ? matchingFile : cachedFiles.get(0);
                }
                loadExistingOpticalFlow(fileToLoad);
            } else if (choice == 1) { // Recalculate
                computeOpticalFlowRemote(true);
            }
            // choice == 2 or CLOSED_OPTION: Skip
        } else {
            // No compatible cached files - check if there are incompatible ones
            StringBuilder message = new StringBuilder();
            message.append("Would you like to compute optical flow for this video?\n");
            message.append("This is required for automatic track propagation.\n\n");
            message.append("Current method: ").append(flowMethod.toUpperCase());
            if (imp != null) {
                message.append("\nWorking resolution: ").append(imp.getWidth()).append("x").append(imp.getHeight());
            }
            
            if (incompatibleCount > 0) {
                message.append("\n\nNote: found ").append(incompatibleCount).append(" cached file(s) at DIFFERENT resolution(s).\n");
                message.append("These cannot be used - resolution must match exactly.");
            }
            
            message.append("\n\nThis may take a few minutes depending on video size.");
            
            int result = JOptionPane.showConfirmDialog(
                frame,
                message.toString(),
                "Compute Optical Flow",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.QUESTION_MESSAGE
            );
            
            if (result == JOptionPane.YES_OPTION) {
                computeOpticalFlowRemote();
            }
        }
    }

    /**
     * Find the most recent optical flow file for a given video and method.
     * CRITICAL: Only returns files that match the current working resolution.
     * Files have descriptive names with parameters, e.g.:
     * - video_dis_WxH_ds2_optical_flow.npz
     * - video_dis_fast_WxH_optical_flow.npz
     */
    private String getOpticalFlowPath(String videoPath) {
        if (videoPath == null) return null;
        
        String outputDir = getOutputDirectory();
        String videoName = new File(videoPath).getName();
        String baseName = videoName.replaceFirst("\\.[^.]+$", "");
        String flowMethod = getConfiguredFlowMethod();
        
        // Look for existing flow files matching the pattern AND resolution
        java.util.List<File> allFiles = findCachedFlowFiles(videoPath, flowMethod);
        java.util.List<File> compatibleFiles = filterFlowFilesByResolution(allFiles);
        
        if (!compatibleFiles.isEmpty()) {
            // Return the most recently modified compatible file
            File newest = compatibleFiles.get(0);
            for (File f : compatibleFiles) {
                if (f.lastModified() > newest.lastModified()) {
                    newest = f;
                }
            }
            return newest.getAbsolutePath();
        }
        
        // No existing compatible file found, return default path (will be used for new computation)
        return new File(outputDir, baseName + "_" + flowMethod + "_optical_flow.npz").getAbsolutePath();
    }

    /**
     * Check if a compatible optical flow file exists for the current video and resolution.
     * CRITICAL: Only returns true if the file matches the current working resolution.
     */
    private boolean opticalFlowFileExists(String videoPath) {
        if (videoPath == null) return false;
        
        String flowMethod = getConfiguredFlowMethod();
        java.util.List<File> allFiles = findCachedFlowFiles(videoPath, flowMethod);
        java.util.List<File> compatibleFiles = filterFlowFilesByResolution(allFiles);
        
        return !compatibleFiles.isEmpty();
    }

    // Server management methods
    
    /**
     * Set environment variables for server management scripts.
     * These variables are read by run_persistent_tracking.sh / run_persistent_tracking.bat to configure:
     * - CONDA_ENV: The conda environment name for Python execution
     * - RIPPLE_TRANSPORT: Explicit transport selection (unix|tcp)
     * - SOCKET_PATH: Unix domain socket path for IPC communication (unix)
     * - SOCKET_HOST / SOCKET_PORT: TCP connection settings (tcp)
     * @param pb The ProcessBuilder to configure
     */
    private void setServerEnvironmentVariables(ProcessBuilder pb) {
        Map<String, String> env = pb.environment();
        env.put("CONDA_ENV", config.getProperty("local.conda.env", "ripple-env"));
        // Resolve socket path using the same logic as resolveRippleSocketPath()
        // so that the shell script, Python server, and Java direct IPC all agree.
        env.put("SOCKET_PATH", resolveRippleSocketPath());
        env.put("SOCKET_HOST", config.getProperty("local.tcp.host", "127.0.0.1"));
        env.put("SOCKET_PORT", config.getProperty("local.tcp.port", "9876"));
        env.put("RIPPLE_TRANSPORT", getTrackingTransport());
        File python = bundledPython();
        if (python != null) {
            env.put("RIPPLE_PYTHON", python.getAbsolutePath());
            // The installer ships compiled bytecode; writing more would leave files in the
            // program folder that uninstalling does not know about.
            env.put("PYTHONDONTWRITEBYTECODE", "1");
        }
        // Python's output must be UTF-8: Windows pipes default to cp1252, which
        // cannot encode the symbols the scripts print.
        env.put("PYTHONIOENCODING", "utf-8");
        env.put("PYTHONUTF8", "1");

        if (useWslBackend()) {
            // Windows environment variables reach WSL only when listed in WSLENV.
            String forward = "CONDA_ENV:SOCKET_HOST:SOCKET_PORT:RIPPLE_TRANSPORT:PYTHONIOENCODING:PYTHONUTF8";
            String existing = env.getOrDefault("WSLENV", "");
            env.put("WSLENV", existing.isEmpty() ? forward : existing + ":" + forward);
        }
    }

    /** True when the tracking engine answers on its socket (fast; safe on the Swing thread). */
    private boolean isServerRunning() {
        try {
            requestServer(new JSONObject().put("command", "status"), false, 3_000);
            return true;
        } catch (IOException e) {
            return false;
        }
    }

    /** Ask the tracking engine to exit; force it with the script if it does not. */
    private void stopServer() {
        setStatus("Stopping tracking engine...");
        try {
            try {
                requestServer(new JSONObject().put("command", "stop"), false, 5_000);
            } catch (TrackingServerClient.ServerUnavailableException notRunning) {
                setStatus("Tracking engine stopped.");
                return;
            } catch (IOException ignored) {
                // It may have exited while answering; check below.
            }
            long deadline = System.currentTimeMillis() + 5_000;
            while (System.currentTimeMillis() < deadline) {
                if (!isServerRunning()) {
                    setStatus("Tracking engine stopped.");
                    return;
                }
                Thread.sleep(200);
            }
            runTrackingScript("stop", 60);
            setStatus("Tracking engine stopped.");
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (Exception e) {
            setStatus("Failed to stop the tracking engine: " + e.getMessage());
        }
    }

    /**
     * What to tell the user when the engine does not start: the engine's own log
     * lines (the scripts print them between "----" markers), else the last lines.
     */
    static String startupFailureMessage(String scriptOutput) {
        String[] lines = scriptOutput.split("\\R");
        int first = -1;
        int last = -1;
        for (int i = 0; i < lines.length; i++) {
            if (lines[i].startsWith("----")) {
                if (first < 0) {
                    first = i;
                } else {
                    last = i;
                }
            }
        }
        List<String> shown = new ArrayList<>();
        if (first >= 0 && last > first + 1) {
            shown.addAll(Arrays.asList(lines).subList(first + 1, last));
        } else {
            shown.addAll(Arrays.asList(lines).subList(Math.max(0, lines.length - 15), lines.length));
        }
        while (shown.size() > 25) {
            shown.remove(0);
        }
        return "The tracking engine could not start. Its output:\n\n" + String.join("\n", shown)
            + "\n\nIf a package is missing, run the installer again (quickstart).";
    }

    private void restartServer() {
        // Cancellation flag
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        
        // Reference to the server process for cancellation
        final Process[] serverProcessRef = new Process[1];
        
        // Create progress dialog
        final JDialog progressDialog = new JDialog(frame, "Initializing Application", true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        
        JPanel contentPanel = new JPanel(new BorderLayout(10, 10));
        contentPanel.setBorder(BorderFactory.createEmptyBorder(20, 20, 20, 20));
        contentPanel.setBackground(PANEL_DARK);
        
        JLabel messageLabel = new JLabel("Initializing tracking engine...");
        messageLabel.setHorizontalAlignment(SwingConstants.CENTER);
        messageLabel.setForeground(TEXT_PRIMARY);
        contentPanel.add(messageLabel, BorderLayout.CENTER);
        
        // Bottom panel with elapsed time and cancel button
        JPanel bottomPanel = new JPanel(new BorderLayout(10, 5));
        bottomPanel.setBackground(PANEL_DARK);
        
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setHorizontalAlignment(SwingConstants.CENTER);
        bottomPanel.add(elapsedLabel, BorderLayout.CENTER);
        
        JButton cancelButton = new JButton("Cancel");
        cancelButton.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        cancelButton.setBackground(new Color(120, 40, 40));
        cancelButton.setForeground(TEXT_PRIMARY);
        cancelButton.setFocusPainted(false);
        cancelButton.setBorder(BorderFactory.createEmptyBorder(8, 20, 8, 20));
        cancelButton.setCursor(new Cursor(Cursor.HAND_CURSOR));
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(PANEL_DARK);
        cancelPanel.add(cancelButton);
        bottomPanel.add(cancelPanel, BorderLayout.SOUTH);
        
        contentPanel.add(bottomPanel, BorderLayout.SOUTH);
        
        progressDialog.add(contentPanel);
        progressDialog.setSize(450, 180);
        progressDialog.setLocationRelativeTo(frame);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            elapsedLabel.setText(String.format("Elapsed: %ds", elapsed));
        });
        elapsedTimer.start();
        
        // Reference to worker for cancellation
        final SwingWorker<Boolean, Void>[] workerRef = new SwingWorker[1];
        
        cancelButton.addActionListener(e -> {
            cancelled.set(true);
            if (workerRef[0] != null) {
                workerRef[0].cancel(true);
            }
            // Kill the running process immediately to stop output
            if (serverProcessRef[0] != null) {
                serverProcessRef[0].destroyForcibly();
            }
            elapsedTimer.stop();
            progressDialog.dispose();
            
            // Stop the engine even if it is still loading and not yet listening:
            // the script's stop finds it by process (killing the script alone
            // leaves the detached engine to come up after "cancelled").
            Thread stopper = new Thread(() -> {
                try {
                    runTrackingScript("stop", 60);
                } catch (IOException ignored) {
                    // Nothing to stop.
                }
            }, "ripple-cancel-engine");
            stopper.setDaemon(true);
            stopper.start();
            serverAvailable = false;
            setStatus("Initialization cancelled - tracking unavailable");
            
            // Show prompt to user about server state
            JOptionPane.showMessageDialog(frame,
                "Initialization was cancelled.\n\n" +
                "Tracking features will be unavailable until the application is initialized.\n" +
                "You can initialize via: Tools > Restart tracking engine\n\n" +
                "You can still:\n" +
                "• View and navigate the video\n" +
                "• Import/export annotations\n" +
                "• Adjust display settings",
                "Tracking Unavailable",
                JOptionPane.WARNING_MESSAGE);
        });
        
        SwingWorker<Boolean, Void> worker = new SwingWorker<Boolean, Void>() {
            @Override
            protected Boolean doInBackground() throws Exception {
                // One start at a time: a request that starts the engine on its own
                // (startServerBlocking) waits here instead of racing this restart.
                synchronized (serverStartLock) {
                    File scriptFile = getTrackingScript();
                    if (!scriptFile.exists()) {
                        throw new FileNotFoundException("Tracking script not found. Tried: " + scriptFile.getAbsolutePath() + 
                            "\nMake sure scripts/run_persistent_tracking.sh (Linux/Mac) or scripts/run_persistent_tracking.bat (Windows) exists.");
                    }
                
                    setStatus("Initializing tracking engine...");
                
                    List<String> command = buildScriptCommand(scriptFile, List.of("restart"));
                
                    ProcessBuilder pb = new ProcessBuilder(command);
                    setServerEnvironmentVariables(pb);
                    pb.redirectErrorStream(true);
                    Process process = pb.start();
                    serverProcessRef[0] = process; // Store reference for cancellation
                
                    BufferedReader reader = new BufferedReader(
                        new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));
                    String line;
                    StringBuilder output = new StringBuilder();
                    boolean serverStartedSuccessfully = false;
                    while ((line = reader.readLine()) != null) {
                        // Check if cancelled before processing more output
                        if (cancelled.get() || isCancelled()) {
                            process.destroyForcibly();
                            return false;
                        }
                        System.out.println("[Server] " + line);
                        output.append(line).append("\n");
                    
                        // Detect successful server start from batch output
                        if (line.contains("[SUCCESS] Server started") || line.contains("Server started")) {
                            serverStartedSuccessfully = true;
                            // The engine runs in the background; finish reading the script's
                            // last lines on another thread so it can exit.
                            Thread drain = new Thread(() -> {
                                try {
                                    String rest;
                                    while ((rest = reader.readLine()) != null) {
                                        System.out.println("[Server] " + rest);
                                    }
                                } catch (IOException ignored) {
                                    // Script ended.
                                }
                            }, "ripple-script-output");
                            drain.setDaemon(true);
                            drain.start();
                            break;
                        }
                    
                        // Also detect if server failed to start
                        if (line.contains("[ERROR] Server failed to start")) {
                            throw new IOException(startupFailureMessage(output.toString()));
                        }
                    }
                
                    // Check again after reading completes
                    if (cancelled.get() || isCancelled()) {
                        process.destroyForcibly();
                        return false;
                    }
                
                    int exitCode = process.waitFor();
                
                    // Consider it success if we saw the success message OR exit code is 0
                    if (serverStartedSuccessfully) {
                        return true;
                    }
                
                    if (exitCode != 0 && !cancelled.get() && !isCancelled()) {
                        throw new IOException(startupFailureMessage(output.toString()));
                    }
                
                    return !cancelled.get() && !isCancelled();
                }
            }
            
            @Override
            protected void done() {
                elapsedTimer.stop();
                progressDialog.dispose();
                
                // If cancelled, don't process results
                if (cancelled.get() || isCancelled()) {
                    return;
                }
                
                try {
                    Boolean success = get();
                    if (success != null && success) {
                        serverAvailable = true;
                        serverWasRunningOnStart = true; // Mark that we started the server
                        setStatus("Tracking engine initialized successfully");
                    } else {
                        // False return means cancelled during execution
                        return;
                    }
                } catch (Exception e) {
                    if (cancelled.get() || isCancelled()) {
                        return;
                    }
                    serverAvailable = false;
                    setStatus("Failed to initialize: " + e.getMessage());
                    JOptionPane.showMessageDialog(frame, 
                        "Failed to initialize tracking engine: " + e.getMessage(), 
                        "Error", 
                        JOptionPane.ERROR_MESSAGE);
                }
            }
        };
        
        workerRef[0] = worker;
        worker.execute();
        progressDialog.setVisible(true);
    }
    
    private void checkServerOnStartup() {
        if (isServerRunning()) {
            // Server already running, use it as-is
            serverWasRunningOnStart = true;
            serverAvailable = true;
            setStatus("Tracking engine is running");
        } else {
            // Server is not running, start it automatically (restartServer shows the status)
            restartServer(); // This will start the server asynchronously
            // Note: serverWasRunningOnStart will be set in restartServer's done() callback
            // and status will be updated there based on success/failure
        }
    }
    
    

    private volatile boolean engineStoppedForExit = false;

    /** Ask to save, stop the tracking engine and exit. Returns false if the user cancels. */
    private boolean exitApplication() {
        if (!confirmDiscardOrSave("exiting RIPPLE")) {
            return false;
        }
        // Pause all active track timers before exit
        for (String trackId : trackAnnotations.keySet()) {
            pauseTrackTimer(trackId);
        }
        if (tutorialActive()) {
            tutorial.close(false);
        }
        events.emit(AnnotationEvents.Type.SESSION_END, "reason", "exit");
        // Clean up temp compressed video file
        cleanupTempVideoFile();
        promptServerShutdownOnExit();
        engineStoppedForExit = true;
        frame.dispose();
        System.exit(0);
        return true;
    }

    private void promptServerShutdownOnExit() {
        // Always stop the tracking engine on application exit
        if (serverWasRunningOnStart || isServerRunning()) {
            stopServer();
        }
    }

    private void changeSlice(int delta, JLabel pageLabel) {
        if (imp == null) return;
        
        // Block frame navigation during trim mode (slider handles navigation)
        if (trimModeActive) return;
        
        int newSlice = clampNavigationSlice(currentSlice + delta);
        if (newSlice == currentSlice) return;
        
        if (navigationSource == null) {
            navigateVia("step");
        }
        currentSlice = newSlice;
        loadSliceImageFast();  // Fast update during wheel scroll
        updateFrameStatus();
        frameSlider.setValue(currentSlice);
        // Refresh annotation list immediately for coordinate and anchor updates
        refreshAnnotationList();
    }

    private void updateImageLabelPreferredSize() {
        if (currentImage == null) return;
        int w = (int) Math.round(currentImage.getWidth() * zoomFactor);
        int h = (int) Math.round(currentImage.getHeight() * zoomFactor);
        imageLabel.setPreferredSize(new Dimension(w, h));
        imageLabel.revalidate();
    }

    private void zoomCenteredAt(Point mousePos, double factor) {
        if (currentImage == null) return;
        
        // Calculate image coordinates at mouse position before zoom
        double imgX = (mousePos.x - imageOffsetX) / zoomFactor;
        double imgY = (mousePos.y - imageOffsetY) / zoomFactor;
        
        // Update zoom factor with limits
        double newZoom = zoomFactor * factor;
        newZoom = Math.max(MIN_ZOOM, Math.min(newZoom, MAX_ZOOM));
        
        if (newZoom == zoomFactor) return;
        zoomFactor = newZoom;
        
        // Calculate new offset to keep the same image point under the mouse
        imageOffsetX = mousePos.x - imgX * zoomFactor;
        imageOffsetY = mousePos.y - imgY * zoomFactor;
        
        // Simple repaint like ImageJ
        imageLabel.repaint();
    }
    
    
    /**
     * Clamps image offsets to ensure at least part of the image is always visible.
     */
    private void clampImageOffsets() {
        // Removed clamping for smoother panning - let users pan freely like ImageJ
    }
    
    /**
     * Update the zoom label to show current zoom percentage.
     */
    private void updateZoomLabel() {
        if (zoomLabel != null) {
            int zoomPercent = (int) Math.round(zoomFactor * 100);
            zoomLabel.setText(zoomPercent + "%");
        }
        if (imp != null) {
            events.emit(AnnotationEvents.Type.VIEW_CHANGED, "action", "zoom");
        }
    }
    
    /**
     * Fit the image to the current window size while maintaining aspect ratio.
     */
    private void fitImageToWindow() {
        if (currentImage == null || imageLabel == null) return;
        
        int imgW = currentImage.getWidth();
        int imgH = currentImage.getHeight();
        int viewW = imageLabel.getWidth();
        int viewH = imageLabel.getHeight();
        
        if (viewW <= 0 || viewH <= 0) {
            // Fallback to parent if label hasn't been laid out yet
            Container parent = imageLabel.getParent();
            if (parent != null) {
                viewW = parent.getWidth();
                viewH = parent.getHeight();
            }
        }
        
        if (viewW <= 0 || viewH <= 0) return;
        
        // Calculate zoom to fit both dimensions
        double zoomX = (double) viewW / imgW;
        double zoomY = (double) viewH / imgH;
        zoomFactor = Math.min(zoomX, zoomY);
        zoomFactor = Math.max(MIN_ZOOM, Math.min(zoomFactor, MAX_ZOOM));
        
        // Center the image
        int scaledW = (int) Math.ceil(imgW * zoomFactor);
        int scaledH = (int) Math.ceil(imgH * zoomFactor);
        imageOffsetX = (viewW - scaledW) / 2.0;
        imageOffsetY = (viewH - scaledH) / 2.0;
        
        imageLabel.repaint();
    }
    
    /**
     * Reset zoom to 100% (1:1 actual pixels) and center the image.
     */
    private void resetZoomToActual() {
        if (currentImage == null || imageLabel == null) return;
        
        zoomFactor = 1.0;
        
        // Center the image in the viewport
        int imgW = currentImage.getWidth();
        int imgH = currentImage.getHeight();
        int viewW = imageLabel.getWidth();
        int viewH = imageLabel.getHeight();
        
        if (viewW > 0 && viewH > 0) {
            imageOffsetX = (viewW - imgW) / 2.0;
            imageOffsetY = (viewH - imgH) / 2.0;
        } else {
            imageOffsetX = 0;
            imageOffsetY = 0;
        }
        
        imageLabel.repaint();
    }

    // Export format enum
    private enum ExportFormat { JSON, CSV }
    
    // Export content enum
    private enum ExportContent { RICH, TRAJECTORIES_ONLY, BOTH }
    
    /**
     * Show the export video dialog.
     * Allows user to configure and export video with track overlays as MP4.
     * 
     * Edge cases handled:
     * - No video loaded: show warning
     * - No tracks: show warning
     * - Empty tracks: skipped in export
     * - Video compression active: uses working video path
     * - Invalid FPS values: validated and constrained
     * - Python script errors: caught and displayed
     */
    private void showExportVideoDialog() {
        if (imp == null || currentVideoPath == null) {
            JOptionPane.showMessageDialog(frame, 
                "Please open a video file first.", 
                "Export Video", 
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        if (trackAnnotations.isEmpty()) {
            JOptionPane.showMessageDialog(frame, 
                "No tracks to include in video export.\nCreate or import tracks first.", 
                "Export Video", 
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        // Count non-empty tracks
        int validTrackCount = 0;
        for (Map.Entry<String, Map<Integer, Point>> entry : trackAnnotations.entrySet()) {
            if (entry.getValue() != null && !entry.getValue().isEmpty()) {
                validTrackCount++;
            }
        }
        
        if (validTrackCount == 0) {
            JOptionPane.showMessageDialog(frame, 
                "All tracks are empty. Add some annotations first.", 
                "Export Video", 
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        // Create the export dialog
        JDialog dialog = new JDialog(frame, "Export Video with Tracks", true);
        dialog.setLayout(new BorderLayout(10, 10));
        
        // Main settings panel
        JPanel mainPanel = new JPanel();
        mainPanel.setLayout(new BoxLayout(mainPanel, BoxLayout.Y_AXIS));
        mainPanel.setBorder(BorderFactory.createEmptyBorder(15, 15, 10, 15));
        mainPanel.setBackground(SECONDARY_DARK);
        
        // Header
        JLabel headerLabel = new JLabel("Export Video with Track Overlays");
        headerLabel.setFont(new Font("Segoe UI", Font.BOLD, 16));
        headerLabel.setForeground(TEXT_PRIMARY);
        headerLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        mainPanel.add(headerLabel);
        mainPanel.add(Box.createVerticalStrut(5));
        
        JLabel infoLabel = new JLabel(String.format("Video: %d frames  |  Tracks: %d", totalSlices, validTrackCount));
        infoLabel.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        infoLabel.setForeground(TEXT_SECONDARY);
        infoLabel.setAlignmentX(Component.LEFT_ALIGNMENT);
        mainPanel.add(infoLabel);
        mainPanel.add(Box.createVerticalStrut(15));
        
        // Display options section
        JPanel displayPanel = new JPanel(new GridBagLayout());
        displayPanel.setBackground(SECONDARY_DARK);
        displayPanel.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(BORDER_DARK),
            "Display Options",
            javax.swing.border.TitledBorder.LEFT,
            javax.swing.border.TitledBorder.TOP,
            new Font("Segoe UI", Font.BOLD, 12),
            TEXT_PRIMARY
        ));
        displayPanel.setAlignmentX(Component.LEFT_ALIGNMENT);
        
        GridBagConstraints gbc = new GridBagConstraints();
        gbc.insets = new Insets(5, 8, 5, 8);
        gbc.anchor = GridBagConstraints.WEST;
        
        // Show points checkbox
        JCheckBox showPointsCheckbox = createStyledCheckbox("Show point markers");
        showPointsCheckbox.setSelected(true);
        showPointsCheckbox.setToolTipText("Display circular markers at current track positions");
        gbc.gridx = 0; gbc.gridy = 0; gbc.gridwidth = 2;
        displayPanel.add(showPointsCheckbox, gbc);
        
        // Show trails checkbox
        JCheckBox showTrailsCheckbox = createStyledCheckbox("Show trailing lines");
        showTrailsCheckbox.setSelected(true);
        showTrailsCheckbox.setToolTipText("Display track history as lines behind current position");
        gbc.gridy = 1;
        displayPanel.add(showTrailsCheckbox, gbc);
        
        // Persistent trails checkbox
        JCheckBox persistentTrailsCheckbox = createStyledCheckbox("Persistent trails (full history)");
        persistentTrailsCheckbox.setSelected(false);
        persistentTrailsCheckbox.setToolTipText("Show entire track from start instead of last N frames");
        gbc.gridy = 2;
        displayPanel.add(persistentTrailsCheckbox, gbc);
        
        mainPanel.add(displayPanel);
        mainPanel.add(Box.createVerticalStrut(10));
        
        // Size options section
        JPanel sizePanel = new JPanel(new GridBagLayout());
        sizePanel.setBackground(SECONDARY_DARK);
        sizePanel.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(BORDER_DARK),
            "Size Settings",
            javax.swing.border.TitledBorder.LEFT,
            javax.swing.border.TitledBorder.TOP,
            new Font("Segoe UI", Font.BOLD, 12),
            TEXT_PRIMARY
        ));
        sizePanel.setAlignmentX(Component.LEFT_ALIGNMENT);
        
        gbc = new GridBagConstraints();
        gbc.insets = new Insets(5, 8, 5, 8);
        gbc.anchor = GridBagConstraints.WEST;
        
        // Point size
        JLabel pointSizeLabel = createStyledLabel("Point marker size:");
        gbc.gridx = 0; gbc.gridy = 0;
        sizePanel.add(pointSizeLabel, gbc);
        
        JSpinner pointSizeSpinner = new JSpinner(new SpinnerNumberModel(6, 1, 30, 1));
        pointSizeSpinner.setPreferredSize(new Dimension(60, 25));
        pointSizeSpinner.setToolTipText("Radius of point markers in pixels");
        gbc.gridx = 1;
        sizePanel.add(pointSizeSpinner, gbc);
        
        JLabel pointSizeUnitLabel = createStyledLabel("pixels");
        pointSizeUnitLabel.setForeground(TEXT_SECONDARY);
        gbc.gridx = 2;
        sizePanel.add(pointSizeUnitLabel, gbc);
        
        // Trail thickness
        JLabel trailThicknessLabel = createStyledLabel("Trail line thickness:");
        gbc.gridx = 0; gbc.gridy = 1;
        sizePanel.add(trailThicknessLabel, gbc);
        
        JSpinner trailThicknessSpinner = new JSpinner(new SpinnerNumberModel(2, 1, 15, 1));
        trailThicknessSpinner.setPreferredSize(new Dimension(60, 25));
        trailThicknessSpinner.setToolTipText("Thickness of trail lines in pixels");
        gbc.gridx = 1;
        sizePanel.add(trailThicknessSpinner, gbc);
        
        JLabel trailThicknessUnitLabel = createStyledLabel("pixels");
        trailThicknessUnitLabel.setForeground(TEXT_SECONDARY);
        gbc.gridx = 2;
        sizePanel.add(trailThicknessUnitLabel, gbc);
        
        // Trail length
        JLabel trailLengthLabel = createStyledLabel("Trail length:");
        gbc.gridx = 0; gbc.gridy = 2;
        sizePanel.add(trailLengthLabel, gbc);
        
        JSpinner trailLengthSpinner = new JSpinner(new SpinnerNumberModel(30, 1, 500, 5));
        trailLengthSpinner.setPreferredSize(new Dimension(60, 25));
        trailLengthSpinner.setToolTipText("Number of frames to show in trail (when persistent is off)");
        gbc.gridx = 1;
        sizePanel.add(trailLengthSpinner, gbc);
        
        JLabel trailLengthUnitLabel = createStyledLabel("frames");
        trailLengthUnitLabel.setForeground(TEXT_SECONDARY);
        gbc.gridx = 2;
        sizePanel.add(trailLengthUnitLabel, gbc);
        
        // Enable/disable trail length based on persistent checkbox
        persistentTrailsCheckbox.addActionListener(e -> {
            boolean enableLength = !persistentTrailsCheckbox.isSelected();
            trailLengthSpinner.setEnabled(enableLength);
            trailLengthLabel.setEnabled(enableLength);
            trailLengthUnitLabel.setEnabled(enableLength);
        });
        
        mainPanel.add(sizePanel);
        mainPanel.add(Box.createVerticalStrut(10));
        
        // Video settings section
        JPanel videoPanel = new JPanel(new GridBagLayout());
        videoPanel.setBackground(SECONDARY_DARK);
        videoPanel.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(BORDER_DARK),
            "Video Settings",
            javax.swing.border.TitledBorder.LEFT,
            javax.swing.border.TitledBorder.TOP,
            new Font("Segoe UI", Font.BOLD, 12),
            TEXT_PRIMARY
        ));
        videoPanel.setAlignmentX(Component.LEFT_ALIGNMENT);
        
        gbc = new GridBagConstraints();
        gbc.insets = new Insets(5, 8, 5, 8);
        gbc.anchor = GridBagConstraints.WEST;
        
        // FPS
        JLabel fpsLabel = createStyledLabel("Output FPS:");
        gbc.gridx = 0; gbc.gridy = 0;
        videoPanel.add(fpsLabel, gbc);
        
        JSpinner fpsSpinner = new JSpinner(new SpinnerNumberModel(30.0, 0.1, 120.0, 1.0));
        fpsSpinner.setPreferredSize(new Dimension(70, 25));
        fpsSpinner.setToolTipText("Output video framerate (frames per second)");
        gbc.gridx = 1;
        videoPanel.add(fpsSpinner, gbc);
        
        JLabel fpsUnitLabel = createStyledLabel("fps");
        fpsUnitLabel.setForeground(TEXT_SECONDARY);
        gbc.gridx = 2;
        videoPanel.add(fpsUnitLabel, gbc);
        
        // Quality (CRF)
        JLabel qualityLabel = createStyledLabel("Quality:");
        gbc.gridx = 0; gbc.gridy = 1;
        videoPanel.add(qualityLabel, gbc);
        
        JComboBox<String> qualityCombo = new JComboBox<>(new String[] {
            "High (CRF 18)",
            "Medium (CRF 23)",
            "Low (CRF 28)"
        });
        qualityCombo.setSelectedIndex(1); // Default to medium
        qualityCombo.setToolTipText("Video compression quality (lower CRF = higher quality, larger file)");
        gbc.gridx = 1; gbc.gridwidth = 2;
        videoPanel.add(qualityCombo, gbc);
        
        mainPanel.add(videoPanel);
        
        dialog.add(mainPanel, BorderLayout.CENTER);
        
        // Button panel
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 10, 10));
        buttonPanel.setBackground(SECONDARY_DARK);
        
        JButton cancelButton = createStyledButton("Cancel");
        JButton exportButton = createAccentButton("Export Video", "export");
        
        cancelButton.addActionListener(e -> dialog.dispose());
        
        exportButton.addActionListener(e -> {
            // Gather settings
            boolean showPoints = showPointsCheckbox.isSelected();
            boolean showTrails = showTrailsCheckbox.isSelected();
            boolean persistentTrails = persistentTrailsCheckbox.isSelected();
            int pointSize = (Integer) pointSizeSpinner.getValue();
            int trailThickness = (Integer) trailThicknessSpinner.getValue();
            int trailLength = (Integer) trailLengthSpinner.getValue();
            double fps = (Double) fpsSpinner.getValue();
            
            // Get quality CRF value
            int quality;
            switch (qualityCombo.getSelectedIndex()) {
                case 0: quality = 18; break;
                case 2: quality = 28; break;
                default: quality = 23; break;
            }
            
            dialog.dispose();
            
            // Perform export in background
            performVideoExport(showPoints, showTrails, persistentTrails, 
                              pointSize, trailThickness, trailLength, fps, quality);
        });
        
        buttonPanel.add(cancelButton);
        buttonPanel.add(exportButton);
        dialog.add(buttonPanel, BorderLayout.SOUTH);
        
        // Handle ESC key
        dialog.getRootPane().registerKeyboardAction(
            e -> dialog.dispose(),
            KeyStroke.getKeyStroke(KeyEvent.VK_ESCAPE, 0),
            JComponent.WHEN_IN_FOCUSED_WINDOW
        );
        
        styleDialog(dialog);
        dialog.pack();
        dialog.setMinimumSize(new Dimension(400, 500));
        dialog.setLocationRelativeTo(frame);
        dialog.setVisible(true);
    }
    
    /**
     * Perform the video export with track overlays.
     * Runs the Python video_export.py script in a background thread.
     */
    private void performVideoExport(boolean showPoints, boolean showTrails, boolean persistentTrails,
                                    int pointSize, int trailThickness, int trailLength,
                                    double fps, int quality) {
        // Choose output file
        String videoName = imp.getTitle();
        if (videoName.contains(".")) {
            videoName = videoName.substring(0, videoName.lastIndexOf('.'));
        }
        String defaultOutputName = videoName + "_with_tracks.mp4";
        
        JFileChooser chooser = createStyledFileChooser();
        // Use last export video directory if available
        if (lastExportVideoDirectory != null && lastExportVideoDirectory.exists()) {
            chooser.setCurrentDirectory(lastExportVideoDirectory);
        }
        chooser.setFileFilter(new FileNameExtensionFilter("MP4 Video (*.mp4)", "mp4"));
        chooser.setSelectedFile(new File(defaultOutputName));
        
        if (chooser.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) {
            return;
        }
        
        File outputFile = chooser.getSelectedFile();
        // Remember this directory for next export video operation
        if (outputFile.getParentFile() != null && outputFile.getParentFile().exists()) {
            lastExportVideoDirectory = outputFile.getParentFile();
            persistChooserDirectories();
        }
        if (!outputFile.getName().toLowerCase().endsWith(".mp4")) {
            outputFile = new File(outputFile.getAbsolutePath() + ".mp4");
        }
        
        // Check if file already exists
        if (outputFile.exists()) {
            int overwrite = JOptionPane.showConfirmDialog(frame,
                "File already exists:\n" + outputFile.getName() + "\n\nWould you like to replace it?",
                "Confirm Overwrite",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.WARNING_MESSAGE);
            if (overwrite != JOptionPane.YES_OPTION) {
                return;
            }
        }
        
        final File finalOutputFile = outputFile;
        
        // Build tracks JSON for the Python script
        JSONArray tracksArray = new JSONArray();
        for (Map.Entry<String, Map<Integer, Point>> entry : trackAnnotations.entrySet()) {
            String trackId = entry.getKey();
            Map<Integer, Point> points = entry.getValue();
            
            if (points == null || points.isEmpty()) continue;
            
            JSONObject trackObj = new JSONObject();
            trackObj.put("track_id", trackId);
            
            // Get color - must match what's shown in interface
            Color color = trackColors.getOrDefault(trackId, Color.WHITE);
            String hexColor = String.format("#%02x%02x%02x", color.getRed(), color.getGreen(), color.getBlue());
            trackObj.put("color", hexColor);
            
            // Add frame positions (0-indexed for Python)
            JSONArray framesArray = new JSONArray();
            for (Map.Entry<Integer, Point> pointEntry : points.entrySet()) {
                int frameNum = pointEntry.getKey();
                Point pt = pointEntry.getValue();
                
                JSONObject frameObj = new JSONObject();
                frameObj.put("frame", frameNum - 1);  // Convert to 0-indexed
                frameObj.put("x", pt.x);
                frameObj.put("y", pt.y);
                framesArray.put(frameObj);
            }
            trackObj.put("frames", framesArray);
            
            tracksArray.put(trackObj);
        }
        
        // Create temporary JSON file for tracks
        File tempTracksFile;
        try {
            tempTracksFile = File.createTempFile("ripple_tracks_", ".json");
            tempTracksFile.deleteOnExit();
            
            JSONObject exportData = new JSONObject();
            exportData.put("tracks", tracksArray);
            
            try (java.io.FileWriter writer = new java.io.FileWriter(tempTracksFile)) {
                writer.write(exportData.toString(2));
            }
        } catch (IOException ex) {
            JOptionPane.showMessageDialog(frame, 
                "Failed to create temporary tracks file: " + ex.getMessage(),
                "Export Error", JOptionPane.ERROR_MESSAGE);
            return;
        }
        
        final File finalTracksFile = tempTracksFile;
        
        // Use working video path if compression was applied
        String videoPath = workingVideoPath != null ? workingVideoPath : currentVideoPath;
        final String finalVideoPath = videoPath;
        
        // Show progress dialog
        JDialog progressDialog = new JDialog(frame, "Exporting Video...", false);
        progressDialog.setLayout(new BorderLayout(10, 10));
        
        JPanel progressPanel = new JPanel();
        progressPanel.setLayout(new BoxLayout(progressPanel, BoxLayout.Y_AXIS));
        progressPanel.setBorder(BorderFactory.createEmptyBorder(20, 20, 20, 20));
        progressPanel.setBackground(SECONDARY_DARK);
        
        JLabel progressLabel = new JLabel("Exporting video with track overlays...");
        progressLabel.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        progressLabel.setForeground(TEXT_SECONDARY);
        progressLabel.setAlignmentX(Component.CENTER_ALIGNMENT);
        progressPanel.add(progressLabel);
        
        progressPanel.add(Box.createVerticalStrut(10));
        
        // Progress bar for frame tracking
        final JProgressBar progressBar = new JProgressBar(0, totalSlices);
        progressBar.setPreferredSize(new Dimension(300, 20));
        progressBar.setStringPainted(true);
        progressBar.setAlignmentX(Component.CENTER_ALIGNMENT);
        progressPanel.add(progressBar);
        
        progressPanel.add(Box.createVerticalStrut(10));
        
        // Elapsed time label (like other functions)
        final JLabel elapsedLabel = new JLabel("Elapsed: 0s");
        elapsedLabel.setFont(new Font("Segoe UI", Font.BOLD, 14));
        elapsedLabel.setForeground(ACCENT_BLUE);
        elapsedLabel.setAlignmentX(Component.CENTER_ALIGNMENT);
        progressPanel.add(elapsedLabel);
        
        progressDialog.add(progressPanel, BorderLayout.CENTER);
        
        JPanel cancelPanel = new JPanel(new FlowLayout(FlowLayout.CENTER));
        cancelPanel.setBackground(SECONDARY_DARK);
        JButton cancelBtn = createStyledButton("Cancel");
        cancelPanel.add(cancelBtn);
        progressDialog.add(cancelPanel, BorderLayout.SOUTH);
        
        styleDialog(progressDialog);
        progressDialog.pack();
        progressDialog.setSize(400, 150);
        progressDialog.setLocationRelativeTo(frame);
        
        // Track the running process for cancellation
        final AtomicReference<Process> exportProcess = new AtomicReference<>(null);
        
        // Timer to update elapsed time
        final long startTime = System.currentTimeMillis();
        final Timer elapsedTimer = new Timer(1000, e -> {
            long elapsed = (System.currentTimeMillis() - startTime) / 1000;
            if (elapsed >= 60) {
                long mins = elapsed / 60;
                long secs = elapsed % 60;
                elapsedLabel.setText(String.format("Elapsed: %dm %02ds", mins, secs));
            } else {
                elapsedLabel.setText("Elapsed: " + elapsed + "s");
            }
        });
        elapsedTimer.start();
        
        // Export worker
        SwingWorker<Boolean, String> exportWorker = new SwingWorker<Boolean, String>() {
            @Override
            protected Boolean doInBackground() throws Exception {
                Process process = null;
                try {
                    // Build command using the same pattern as tracking server
                    String scriptPath = findVideoExportScript();
                    
                    List<String> args = new ArrayList<>();
                    args.add(finalVideoPath);
                    args.add(finalTracksFile.getAbsolutePath());
                    args.add("-o");
                    args.add(finalOutputFile.getAbsolutePath());
                    args.add("--fps");
                    args.add(String.valueOf(fps));
                    args.add("--point-size");
                    args.add(String.valueOf(pointSize));
                    args.add("--trail-thickness");
                    args.add(String.valueOf(trailThickness));
                    args.add("--trail-length");
                    args.add(String.valueOf(trailLength));
                    args.add("--quality");
                    args.add(String.valueOf(quality));
                    
                    // Pass display range for brightness/contrast matching
                    if (viewMin != null && viewMax != null) {
                        args.add("--display-min");
                        args.add(String.valueOf(viewMin));
                        args.add("--display-max");
                        args.add(String.valueOf(viewMax));
                    }
                    
                    if (!showPoints) args.add("--no-points");
                    if (!showTrails) args.add("--no-trails");
                    if (persistentTrails) args.add("--persistent-trails");
                    
                    // Build command using cross-platform pattern
                    List<String> command = buildVideoExportCommand(scriptPath, args);
                    
                    System.out.println("[VideoExport] Command: " + String.join(" ", command));
                    
                    ProcessBuilder pb = new ProcessBuilder(command);
                    pb.redirectErrorStream(true);
                    // Windows pipes default to cp1252, which cannot encode the
                    // symbols the export prints; ask Python for UTF-8.
                    pb.environment().put("PYTHONIOENCODING", "utf-8");
                    pb.environment().put("PYTHONUTF8", "1");
                    if (bundledPython() != null) {
                        pb.environment().put("PYTHONDONTWRITEBYTECODE", "1");
                    }
                    
                    // Start process
                    process = pb.start();
                    exportProcess.set(process);
                    
                    // Read output for progress updates
                    BufferedReader reader = new BufferedReader(
                        new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));
                    String line;
                    
                    while ((line = reader.readLine()) != null && !isCancelled()) {
                        final String outputLine = line;
                        publish(outputLine);
                        
                        // Parse progress updates (format: "Progress: N/T frames (P%)")
                        if (line.contains("Progress:")) {
                            try {
                                String[] parts = line.split("/");
                                if (parts.length > 0) {
                                    String numStr = parts[0].replaceAll("[^0-9]", "");
                                    if (!numStr.isEmpty()) {
                                        int currentFrame = Integer.parseInt(numStr);
                                        SwingUtilities.invokeLater(() -> {
                                            progressBar.setValue(currentFrame);
                                            progressLabel.setText("Processing frame " + currentFrame + " of " + totalSlices);
                                        });
                                    }
                                }
                            } catch (Exception ignored) {}
                        }
                        
                        System.out.println("[VideoExport] " + outputLine);
                    }
                    
                    if (isCancelled()) {
                        // Terminate process on cancellation
                        if (process.isAlive()) {
                            process.destroyForcibly();
                        }
                        return false;
                    }
                    
                    int exitCode = process.waitFor();
                    return exitCode == 0 && finalOutputFile.exists();
                    
                } finally {
                    // Clean up temp file
                    if (finalTracksFile.exists()) {
                        finalTracksFile.delete();
                    }
                    exportProcess.set(null);
                }
            }
            
            @Override
            protected void process(List<String> chunks) {
                // Already updating progress in the while loop
            }
            
            @Override
            protected void done() {
                elapsedTimer.stop();
                progressDialog.dispose();
                
                try {
                    Boolean success = get();
                    if (success != null && success) {
                        long fileSizeKb = finalOutputFile.length() / 1024;
                        String sizeStr = fileSizeKb > 1024 ? 
                            String.format("%.1f MB", fileSizeKb / 1024.0) : 
                            String.format("%d KB", fileSizeKb);
                        
                        JOptionPane.showMessageDialog(frame,
                            "Video exported successfully!\n\n" +
                            "File: " + finalOutputFile.getName() + "\n" +
                            "Size: " + sizeStr + "\n" +
                            "Location: " + finalOutputFile.getParent(),
                            "Export Complete",
                            JOptionPane.INFORMATION_MESSAGE);
                        setStatus("Video exported: " + finalOutputFile.getName());
                    } else if (!isCancelled()) {
                        JOptionPane.showMessageDialog(frame,
                            "Video export failed. Check console for details.",
                            "Export Error",
                            JOptionPane.ERROR_MESSAGE);
                        setStatus("Video export failed");
                    } else {
                        setStatus("Video export cancelled");
                    }
                } catch (Exception ex) {
                    if (!isCancelled()) {
                        ex.printStackTrace();
                        JOptionPane.showMessageDialog(frame,
                            "Video export failed: " + ex.getMessage(),
                            "Export Error",
                            JOptionPane.ERROR_MESSAGE);
                        setStatus("Video export failed");
                    }
                }
            }
        };
        
        // Cancel button handler
        cancelBtn.addActionListener(e -> {
            // Terminate the running process
            Process proc = exportProcess.get();
            if (proc != null && proc.isAlive()) {
                proc.destroyForcibly();
            }
            exportWorker.cancel(true);
            elapsedTimer.stop();
            progressDialog.dispose();
            setStatus("Video export cancelled");
            
            // Clean up partial output file
            if (finalOutputFile.exists()) {
                finalOutputFile.delete();
            }
        });
        
        elapsedTimer.start();
        exportWorker.execute();
        progressDialog.setVisible(true);
    }
    
    /**
     * Command that runs video_export.py with the Python the tracking engine uses
     * (the ripple-env environment), wherever conda is installed.
     */
    private List<String> buildVideoExportCommand(String scriptPath, List<String> args) {
        List<String> command = new ArrayList<>();
        String pythonExe = findCondaPython();
        if (useWslBackend()) {
            command.add("wsl.exe");
            command.add(pythonExe);
            command.add(toWslPath(scriptPath));
            for (String arg : args) {
                command.add(toWslPath(arg));
            }
            return command;
        }
        command.add(pythonExe);
        command.add(scriptPath);
        command.addAll(args);
        return command;
    }
    
    /**
     * The Python of the ripple-env environment: the one the running tracking
     * engine reports, else the active conda environment, else python on PATH.
     */
    private String findCondaPython() {
        try {
            JSONObject status = requestServer(new JSONObject().put("command", "status"), false, 3_000);
            String python = status.optString("python", "");
            if (!python.isEmpty()) {
                return python;
            }
        } catch (IOException ignored) {
            // Engine not running; look for the environment below.
        }
        File bundled = bundledPython();
        if (bundled != null) {
            return bundled.getAbsolutePath();
        }
        String condaPrefix = System.getenv("CONDA_PREFIX");
        if (condaPrefix != null && !condaPrefix.isEmpty()) {
            File pythonExe = isWindowsOS() ? new File(condaPrefix, "python.exe") : new File(condaPrefix, "bin/python");
            if (pythonExe.exists()) {
                return pythonExe.getAbsolutePath();
            }
        }
        return isWindowsOS() ? "python" : "python3";
    }
    
    /**
     * Find the video_export.py script path.
     */
    private String findVideoExportScript() {
        File inApp = new File(getApplicationDirectory(), "src/main/python/video_export.py");
        if (inApp.exists()) {
            return inApp.getAbsolutePath();
        }
        // Then relative to the JAR location
        try {
            String jarPath = VideoAnnotationTool.class.getProtectionDomain()
                .getCodeSource().getLocation().toURI().getPath();
            File jarFile = new File(jarPath);
            File jarDir = jarFile.getParentFile();
            
            // Check various possible locations
            String[] possiblePaths = {
                "python/video_export.py",
                "../python/video_export.py",
                "src/main/python/video_export.py",
                "../src/main/python/video_export.py",
            };
            
            for (String relPath : possiblePaths) {
                File scriptFile = new File(jarDir, relPath);
                if (scriptFile.exists()) {
                    return scriptFile.getAbsolutePath();
                }
            }
            
            // Check in target/classes/python (Maven build)
            File classesDir = jarDir;
            if (classesDir.getName().equals("classes")) {
                File scriptFile = new File(classesDir, "python/video_export.py");
                if (scriptFile.exists()) {
                    return scriptFile.getAbsolutePath();
                }
            }
        } catch (Exception ignored) {}
        
        // Check current working directory
        File cwdScript = new File("src/main/python/video_export.py");
        if (cwdScript.exists()) {
            return cwdScript.getAbsolutePath();
        }
        
        // Last resort - assume it's in PATH or PYTHONPATH
        return "video_export.py";
    }

    private void exportAnnotations() {
        if (imp == null) return;

        if (batchCoordinator.isEnabled()) {
            if (!saveWorkingClipSilent()) {
                setStatus("Export stopped: could not save the current clip.");
                return;
            }
            String[] options = {"Current clip", "Merged entire video", "Cancel"};
            int choice = JOptionPane.showOptionDialog(
                frame,
                "Save the current clip, or export a merged file for the entire video?",
                "Export annotations",
                JOptionPane.YES_NO_CANCEL_OPTION,
                JOptionPane.QUESTION_MESSAGE,
                null,
                options,
                options[0]);
            if (choice == 1) {
                exportMergedBatchAnnotations();
                return;
            }
            if (choice != 0) {
                return;
            }
        }
        
        // Check if there's anything to export
        if (trackAnnotations.isEmpty()) {
            JOptionPane.showMessageDialog(frame, "No tracks to export.", "Export", JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        
        try {
            // Show export options dialog
            ExportOptionsResult exportOptions = showExportOptionsDialog();
            if (exportOptions == null) return; // User cancelled
            
            // Perform export based on selected options
            // Rich tracks: store current video resolution for import validation
            // Plain trajectories: always export native coordinates (no resolution conversion)
            if (exportOptions.content == ExportContent.BOTH) {
                // Export both rich and trajectories-only files
                // Pass the directory from the first save to the second so user doesn't have to navigate again
                File savedDir = exportToFormat(exportOptions.format, ExportContent.RICH, "_rich", null);
                if (savedDir != null) {
                    exportToFormat(exportOptions.format, ExportContent.TRAJECTORIES_ONLY, "_trajectories", savedDir);
                }
            } else {
                String suffix = exportOptions.content == ExportContent.TRAJECTORIES_ONLY ? "_trajectories" : "";
                exportToFormat(exportOptions.format, exportOptions.content, suffix, null);
            }
            
        } catch (Exception ex) {
            ex.printStackTrace();
            JOptionPane.showMessageDialog(frame, "Failed to export annotations: " + ex.getMessage(), "Error", JOptionPane.ERROR_MESSAGE);
        }
    }
    
    // Export options result container
    private static class ExportOptionsResult {
        ExportFormat format;
        ExportContent content;
        
        ExportOptionsResult(ExportFormat format, ExportContent content) {
            this.format = format;
            this.content = content;
        }
    }
    
    private ExportOptionsResult showExportOptionsDialog() {
        JDialog dialog = new JDialog(frame, "Export Options", true);
        dialog.setLayout(new BorderLayout(10, 10));
        
        // Format selection panel
        JPanel formatPanel = new JPanel(new GridLayout(2, 1, 5, 5));
        formatPanel.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(BORDER_DARK), "Export Format", 
            javax.swing.border.TitledBorder.LEFT, javax.swing.border.TitledBorder.TOP, 
            null, TEXT_PRIMARY));
        formatPanel.setBackground(SECONDARY_DARK);
        
        ButtonGroup formatGroup = new ButtonGroup();
        JRadioButton jsonRadio = new JRadioButton("JSON - Structured format with nested data");
        JRadioButton csvRadio = new JRadioButton("CSV - Spreadsheet-compatible format");
        jsonRadio.setSelected(true);
        formatGroup.add(jsonRadio);
        formatGroup.add(csvRadio);
        
        jsonRadio.setBackground(SECONDARY_DARK);
        jsonRadio.setForeground(TEXT_PRIMARY);
        csvRadio.setBackground(SECONDARY_DARK);
        csvRadio.setForeground(TEXT_PRIMARY);
        
        formatPanel.add(jsonRadio);
        formatPanel.add(csvRadio);
        
        // Content selection panel
        JPanel contentPanel = new JPanel(new GridLayout(3, 1, 5, 5));
        contentPanel.setBorder(BorderFactory.createTitledBorder(
            BorderFactory.createLineBorder(BORDER_DARK), "Export Content", 
            javax.swing.border.TitledBorder.LEFT, javax.swing.border.TitledBorder.TOP, 
            null, TEXT_PRIMARY));
        contentPanel.setBackground(SECONDARY_DARK);
        
        ButtonGroup contentGroup = new ButtonGroup();
        JRadioButton richRadio = new JRadioButton("Rich - All data (tracks, anchors, colors, timing, etc.)");
        JRadioButton trajRadio = new JRadioButton("Trajectories Only - Just frame/x/y coordinates");
        JRadioButton bothRadio = new JRadioButton("Both - Export separate rich and trajectories files");
        richRadio.setSelected(true);
        contentGroup.add(richRadio);
        contentGroup.add(trajRadio);
        contentGroup.add(bothRadio);
        
        richRadio.setBackground(SECONDARY_DARK);
        richRadio.setForeground(TEXT_PRIMARY);
        trajRadio.setBackground(SECONDARY_DARK);
        trajRadio.setForeground(TEXT_PRIMARY);
        bothRadio.setBackground(SECONDARY_DARK);
        bothRadio.setForeground(TEXT_PRIMARY);
        
        contentPanel.add(richRadio);
        contentPanel.add(trajRadio);
        contentPanel.add(bothRadio);
        
        // Main content panel
        JPanel mainPanel = new JPanel(new GridLayout(2, 1, 10, 10));
        mainPanel.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));
        mainPanel.setBackground(SECONDARY_DARK);
        mainPanel.add(formatPanel);
        mainPanel.add(contentPanel);
        
        // Button panel
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT, 10, 10));
        buttonPanel.setBackground(SECONDARY_DARK);
        JButton exportBtn = createStyledButton("Export");
        JButton cancelBtn = createStyledButton("Cancel");
        buttonPanel.add(exportBtn);
        buttonPanel.add(cancelBtn);
        
        dialog.add(mainPanel, BorderLayout.CENTER);
        dialog.add(buttonPanel, BorderLayout.SOUTH);
        
        final ExportOptionsResult[] result = {null};
        
        exportBtn.addActionListener(e -> {
            ExportFormat format = jsonRadio.isSelected() ? ExportFormat.JSON : ExportFormat.CSV;
            ExportContent content;
            if (richRadio.isSelected()) content = ExportContent.RICH;
            else if (trajRadio.isSelected()) content = ExportContent.TRAJECTORIES_ONLY;
            else content = ExportContent.BOTH;
            result[0] = new ExportOptionsResult(format, content);
            dialog.dispose();
        });
        
        cancelBtn.addActionListener(e -> dialog.dispose());
        
        // Handle ESC key
        dialog.getRootPane().registerKeyboardAction(e -> dialog.dispose(),
            KeyStroke.getKeyStroke(KeyEvent.VK_ESCAPE, 0),
            JComponent.WHEN_IN_FOCUSED_WINDOW);
        
        styleDialog(dialog);
        dialog.pack();
        dialog.setLocationRelativeTo(frame);
        dialog.setVisible(true);
        
        return result[0];
    }
    
    /**
     * Export to the specified format and content type.
     * 
     * @param format The export format (JSON or CSV)
     * @param content The content type (RICH or TRAJECTORIES_ONLY)
     * @param filenameSuffix Suffix to add to the filename
     * @param startDir Optional starting directory for the file chooser (null to use default)
     * @return The directory where the file was saved, or null if cancelled
     */
    private File exportToFormat(ExportFormat format, ExportContent content, String filenameSuffix, File startDir) throws Exception {
        String filename = imp.getTitle();
        if (filename.contains(".")) filename = filename.substring(0, filename.lastIndexOf('.'));
        
        String extension = format == ExportFormat.JSON ? ".json" : ".csv";
        
        // Build filename based on content type
        // Rich format: video_rich_annotations.json or video_annotations.json
        // Trajectories only: video_trajectories.json (no "_annotations" suffix)
        String exportFileName;
        if (content == ExportContent.TRAJECTORIES_ONLY) {
            exportFileName = filename + filenameSuffix + extension;  // e.g., video_trajectories.json
        } else {
            exportFileName = filename + filenameSuffix + "_annotations" + extension;  // e.g., video_rich_annotations.json
        }
        
        JFileChooser chooser = createStyledFileChooser();
        // Start in: the folder of the first file of this export, the tutorial clip's folder (practice
        // files stay with it), the folder used last time, or else the video's folder.
        File videoDir = currentVideoPath == null ? null : new File(currentVideoPath).getAbsoluteFile().getParentFile();
        boolean practice = tutorialActive() && tutorial.isSampleFile(currentVideoPath);
        if (startDir != null && startDir.isDirectory()) {
            chooser.setCurrentDirectory(startDir);
        } else if (practice && videoDir != null) {
            chooser.setCurrentDirectory(videoDir);
        } else if (lastExportAnnotationsDirectory != null && lastExportAnnotationsDirectory.exists()) {
            chooser.setCurrentDirectory(lastExportAnnotationsDirectory);
        } else if (videoDir != null && videoDir.isDirectory()) {
            chooser.setCurrentDirectory(videoDir);
        }
        
        if (format == ExportFormat.JSON) {
            chooser.setFileFilter(new FileNameExtensionFilter("JSON Files (*.json)", "json"));
        } else {
            chooser.setFileFilter(new FileNameExtensionFilter("CSV Files (*.csv)", "csv"));
        }
        
        chooser.setSelectedFile(new File(chooser.getCurrentDirectory(), exportFileName));
        
        if (chooser.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) return null;
        
        File outputFile = chooser.getSelectedFile();
        if (!outputFile.isAbsolute()) {
            // A bare file name belongs in the folder the dialog shows, not RIPPLE's working folder.
            outputFile = new File(chooser.getCurrentDirectory(), outputFile.getPath());
        }
        // Remember this directory for next export annotations operation
        if (!practice && outputFile.getParentFile() != null && outputFile.getParentFile().exists()) {
            lastExportAnnotationsDirectory = outputFile.getParentFile();
            persistChooserDirectories();
        }
        // Ensure correct extension
        if (!outputFile.getName().toLowerCase().endsWith(extension)) {
            outputFile = new File(outputFile.getAbsolutePath() + extension);
        }
        
        // Check if file already exists
        if (outputFile.exists()) {
            int overwrite = JOptionPane.showConfirmDialog(frame,
                "File already exists:\n" + outputFile.getName() + "\n\nWould you like to replace it?",
                "Confirm Overwrite",
                JOptionPane.YES_NO_OPTION,
                JOptionPane.WARNING_MESSAGE);
            if (overwrite != JOptionPane.YES_OPTION) {
                return null;
            }
        }
        
        if (format == ExportFormat.JSON) {
            exportToJson(outputFile, content);
        } else {
            exportToCsv(outputFile, content);
        }
        events.emit(AnnotationEvents.Type.ANNOTATIONS_SAVED, "path", outputFile.getAbsolutePath(),
            "format", format == ExportFormat.JSON ? "json" : "csv",
            "content", content == ExportContent.RICH ? "rich" : "trajectories", "tracks", trackAnnotations.size());
        
        String contentDesc = content == ExportContent.RICH ? "rich format" : "trajectories only";
        
        JOptionPane.showMessageDialog(frame, 
            "Exported " + contentDesc + " to:\n" + outputFile.getAbsolutePath());
        if (content == ExportContent.RICH) {
            markAnnotationsClean();
        }
        
        // Return the parent directory so subsequent exports can start there
        return outputFile.getParentFile();
    }
    
    // =====================================================================
    // Activity log (Tools > Annotation activity)
    // =====================================================================

    private InteractionLog activityLog;
    private volatile boolean pointerLogging;

    private boolean activityLogEnabled() {
        return Boolean.parseBoolean(config.getProperty("activity.log.enabled", "true"));
    }

    /** A random pseudonym made once per installation; the annotator can replace it (for example with a lab code). */
    private String annotatorId() {
        String id = config.getProperty("activity.annotator", "").trim();
        if (id.isEmpty()) {
            id = "annotator-" + UUID.randomUUID().toString().substring(0, 6);
            config.setProperty("activity.annotator", id);
            saveConfig();
        }
        return id;
    }

    private void startActivityLog(String reason) {
        if (activityLog != null || !activityLogEnabled()) {
            return;
        }
        try {
            JSONObject info = new JSONObject();
            info.put("experience", config.getProperty("activity.experience", ""));
            info.put("software", softwareInfo());
            info.put("system", systemInfo());
            info.put("settings", loggedSettingsNow());
            pointerLogging = Boolean.parseBoolean(config.getProperty("activity.log.pointer", "true"));
            info.put("pointer_logged", pointerLogging);
            activityLog = InteractionLog.start(AppDirs.activityDir(), annotatorId(), info, new InteractionLog.Host() {
                @Override
                public Map<String, Map<Integer, Point>> tracks() {
                    return trackAnnotations;
                }

                @Override
                public Set<Integer> hiddenFrames(String trackId) {
                    Map<String, Set<Integer>> hidden = new HashMap<>();
                    addHidden(hidden, trackId, trackOcclusionSegments.get(trackId));
                    return hidden.getOrDefault(trackId, Collections.emptySet());
                }
            });
            events.addListener(activityLog);
            events.emit(AnnotationEvents.Type.SESSION_START, "reason", reason);
        } catch (IOException | RuntimeException e) {
            activityLog = null;
            System.err.println("[RIPPLE] Activity log unavailable: " + e.getMessage());
        }
    }

    private void stopActivityLog(String reason) {
        InteractionLog log = activityLog;
        if (log == null) {
            return;
        }
        events.emit(AnnotationEvents.Type.SESSION_END, "reason", reason);
        events.removeListener(log);
        log.close();
        activityLog = null;
    }

    private JSONObject softwareInfo() {
        JSONObject s = new JSONObject();
        Package pkg = VideoAnnotationTool.class.getPackage();
        String version = pkg == null ? null : pkg.getImplementationVersion();
        s.put("version", version == null ? "dev" : version);
        try {
            s.put("commit", SourceArchiveUpdater.readInstalledVersion(getApplicationDirectory().toPath()));
        } catch (RuntimeException e) {
            s.put("commit", "");
        }
        return s;
    }

    private JSONObject systemInfo() {
        JSONObject s = new JSONObject();
        s.put("os", System.getProperty("os.name", "") + " " + System.getProperty("os.version", ""));
        s.put("arch", System.getProperty("os.arch", ""));
        s.put("java", System.getProperty("java.version", ""));
        s.put("cores", Runtime.getRuntime().availableProcessors());
        try {
            GraphicsConfiguration gc = GraphicsEnvironment.getLocalGraphicsEnvironment().getDefaultScreenDevice()
                .getDefaultConfiguration();
            Rectangle bounds = gc.getBounds();
            s.put("screen_w", bounds.width);
            s.put("screen_h", bounds.height);
            s.put("screen_scale", gc.getDefaultTransform().getScaleX());
        } catch (HeadlessException | NullPointerException e) {
            // No screen information.
        }
        return s;
    }

    private JSONObject loggedSettingsNow() {
        JSONObject s = new JSONObject();
        for (String key : LOGGED_SETTINGS) {
            s.put(key, config.getProperty(key, ""));
        }
        return s;
    }

    /** Cursor over the video, and RIPPLE becoming or ceasing to be the active window. */
    private void installActivityHooks() {
        MouseAdapter pointer = new MouseAdapter() {
            @Override
            public void mouseMoved(MouseEvent e) {
                recordPointer("move", e);
            }

            @Override
            public void mouseDragged(MouseEvent e) {
                recordPointer("drag", e);
            }

            @Override
            public void mouseEntered(MouseEvent e) {
                recordPointer("enter", e);
            }

            @Override
            public void mouseExited(MouseEvent e) {
                recordPointer("exit", e);
            }
        };
        imageLabel.addMouseListener(pointer);
        imageLabel.addMouseMotionListener(pointer);
        // RIPPLE as a whole losing focus to another program. Focus passes through "no window"
        // for a moment when RIPPLE's own dialogs open and close, so "lost" is recorded only
        // after a second with no active RIPPLE window (delay_ms says how late that is).
        boolean[] away = {false};
        Timer lostTimer = new Timer(FOCUS_GRACE_MS, ev -> {
            if (KeyboardFocusManager.getCurrentKeyboardFocusManager().getActiveWindow() == null && !away[0]) {
                away[0] = true;
                events.emit(AnnotationEvents.Type.FOCUS, "state", "lost", "delay_ms", FOCUS_GRACE_MS);
            }
        });
        lostTimer.setRepeats(false);
        Toolkit.getDefaultToolkit().addAWTEventListener(event -> {
            if (!(event instanceof WindowEvent)) {
                return;
            }
            if (event.getID() == WindowEvent.WINDOW_GAINED_FOCUS) {
                lostTimer.stop();
                if (away[0]) {
                    away[0] = false;
                    events.emit(AnnotationEvents.Type.FOCUS, "state", "gained");
                }
            } else if (event.getID() == WindowEvent.WINDOW_LOST_FOCUS
                    && ((WindowEvent) event).getOppositeWindow() == null) {
                lostTimer.restart();
            }
        }, AWTEvent.WINDOW_FOCUS_EVENT_MASK);
    }

    private static final int FOCUS_GRACE_MS = 1000;

    private void recordPointer(String kind, MouseEvent e) {
        InteractionLog log = activityLog;
        if (log == null || !pointerLogging || currentImage == null) {
            return;
        }
        double[] p = screenToImageExact(e.getX(), e.getY());
        log.pointer(kind, currentSlice - 1, p[0], p[1]);
    }

    /** Screen to image coordinates without rounding (the inverse of the mapping drawImage uses). */
    private double[] screenToImageExact(double screenX, double screenY) {
        int imgW = currentImage.getWidth();
        int imgH = currentImage.getHeight();
        double dstW = Math.ceil(imgW * zoomFactor);
        double dstH = Math.ceil(imgH * zoomFactor);
        return new double[]{(screenX - Math.floor(imageOffsetX)) * imgW / dstW,
            (screenY - Math.floor(imageOffsetY)) * imgH / dstH};
    }

    private static double round1(double v) {
        return Math.round(v * 10) / 10.0;
    }

    /** Tells people who update RIPPLE about the activity log, once (new users read it on the welcome card). */
    private void maybeShowActivityNotice() {
        if (Boolean.parseBoolean(config.getProperty("activity.notice.shown", "false"))) {
            return;
        }
        config.setProperty("activity.notice.shown", "true");
        saveConfig();
        if (activityLog == null) {
            return;
        }
        Object[] options = {"OK", "Turn recording off"};
        int choice = JOptionPane.showOptionDialog(frame,
            "<html><body style='width:430px'>" + ACTIVITY_NOTICE
                + "<br><br>Tools › Annotation activity shows it, and turns it off at any time.</body></html>",
            "Annotation activity", JOptionPane.DEFAULT_OPTION, JOptionPane.INFORMATION_MESSAGE, null, options, options[0]);
        if (choice == 1) {
            config.setProperty("activity.log.enabled", "false");
            saveConfig();
            stopActivityLog("turned_off");
        }
    }

    private static final String ACTIVITY_NOTICE = "RIPPLE keeps a record of how you annotate (which frames you "
        + "view, where you click, how long each track takes) in a folder on this computer. It never leaves the "
        + "computer unless you export it, and it helps measure and improve annotation, including training "
        + "software that annotates.";

    private void showActivityDialog() {
        JDialog dialog = new JDialog(frame, "Annotation activity", false);
        dialog.setDefaultCloseOperation(JDialog.DISPOSE_ON_CLOSE);
        JPanel content = new JPanel(new BorderLayout(10, 10));
        content.setBorder(BorderFactory.createEmptyBorder(12, 14, 12, 14));
        content.setBackground(PRIMARY_DARK);

        JLabel summary = new JLabel();
        summary.setForeground(TEXT_PRIMARY);
        summary.setVerticalAlignment(SwingConstants.TOP);
        ActivityTimeline timeline = new ActivityTimeline(PANEL_DARK, TEXT_SECONDARY, new Color(58, 62, 70),
            new Color(150, 160, 178));
        String[] columns = {"Track", "Active time (s)", "First clicks", "Corrections", "Median correction (px)",
            "Frames viewed", "Completed at (s)"};
        List<Object[]> rows = new ArrayList<>();
        JTable table = createDataTable(columns, rows);

        Runnable refresh = () -> {
            InteractionLog log = activityLog;
            ActivityStats st = log == null ? null
                : ActivityStats.compute(log.eventsSoFar(), log.pointerTimes(), ActivityStats.DEFAULT_IDLE_MS);
            summary.setText(activitySummaryHtml(st, log));
            timeline.setStats(st);
            rows.clear();
            if (st != null) {
                for (ActivityStats.TrackRow r : st.tracks.values()) {
                    rows.add(new Object[]{r.track, round1(r.activeSeconds), r.seeds, r.corrections, r.medianError(),
                        r.framesVisited.size(), r.completedAt});
                }
            }
            ((javax.swing.table.AbstractTableModel) table.getModel()).fireTableDataChanged();
        };

        JPanel center = new JPanel(new BorderLayout(8, 8));
        center.setOpaque(false);
        JPanel timelineBox = new JPanel(new BorderLayout());
        timelineBox.setBackground(PANEL_DARK);
        timelineBox.setBorder(BorderFactory.createTitledBorder(BorderFactory.createLineBorder(new Color(58, 62, 70)),
            "Order of work: the frame on screen over time", 0, 0, null, TEXT_SECONDARY));
        timelineBox.add(timeline, BorderLayout.CENTER);
        center.add(timelineBox, BorderLayout.NORTH);
        JScrollPane tableScroll = new JScrollPane(table);
        tableScroll.setPreferredSize(new Dimension(760, 150));
        center.add(tableScroll, BorderLayout.CENTER);

        // Settings: recording, cursor, annotator ID, experience.
        JCheckBox record = new JCheckBox("Record my annotation activity on this computer", activityLogEnabled());
        JCheckBox cursor = new JCheckBox("Include the cursor over the video",
            Boolean.parseBoolean(config.getProperty("activity.log.pointer", "true")));
        JTextField annotator = new JTextField(annotatorId(), 14);
        annotator.setToolTipText("A code for you, not your name (for example the code your lab gave you)");
        String[] levels = {"not set", "new to annotation", "some experience", "expert"};
        JComboBox<String> experience = new JComboBox<>(levels);
        String savedLevel = config.getProperty("activity.experience", "");
        experience.setSelectedItem(savedLevel.isEmpty() ? "not set" : savedLevel);
        experience.setToolTipText("Optional; stored with each session");
        Runnable restart = () -> {
            stopActivityLog("settings_changed");
            startActivityLog("settings_changed");
            refresh.run();
        };
        record.addActionListener(e -> {
            config.setProperty("activity.log.enabled", String.valueOf(record.isSelected()));
            saveConfig();
            if (record.isSelected()) {
                startActivityLog("turned_on");
            } else {
                stopActivityLog("turned_off");
            }
            cursor.setEnabled(record.isSelected());
            refresh.run();
        });
        cursor.setEnabled(record.isSelected());
        cursor.addActionListener(e -> {
            config.setProperty("activity.log.pointer", String.valueOf(cursor.isSelected()));
            saveConfig();
            pointerLogging = cursor.isSelected();
        });
        ActionListener applyProfile = e -> {
            String id = InteractionLog.safeName(annotator.getText());
            annotator.setText(id);
            String level = "not set".equals(experience.getSelectedItem()) ? "" : (String) experience.getSelectedItem();
            if (id.equals(config.getProperty("activity.annotator", ""))
                    && Objects.equals(level, config.getProperty("activity.experience", ""))) {
                return;
            }
            config.setProperty("activity.annotator", id);
            config.setProperty("activity.experience", level == null ? "" : level);
            saveConfig();
            if (activityLog != null) {
                restart.run();  // a new session, filed under the new ID
            }
        };
        annotator.addActionListener(applyProfile);
        annotator.addFocusListener(new FocusAdapter() {
            @Override
            public void focusLost(FocusEvent e) {
                applyProfile.actionPerformed(null);
            }
        });
        experience.addActionListener(applyProfile);

        JPanel settings = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 2));
        settings.setOpaque(false);
        settings.add(record);
        settings.add(cursor);
        JPanel profile = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 2));
        profile.setOpaque(false);
        profile.add(new JLabel("Annotator ID:"));
        profile.add(annotator);
        profile.add(new JLabel("Experience:"));
        profile.add(experience);

        JButton open = createStyledButton("Open log folder");
        open.addActionListener(e -> {
            InteractionLog log = activityLog;
            openFolder(log != null ? log.folder() : AppDirs.activityDir());
        });
        JButton export = createStyledButton("Export all sessions...");
        export.addActionListener(e -> exportActivityLogs(dialog));
        JButton update = createStyledButton("Refresh");
        update.addActionListener(e -> refresh.run());
        JButton close = createAccentButton("Close", null);
        close.addActionListener(e -> dialog.dispose());
        JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 2));
        buttons.setOpaque(false);
        buttons.add(open);
        buttons.add(export);
        buttons.add(update);
        buttons.add(close);

        JPanel south = new JPanel();
        south.setOpaque(false);
        south.setLayout(new BoxLayout(south, BoxLayout.Y_AXIS));
        for (JComponent c : new JComponent[]{settings, profile, buttons}) {
            c.setAlignmentX(Component.LEFT_ALIGNMENT);
            south.add(c);
        }
        content.add(summary, BorderLayout.NORTH);
        content.add(center, BorderLayout.CENTER);
        content.add(south, BorderLayout.SOUTH);
        dialog.setContentPane(content);
        styleDialog(dialog);
        refresh.run();
        Timer live = new Timer(5000, e -> refresh.run());
        live.start();
        dialog.addWindowListener(new WindowAdapter() {
            @Override
            public void windowClosed(WindowEvent e) {
                live.stop();
            }
        });
        dialog.setSize(900, 720);
        dialog.setLocationRelativeTo(frame);
        dialog.setVisible(true);
    }

    private String activitySummaryHtml(ActivityStats st, InteractionLog log) {
        if (log == null) {
            return "<html><body style='width:760px'>Recording is off. Turn it on below to see how you annotate and "
                + "keep a record of it.<br><br>" + ACTIVITY_NOTICE + "</body></html>";
        }
        StringBuilder sb = new StringBuilder("<html><body style='width:760px'>");
        sb.append("<b>This session</b>: ").append(ActivityStats.duration(st.wallSeconds)).append(", of which ")
            .append(ActivityStats.duration(st.activeSeconds)).append(" active (pauses over ")
            .append(st.idleLimitMs / 1000).append(" s and time in other programs are left out).<br>");
        sb.append("Tracks: ").append(st.tracksCreated).append(" started, ").append(st.tracksCompleted)
            .append(" completed, ").append(st.tracksDeleted).append(" deleted. Clicks: ")
            .append(plural(st.seeds, "first click")).append(" and ").append(plural(st.corrections, "correction"));
        if (!st.correctionErrors.isEmpty()) {
            sb.append(" (median ").append(ActivityStats.oneDecimal(st.medianCorrectionError()))
                .append(" px from where the track was)");
        }
        sb.append(". Undo ").append(st.undos).append(", redo ").append(st.redos).append(".<br>");
        sb.append("Frames viewed: ").append(st.framesVisited.size());
        if (totalSlices > 0) {
            sb.append(" of ").append(totalSlices);
        }
        sb.append(". Moving through the video: ").append(st.navigationSummary()).append('.');
        if (st.suggestionsShown > 0) {
            sb.append(" Suggested frames: ").append(st.suggestionsShown).append(" shown, ")
                .append(st.suggestionsFollowed).append(" followed.");
        }
        sb.append("<br><span style='color:#9aa3b2'>Annotator ID ").append(escapeHtml(annotatorId()))
            .append(" · session ").append(escapeHtml(log.folder().getName()))
            .append(" (Open log folder shows the files)</span>");
        return sb.append("</body></html>").toString();
    }

    private void openFolder(File folder) {
        try {
            Files.createDirectories(folder.toPath());
            if (Desktop.isDesktopSupported() && Desktop.getDesktop().isSupported(Desktop.Action.OPEN)) {
                Desktop.getDesktop().open(folder);
                return;
            }
        } catch (IOException | RuntimeException e) {
            // Fall through to showing the path.
        }
        JTextField path = new JTextField(folder.getAbsolutePath(), 50);
        path.setEditable(false);
        JOptionPane.showMessageDialog(frame, path, "Log folder", JOptionPane.INFORMATION_MESSAGE);
    }

    /** Puts every recorded session into one ZIP file, after saying what is in it. */
    private void exportActivityLogs(Component parent) {
        File root = AppDirs.activityDir();
        List<java.nio.file.Path> files = new ArrayList<>();
        if (root.isDirectory()) {
            try (java.util.stream.Stream<java.nio.file.Path> walk = Files.walk(root.toPath())) {
                walk.filter(Files::isRegularFile).filter(p -> !p.getFileName().toString().endsWith(".tmp"))
                    .forEach(files::add);
            } catch (IOException e) {
                JOptionPane.showMessageDialog(parent, "Could not read " + root + ":\n" + e.getMessage(),
                    "Export activity", JOptionPane.WARNING_MESSAGE);
                return;
            }
        }
        long sessions = files.stream().filter(p -> p.getFileName().toString().equals("session.json")).count();
        if (sessions == 0) {
            JOptionPane.showMessageDialog(parent, "No sessions recorded yet.", "Export activity",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        long bytes = files.stream().mapToLong(p -> p.toFile().length()).sum();
        int ok = JOptionPane.showConfirmDialog(parent, "<html><body style='width:420px'>Export "
                + plural((int) sessions, "session") + " (" + String.format(Locale.ROOT, "%.1f", bytes / 1048576.0)
                + " MB) as one ZIP file?<br><br>They contain your annotator ID, what you clicked and when, the cursor "
                + "over the video, the names of the videos (not their folders) and your settings. Look through them "
                + "before you share them.</body></html>",
            "Export activity", JOptionPane.OK_CANCEL_OPTION, JOptionPane.QUESTION_MESSAGE);
        if (ok != JOptionPane.OK_OPTION) {
            return;
        }
        JFileChooser chooser = createStyledFileChooser();
        chooser.setCurrentDirectory(new File(System.getProperty("user.home", ".")));
        chooser.setSelectedFile(new File("ripple-activity-" + InteractionLog.safeName(annotatorId()) + "-"
            + java.time.LocalDate.now() + ".zip"));
        chooser.setFileFilter(new FileNameExtensionFilter("ZIP files (*.zip)", "zip"));
        if (chooser.showSaveDialog(parent) != JFileChooser.APPROVE_OPTION) {
            return;
        }
        File out = chooser.getSelectedFile();
        if (!out.getName().toLowerCase(Locale.ROOT).endsWith(".zip")) {
            out = new File(out.getPath() + ".zip");
        }
        try (java.util.zip.ZipOutputStream zip = new java.util.zip.ZipOutputStream(
                new BufferedOutputStream(new FileOutputStream(out)))) {
            for (java.nio.file.Path p : files) {
                String name = root.toPath().relativize(p).toString().replace(File.separatorChar, '/');
                zip.putNextEntry(new java.util.zip.ZipEntry("ripple-activity/" + name));
                Files.copy(p, zip);
                zip.closeEntry();
            }
        } catch (IOException e) {
            JOptionPane.showMessageDialog(parent, "Could not write " + out + ":\n" + e.getMessage(),
                "Export activity", JOptionPane.WARNING_MESSAGE);
            return;
        }
        events.emit(AnnotationEvents.Type.EXPORTED, "kind", "activity", "path", out.getAbsolutePath(),
            "sessions", sessions);
        setStatus("Exported " + plural((int) sessions, "session") + " to " + out.getName());
    }

    // =====================================================================
    // Interactive tutorial
    // =====================================================================

    private boolean tutorialActive() {
        return tutorial != null && tutorial.isActive();
    }

    /** Shows the tutorial's welcome card once, on the first launch. */
    private void maybeOfferTutorial() {
        if (Boolean.parseBoolean(config.getProperty("tutorial.offered", "false"))) {
            maybeShowActivityNotice();
            return;
        }
        config.setProperty("tutorial.offered", "true");
        config.setProperty("activity.notice.shown", "true");  // the welcome card says it
        saveConfig();
        startTutorial();
    }

    /** The showing component with this name under root (setName), or null. */
    private static Component findNamed(Container root, String name) {
        for (Component c : root.getComponents()) {
            if (name.equals(c.getName()) && c.isShowing()) {
                return c;
            }
            if (c instanceof Container) {
                Component found = findNamed((Container) c, name);
                if (found != null) {
                    return found;
                }
            }
        }
        return null;
    }

    private void startTutorial() {
        if (tutorialActive()) {
            return;
        }
        try {
            tutorial = new Tutorial(new Tutorial.Host() {
                @Override public JFrame frame() { return frame; }
                @Override public void openVideo(File video) { openTiff(pageLabel, video); }
                @Override public void computeFlow() {
                    if (!opticalFlowComputed) {
                        computeOpticalFlowRemote();
                    }
                }
                @Override public Map<Integer, Point> track(String id) {
                    return id == null ? null : trackAnnotations.get(id);
                }
                @Override public Component pointTarget(String key) {
                    return findNamed(frame.getContentPane(), key);
                }
                @Override public int currentFrame() { return currentSlice - 1; }
                @Override public void showFrame(int frame0) {
                    navigateVia("tutorial");
                    goToFrame(frame0 + 1);
                    refreshAnnotationList();
                    imageLabel.repaint();
                }
                @Override public void repaintVideo() {
                    if (imageLabel != null) {
                        imageLabel.repaint();
                    }
                }
                @Override public Map<String, String> settings(Collection<String> keys) {
                    Map<String, String> values = new LinkedHashMap<>();
                    for (String key : keys) {
                        values.put(key, config.getProperty(key));
                    }
                    return values;
                }
                @Override public void applySettings(Map<String, String> values) {
                    values.forEach((key, value) -> {
                        if (value == null) {
                            config.remove(key);
                        } else {
                            config.setProperty(key, value);
                        }
                    });
                    saveConfig();
                    reloadConfigurationPanel();
                }
                @Override public JButton accentButton(String text) { return createAccentButton(text, null); }
                @Override public JButton plainButton(String text) { return createStyledButton(text); }
                @Override public void tutorialClosed(boolean finished) {
                    if (finished) {
                        config.setProperty("tutorial.completed", "true");
                        saveConfig();
                    }
                }
            }, events);
            if (activityLog != null) {
                tutorial.setWelcomeNote("<span style='color:#9aa3b2'>" + ACTIVITY_NOTICE
                    + " Tools › Annotation activity shows it and turns it off.</span>");
            }
            tutorial.start();
        } catch (IOException ex) {
            JOptionPane.showMessageDialog(frame, "The tutorial could not start:\n" + ex.getMessage(),
                "Tutorial", JOptionPane.WARNING_MESSAGE);
        }
    }

    // =====================================================================
    // Labels and notes, scale, track statistics, quality checks, exports
    // =====================================================================

    /** Labels offered in the track menu: the saved label list plus every label in use. */
    private List<String> knownLabels() {
        TreeSet<String> labels = new TreeSet<>(String.CASE_INSENSITIVE_ORDER);
        for (String label : config.getProperty("track.labels", "").split(",")) {
            if (!label.trim().isEmpty()) {
                labels.add(label.trim());
            }
        }
        labels.addAll(trackLabels.values());
        return new ArrayList<>(labels);
    }

    private void rememberLabel(String label) {
        List<String> labels = knownLabels();
        if (!labels.contains(label)) {
            labels.add(label);
        }
        config.setProperty("track.labels", String.join(",", labels));
        saveConfig();
    }

    /** Text for an HTML tooltip: escapes the characters HTML treats specially. */
    private static String escapeHtml(String text) {
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }

    /** A stable colour per label, so the same label looks the same in every video. */
    private static Color labelColor(String label) {
        float hue = (label.toLowerCase(Locale.ROOT).hashCode() & 0xffff) / 65536f;
        return Color.getHSBColor(hue, 0.45f, 0.5f);
    }

    private void showTrackContextMenu(String trackId, Component invoker, int x, int y) {
        JPopupMenu menu = new JPopupMenu();
        JMenu labelMenu = new JMenu("Label");
        ButtonGroup group = new ButtonGroup();
        String current = trackLabels.get(trackId);
        JRadioButtonMenuItem none = new JRadioButtonMenuItem("No label", current == null);
        none.addActionListener(e -> setTrackLabel(trackId, null));
        group.add(none);
        labelMenu.add(none);
        for (String label : knownLabels()) {
            JRadioButtonMenuItem item = new JRadioButtonMenuItem(label, label.equals(current));
            item.addActionListener(e -> setTrackLabel(trackId, label));
            group.add(item);
            labelMenu.add(item);
        }
        labelMenu.addSeparator();
        JMenuItem newLabel = new JMenuItem("New label...");
        newLabel.addActionListener(e -> {
            String name = JOptionPane.showInputDialog(frame, "New label for " + trackId + " (for example neuron):",
                "New label", JOptionPane.PLAIN_MESSAGE);
            if (name != null && !name.trim().isEmpty()) {
                String clean = name.trim().replace(",", " ");
                rememberLabel(clean);
                setTrackLabel(trackId, clean);
            }
        });
        labelMenu.add(newLabel);
        menu.add(labelMenu);
        JMenuItem note = new JMenuItem(trackNotes.containsKey(trackId) ? "Edit note..." : "Add note...");
        note.addActionListener(e -> editTrackNote(trackId));
        menu.add(note);
        menu.addSeparator();
        JMenuItem stats = new JMenuItem("Track statistics...");
        stats.addActionListener(e -> showTrackStatistics());
        menu.add(stats);
        JMenuItem check = new JMenuItem("Check tracks for problems...");
        check.addActionListener(e -> showQualityCheck());
        menu.add(check);
        menu.show(invoker, x, y);
    }

    private void setTrackLabel(String trackId, String label) {
        if (Objects.equals(trackLabels.get(trackId), label) || !allowBatchAnnotation("label tracks")) {
            return;
        }
        saveState(label == null ? "Remove label of " + trackId : "Label " + trackId);
        if (label == null) {
            trackLabels.remove(trackId);
        } else {
            trackLabels.put(trackId, label);
        }
        events.emit(AnnotationEvents.Type.LABEL_SET, "track", trackId, "label", label);
        markAnnotationsDirty();
        refreshAnnotationList();
        setStatus(label == null ? trackId + ": label removed" : trackId + " labelled \"" + label + "\"");
    }

    private void editTrackNote(String trackId) {
        if (!allowBatchAnnotation("edit notes")) {
            return;
        }
        JTextArea area = new JTextArea(trackNotes.getOrDefault(trackId, ""), 6, 40);
        area.setLineWrap(true);
        area.setWrapStyleWord(true);
        int choice = JOptionPane.showConfirmDialog(frame, new JScrollPane(area), "Note for " + trackId,
            JOptionPane.OK_CANCEL_OPTION, JOptionPane.PLAIN_MESSAGE);
        if (choice != JOptionPane.OK_OPTION) {
            return;
        }
        String text = area.getText().trim();
        String updated = text.isEmpty() ? null : text;
        if (Objects.equals(trackNotes.get(trackId), updated)) {
            return;
        }
        saveState("Note on " + trackId);
        if (updated == null) {
            trackNotes.remove(trackId);
        } else {
            trackNotes.put(trackId, updated);
        }
        events.emit(AnnotationEvents.Type.NOTE_SET, "track", trackId, "chars", updated == null ? 0 : updated.length());
        markAnnotationsDirty();
        refreshAnnotationList();
        setStatus(updated == null ? trackId + ": note removed" : "Note saved for " + trackId);
    }

    /** Labels and notes from every clip file, so a resumed clip session shows them all. */
    private void mergeLabelsFromAllClips() {
        if (batchCoordinator.getManifest() == null) {
            return;
        }
        for (VideoBatchManifest.ClipEntry entry : batchCoordinator.getManifest().batches) {
            try {
                VideoBatchStore.ClipSnapshot snap = VideoBatchStore.load(batchCoordinator.annotationFile(entry.index));
                snap.labels.forEach(trackLabels::putIfAbsent);
                snap.notes.forEach(trackNotes::putIfAbsent);
            } catch (Exception ignored) {
                // A clip that was never saved has no file yet.
            }
        }
    }

    private void showCalibrationDialog() {
        JTextField pixel = new JTextField(Calibration.trim(calibration.pixelSize), 8);
        JComboBox<String> spaceUnit = new JComboBox<>(new String[]{"px", "nm", "µm", "mm"});
        spaceUnit.setEditable(true);
        spaceUnit.setSelectedItem(calibration.spaceUnit);
        JTextField interval = new JTextField(Calibration.trim(calibration.frameInterval), 8);
        JComboBox<String> timeUnit = new JComboBox<>(new String[]{"frame", "ms", "s", "min", "h"});
        timeUnit.setEditable(true);
        timeUnit.setSelectedItem(calibration.timeUnit);
        JPanel panel = new JPanel(new GridBagLayout());
        GridBagConstraints c = new GridBagConstraints();
        c.insets = new Insets(4, 4, 4, 4);
        c.anchor = GridBagConstraints.WEST;
        c.gridx = 0; c.gridy = 0;
        panel.add(new JLabel("Pixel size:"), c);
        c.gridx = 1;
        panel.add(pixel, c);
        c.gridx = 2;
        panel.add(spaceUnit, c);
        c.gridx = 0; c.gridy = 1;
        panel.add(new JLabel("Frame interval:"), c);
        c.gridx = 1;
        panel.add(interval, c);
        c.gridx = 2;
        panel.add(timeUnit, c);
        c.gridx = 0; c.gridy = 2; c.gridwidth = 3;
        JLabel hint = new JLabel("<html>Size of one pixel of the original video and the time between frames.<br>"
            + "RIPPLE reads both from TIFFs that ImageJ or Fiji saved; px and frame mean uncalibrated.<br>"
            + "Track statistics and exports use them. The scale is saved with the annotations.</html>");
        hint.setForeground(TEXT_SECONDARY);
        panel.add(hint, c);
        int choice = JOptionPane.showConfirmDialog(frame, panel, "Scale and frame interval",
            JOptionPane.OK_CANCEL_OPTION, JOptionPane.PLAIN_MESSAGE);
        if (choice != JOptionPane.OK_OPTION) {
            return;
        }
        try {
            String sUnit = String.valueOf(spaceUnit.getSelectedItem()).trim();
            String tUnit = String.valueOf(timeUnit.getSelectedItem()).trim();
            double size = "px".equals(sUnit) ? 1.0 : Double.parseDouble(pixel.getText().trim().replace(',', '.'));
            double dt = "frame".equals(tUnit) ? 1.0 : Double.parseDouble(interval.getText().trim().replace(',', '.'));
            if (!(size > 0) || !(dt > 0)) {
                throw new NumberFormatException();
            }
            Calibration updated = new Calibration(size, sUnit, dt, tUnit);
            if (!updated.equals(calibration)) {
                calibration = updated;
                markAnnotationsDirty();
            }
            setStatus("Scale: " + calibration);
        } catch (NumberFormatException ex) {
            JOptionPane.showMessageDialog(frame, "Enter a pixel size and a frame interval above zero.",
                "Scale and frame interval", JOptionPane.WARNING_MESSAGE);
        }
    }

    /** Track positions and hidden frames for analysis and export (in clip mode: the whole video). */
    private static final class AnalysisData {
        final Map<String, Map<Integer, Point>> tracks;
        final Map<String, Set<Integer>> hidden;
        final Map<String, Integer> corrections = new HashMap<>();
        final Map<String, Long> timeMs = new HashMap<>();
        final Map<String, Boolean> completed = new HashMap<>();

        AnalysisData(Map<String, Map<Integer, Point>> tracks, Map<String, Set<Integer>> hidden) {
            this.tracks = tracks;
            this.hidden = hidden;
        }

        List<String> sortedIds() {
            List<String> ids = new ArrayList<>(tracks.keySet());
            ids.removeIf(id -> tracks.get(id) == null || tracks.get(id).isEmpty());
            ids.sort(VideoAnnotationTool::compareTrackIds);
            return ids;
        }
    }

    private static int compareTrackIds(String a, String b) {
        String na = a.replaceAll("\\D", "");
        String nb = b.replaceAll("\\D", "");
        if (a.replaceAll("\\d", "").equals(b.replaceAll("\\d", "")) && !na.isEmpty() && !nb.isEmpty()
                && na.length() < 10 && nb.length() < 10) {
            return Long.compare(Long.parseLong(na), Long.parseLong(nb));
        }
        return a.compareToIgnoreCase(b);
    }

    private static void addHidden(Map<String, Set<Integer>> hidden, String trackId, List<int[]> segments) {
        if (segments == null) {
            return;
        }
        Set<Integer> frames = hidden.computeIfAbsent(trackId, k -> new HashSet<>());
        for (int[] seg : segments) {
            if (seg != null && seg.length >= 2) {
                for (int f = seg[0]; f <= seg[1]; f++) {
                    frames.add(f);
                }
            }
        }
    }

    /** Returns null (after telling the user) when the working clip could not be saved first. */
    private AnalysisData collectAnalysisData() {
        if (!batchCoordinator.isEnabled()) {
            Map<String, Set<Integer>> hidden = new HashMap<>();
            trackOcclusionSegments.forEach((id, segments) -> addHidden(hidden, id, segments));
            AnalysisData data = new AnalysisData(copyTrackMap(trackAnnotations), hidden);
            for (String id : trackAnnotations.keySet()) {
                List<Anchor> anchors = trackAnchors.get(id);
                data.corrections.put(id, anchors == null ? 0 : anchors.size());
                data.timeMs.put(id, getTrackTotalTime(id));
                data.completed.put(id, trackCompleted.getOrDefault(id, false));
            }
            return data;
        }
        if (!saveWorkingClipSilent()) {
            JOptionPane.showMessageDialog(frame, "Could not save the current clip, so the whole video cannot be read.",
                "Clips", JOptionPane.WARNING_MESSAGE);
            return null;
        }
        Map<String, Set<Integer>> hidden = new HashMap<>();
        List<Map<String, Map<Integer, Point>>> clips = new ArrayList<>();
        List<Long> saved = new ArrayList<>();
        Map<String, Set<Integer>> anchorFrames = new HashMap<>();
        Map<String, Long> time = new HashMap<>();
        Map<String, Boolean> complete = new HashMap<>();
        for (VideoBatchManifest.ClipEntry entry : batchCoordinator.getManifest().batches) {
            try {
                boolean working = batchCoordinator.isWork() && entry.index == batchCoordinator.workingClipIndex();
                VideoBatchStore.ClipSnapshot snap = working ? snapshotFromMemory()
                    : VideoBatchStore.load(batchCoordinator.annotationFile(entry.index));
                clips.add(snap.tracks);
                saved.add(entry.lastSavedMs);
                snap.occlusions.forEach((id, segments) -> addHidden(hidden, id, segments));
                snap.anchors.forEach((id, anchors) -> {
                    if (anchors != null) {
                        Set<Integer> frames = anchorFrames.computeIfAbsent(id, k -> new HashSet<>());
                        anchors.forEach(a -> frames.add(a.frame));
                    }
                });
                for (String id : snap.tracks.keySet()) {
                    long ms = working ? getTrackTotalTime(id) : snap.timeMs.getOrDefault(id, 0L);
                    time.merge(id, ms, Long::sum);
                    complete.merge(id, snap.completed.getOrDefault(id, false), Boolean::logicalAnd);
                }
            } catch (Exception ex) {
                clips.add(Collections.emptyMap());
                saved.add(0L);
            }
        }
        AnalysisData data = new AnalysisData(VideoBatchPlan.mergeClipTracks(clips, saved), hidden);
        for (String id : data.tracks.keySet()) {
            data.corrections.put(id, anchorFrames.getOrDefault(id, Collections.emptySet()).size());
            data.timeMs.put(id, time.getOrDefault(id, 0L));
            data.completed.put(id, complete.getOrDefault(id, false));
        }
        return data;
    }

    /** Select a track and show one of its frames (0-indexed), as review navigation does. */
    private void showTrackAt(String trackId, int frame0) {
        if (trackId != null && trackAnnotations.containsKey(trackId)) {
            selectedTrackId = trackId;
        }
        navigateVia("table");
        goToFrame(frame0 + 1);
        if (currentSlice != frame0 + 1) {
            setStatus("Frame " + (frame0 + 1) + " is in another clip; switch to that clip to edit it.");
        } else {
            focusOnTrack(trackId);
        }
        refreshAnnotationList();
        imageLabel.repaint();
        frameSlider.repaint();
    }

    /** A sortable, read-only table; numbers keep their type so columns sort numerically. */
    private JTable createDataTable(String[] columns, List<Object[]> rows) {
        javax.swing.table.AbstractTableModel model = new javax.swing.table.AbstractTableModel() {
            @Override public int getRowCount() { return rows.size(); }
            @Override public int getColumnCount() { return columns.length; }
            @Override public String getColumnName(int c) { return columns[c]; }
            @Override public Object getValueAt(int r, int c) { return rows.get(r)[c]; }
            @Override public Class<?> getColumnClass(int c) {
                for (Object[] row : rows) {
                    if (row[c] != null) {
                        return row[c].getClass();
                    }
                }
                return Object.class;
            }
        };
        JTable table = new JTable(model) {
            @Override
            public boolean getScrollableTracksViewportWidth() {
                // Fill the window when the columns fit; otherwise scroll sideways instead of squeezing them.
                return getParent() == null || getPreferredSize().width <= getParent().getWidth();
            }
        };
        table.setAutoCreateRowSorter(true);
        table.setFillsViewportHeight(true);
        table.setRowHeight(24);
        table.setAutoResizeMode(JTable.AUTO_RESIZE_SUBSEQUENT_COLUMNS);
        // Text and whole numbers: the usual renderers, with some room between the text and the grid lines.
        table.setDefaultRenderer(Object.class, paddedRenderer(SwingConstants.LEADING));
        table.setDefaultRenderer(Number.class, paddedRenderer(SwingConstants.RIGHT));
        // One number of decimals per column (see TableFormat), worked out again when the rows change.
        Map<Integer, Integer> decimals = new HashMap<>();
        table.getModel().addTableModelListener(e -> {
            decimals.clear();
            SwingUtilities.invokeLater(() -> fitColumns(table));
        });
        SwingUtilities.invokeLater(() -> fitColumns(table));
        table.setDefaultRenderer(Double.class, new javax.swing.table.DefaultTableCellRenderer() {
            @Override
            public Component getTableCellRendererComponent(JTable t, Object value, boolean selected,
                                                           boolean focused, int row, int column) {
                super.getTableCellRendererComponent(t, value, selected, focused, row, column);
                setHorizontalAlignment(SwingConstants.RIGHT);
                setBorder(BorderFactory.createCompoundBorder(getBorder(), CELL_PADDING));
                if (value instanceof Double) {
                    int c = t.convertColumnIndexToModel(column);
                    int d = decimals.computeIfAbsent(c, k -> {
                        List<Object> values = new ArrayList<>(rows.size());
                        for (Object[] r : rows) {
                            values.add(r[k]);
                        }
                        return TableFormat.decimals(values);
                    });
                    setText(TableFormat.format((Double) value, d));
                }
                return this;
            }
        });
        return table;
    }

    private static final javax.swing.border.Border CELL_PADDING = BorderFactory.createEmptyBorder(0, 6, 0, 6);

    private static javax.swing.table.TableCellRenderer paddedRenderer(int alignment) {
        javax.swing.table.DefaultTableCellRenderer renderer = new javax.swing.table.DefaultTableCellRenderer() {
            @Override
            public Component getTableCellRendererComponent(JTable t, Object value, boolean selected,
                                                           boolean focused, int row, int column) {
                super.getTableCellRendererComponent(t, value, selected, focused, row, column);
                setBorder(BorderFactory.createCompoundBorder(getBorder(), CELL_PADDING));
                return this;
            }
        };
        renderer.setHorizontalAlignment(alignment);
        return renderer;
    }

    /** Widens each column to its header and widest cell (up to 360 px). */
    private static void fitColumns(JTable table) {
        javax.swing.table.TableColumnModel columns = table.getColumnModel();
        for (int c = 0; c < columns.getColumnCount(); c++) {
            javax.swing.table.TableColumn column = columns.getColumn(c);
            javax.swing.table.TableCellRenderer header = column.getHeaderRenderer() != null
                ? column.getHeaderRenderer() : table.getTableHeader().getDefaultRenderer();
            int width = header.getTableCellRendererComponent(table, column.getHeaderValue(), false, false, -1, c)
                .getPreferredSize().width;
            for (int r = 0; r < Math.min(table.getRowCount(), 500); r++) {
                width = Math.max(width, table.prepareRenderer(table.getCellRenderer(r, c), r, c).getPreferredSize().width);
            }
            column.setPreferredWidth(Math.min(360, width + 16));
        }
        table.revalidate();
    }

    private static String plural(int n, String noun) {
        return n + " " + noun + (n == 1 ? "" : "s");
    }

    private String toCsv(JTable table) {
        StringBuilder sb = new StringBuilder();
        for (int c = 0; c < table.getColumnCount(); c++) {
            sb.append(c > 0 ? "," : "").append(escapeCsv(table.getColumnName(c)));
        }
        sb.append('\n');
        for (int r = 0; r < table.getRowCount(); r++) {
            for (int c = 0; c < table.getColumnCount(); c++) {
                Object v = table.getValueAt(r, c);
                String text = v == null ? "" : v instanceof Double
                    ? (Double.isNaN((Double) v) ? "" : Double.toString((Double) v)) : v.toString();
                sb.append(c > 0 ? "," : "").append(escapeCsv(text));
            }
            sb.append('\n');
        }
        return sb.toString();
    }

    /** File chooser for an export, opening in the output folder with a suggested file name. */
    private File chooseExportFile(String title, String suffix, String description, String extension) {
        JFileChooser chooser = createStyledFileChooser();
        chooser.setDialogTitle(title);
        File dir = new File(getOutputDirectory());
        if (dir.isDirectory()) {
            chooser.setCurrentDirectory(dir);
        }
        chooser.setSelectedFile(new File(dir, currentVideoBaseName() + suffix));
        chooser.setFileFilter(new FileNameExtensionFilter(description, extension));
        if (chooser.showSaveDialog(frame) != JFileChooser.APPROVE_OPTION) {
            return null;
        }
        File file = chooser.getSelectedFile();
        if (!file.getName().toLowerCase(Locale.ROOT).endsWith("." + extension)) {
            file = new File(file.getParentFile(), file.getName() + "." + extension);
        }
        if (file.exists() && JOptionPane.showConfirmDialog(frame, file.getName() + " exists. Replace it?",
                title, JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) {
            return null;
        }
        return file;
    }

    private JDialog createTableDialog(String title, JComponent top, JTable table, JComponent... buttons) {
        JDialog dialog = new JDialog(frame, title, false);
        dialog.setLayout(new BorderLayout(8, 8));
        JPanel content = new JPanel(new BorderLayout(8, 8));
        content.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
        if (top != null) {
            content.add(top, BorderLayout.NORTH);
        }
        JScrollPane scroll = new JScrollPane(table);
        styleScrollPane(scroll);
        content.add(scroll, BorderLayout.CENTER);
        JPanel buttonRow = new JPanel(new FlowLayout(FlowLayout.RIGHT, 8, 0));
        for (JComponent b : buttons) {
            buttonRow.add(b);
        }
        JButton close = createStyledButton("Close");
        close.addActionListener(e -> dialog.dispose());
        buttonRow.add(close);
        content.add(buttonRow, BorderLayout.SOUTH);
        dialog.add(content);
        dialog.setSize(Math.min(1180, Math.max(720, table.getColumnCount() * 92)), 520);
        dialog.setLocationRelativeTo(frame);
        return dialog;
    }

    private void showTrackStatistics() {
        if (imp == null) {
            setStatus("Open a video first");
            return;
        }
        AnalysisData data = collectAnalysisData();
        if (data == null) {
            return;
        }
        List<String> ids = data.sortedIds();
        if (ids.isEmpty()) {
            JOptionPane.showMessageDialog(frame, "There are no tracks to measure yet.", "Track statistics",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        Calibration cal = calibration;
        String space = cal.spaceUnit;
        String[] columns = {"Track", "Label", "Status", "Points", "Visible", "First frame", "Last frame",
            "Duration (" + cal.timeUnit + ")", "Path (" + space + ")", "Net displacement (" + space + ")",
            "Mean speed (" + cal.speedUnit() + ")", "Max speed (" + cal.speedUnit() + ")", "Straightness",
            "Anchors", "Time spent (s)"};
        List<Object[]> rows = new ArrayList<>();
        for (String id : ids) {
            TrackMeasurements.Row r = TrackMeasurements.measure(id, data.tracks.get(id), data.hidden.get(id),
                scaleFactorX, scaleFactorY, cal);
            rows.add(new Object[]{id, trackLabels.getOrDefault(id, ""),
                data.completed.getOrDefault(id, false) ? "Complete" : "In progress",
                r.points, r.visibleFrames, r.firstFrame + 1, r.lastFrame + 1, r.duration, r.pathLength,
                r.netDisplacement, r.meanSpeed, r.maxSpeed, r.straightness,
                data.corrections.getOrDefault(id, 0), data.timeMs.getOrDefault(id, 0L) / 1000.0});
        }
        JTable table = createDataTable(columns, rows);
        table.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseClicked(MouseEvent e) {
                int row = table.getSelectedRow();
                if (e.getClickCount() == 2 && row >= 0) {
                    String id = (String) table.getValueAt(row, 0);
                    showTrackAt(id, (Integer) table.getValueAt(row, 5) - 1);
                }
            }
        });
        JLabel top = new JLabel("<html>" + plural(ids.size(), "track") + (batchCoordinator.isEnabled() ? ", whole video (all clips)" : "")
            + ". Scale: " + TrackExport.describe(cal) + " (Tools &gt; Set scale and frame interval). "
            + "Hidden frames are left out of paths and speeds. Double-click a row to show the track.</html>");
        top.setForeground(TEXT_SECONDARY);
        JButton export = createAccentButton("Export CSV...", null);
        export.addActionListener(e -> {
            File file = chooseExportFile("Export track statistics", "_track_statistics.csv", "CSV table", "csv");
            if (file == null) {
                return;
            }
            try {
                Files.write(file.toPath(), toCsv(table).getBytes(StandardCharsets.UTF_8));
                setStatus("Track statistics saved to " + file.getName());
            } catch (IOException ex) {
                JOptionPane.showMessageDialog(frame, "Could not save " + file + ":\n" + ex.getMessage(),
                    "Export", JOptionPane.ERROR_MESSAGE);
            }
        });
        JButton copy = createStyledButton("Copy");
        copy.addActionListener(e -> {
            Toolkit.getDefaultToolkit().getSystemClipboard().setContents(
                new java.awt.datatransfer.StringSelection(toCsv(table).replace(',', '\t')), null);
            setStatus("Track statistics copied (paste into a spreadsheet)");
        });
        createTableDialog("Track statistics", top, table, copy, export).setVisible(true);
    }

    private void showQualityCheck() {
        if (imp == null) {
            setStatus("Open a video first");
            return;
        }
        AnalysisData data = collectAnalysisData();
        if (data == null) {
            return;
        }
        TrackMeasurements.Checks checks = new TrackMeasurements.Checks();
        checks.jumpFactor = parseDoubleSetting("qc.jump.factor", checks.jumpFactor);
        checks.minJumpPixels = parseDoubleSetting("qc.jump.min.px", checks.minJumpPixels);
        checks.closeDistancePixels = parseDoubleSetting("qc.touch.px", checks.closeDistancePixels);
        String[] columns = {"Track", "Frame", "Problem", "Details"};
        List<Object[]> rows = new ArrayList<>();
        JTable table = createDataTable(columns, rows);
        JLabel summary = new JLabel();
        summary.setForeground(TEXT_SECONDARY);
        JSpinner jump = new JSpinner(new SpinnerNumberModel(checks.jumpFactor, 2.0, 50.0, 0.5));
        JSpinner minJump = new JSpinner(new SpinnerNumberModel(checks.minJumpPixels, 1.0, 500.0, 1.0));
        JSpinner touch = new JSpinner(new SpinnerNumberModel(checks.closeDistancePixels, 0.0, 100.0, 0.5));
        for (JSpinner s : new JSpinner[]{jump, minJump, touch}) {
            styleSpinner(s);
        }
        Runnable run = () -> {
            checks.jumpFactor = (Double) jump.getValue();
            checks.minJumpPixels = (Double) minJump.getValue();
            checks.closeDistancePixels = (Double) touch.getValue();
            config.setProperty("qc.jump.factor", String.valueOf(checks.jumpFactor));
            config.setProperty("qc.jump.min.px", String.valueOf(checks.minJumpPixels));
            config.setProperty("qc.touch.px", String.valueOf(checks.closeDistancePixels));
            saveConfig();
            List<TrackMeasurements.Issue> issues = TrackMeasurements.check(data.tracks, data.hidden,
                imp.getWidth(), imp.getHeight(), scaleFactorX, scaleFactorY, checks);
            rows.clear();
            Set<String> flagged = new HashSet<>();
            for (TrackMeasurements.Issue issue : issues) {
                rows.add(new Object[]{issue.trackId, issue.frame + 1, issue.type.label, issue.detail});
                flagged.add(issue.trackId);
            }
            ((javax.swing.table.AbstractTableModel) table.getModel()).fireTableDataChanged();
            int total = data.sortedIds().size();
            summary.setText(issues.isEmpty()
                ? "No problems found in " + plural(total, "track") + "."
                : plural(issues.size(), "possible problem") + " in " + flagged.size() + " of "
                    + plural(total, "track") + ". Double-click one to show it.");
        };
        JPanel top = new JPanel();
        top.setLayout(new BoxLayout(top, BoxLayout.Y_AXIS));
        JPanel jumpRow = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 0));
        jumpRow.add(new JLabel("Jump: a step over"));
        jumpRow.add(jump);
        jumpRow.add(new JLabel("× the track's usual step and at least"));
        jumpRow.add(minJump);
        jumpRow.add(new JLabel("px."));
        JPanel touchRow = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 0));
        touchRow.add(new JLabel("Touch: two tracks closer than"));
        touchRow.add(touch);
        touchRow.add(new JLabel("px."));
        JButton again = createStyledButton("Check again");
        again.addActionListener(e -> run.run());
        touchRow.add(Box.createHorizontalStrut(12));
        touchRow.add(again);
        for (JComponent c : new JComponent[]{jumpRow, touchRow, summary}) {
            c.setAlignmentX(Component.LEFT_ALIGNMENT);
        }
        top.add(jumpRow);
        top.add(Box.createVerticalStrut(4));
        top.add(touchRow);
        top.add(Box.createVerticalStrut(6));
        top.add(summary);
        table.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseClicked(MouseEvent e) {
                int row = table.getSelectedRow();
                if (e.getClickCount() == 2 && row >= 0) {
                    showTrackAt((String) table.getValueAt(row, 0), (Integer) table.getValueAt(row, 1) - 1);
                }
            }
        });
        run.run();
        JDialog dialog = createTableDialog("Check tracks for problems", top, table);
        table.getColumnModel().getColumn(3).setPreferredWidth(420);
        dialog.setVisible(true);
    }

    private double parseDoubleSetting(String key, double fallback) {
        try {
            double v = Double.parseDouble(config.getProperty(key, String.valueOf(fallback)));
            return Double.isFinite(v) ? v : fallback;
        } catch (NumberFormatException e) {
            return fallback;
        }
    }

    private interface TrackWriter {
        void write(File file, AnalysisData data, List<String> ids) throws Exception;
    }

    private void exportTracks(String title, String suffix, String description, String extension, TrackWriter writer) {
        if (imp == null) {
            setStatus("Open a video first");
            return;
        }
        AnalysisData data = collectAnalysisData();
        if (data == null) {
            return;
        }
        List<String> ids = data.sortedIds();
        if (ids.isEmpty()) {
            JOptionPane.showMessageDialog(frame, "There are no tracks to export yet.", title,
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        File file = chooseExportFile(title, suffix, description, extension);
        if (file == null) {
            return;
        }
        try {
            writer.write(file, data, ids);
            events.emit(AnnotationEvents.Type.EXPORTED, "kind", extension, "path", file.getAbsolutePath(),
                "tracks", ids.size());
            setStatus(ids.size() + " tracks exported to " + file.getName());
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(frame, "Could not export to " + file + ":\n" + ex.getMessage(),
                title, JOptionPane.ERROR_MESSAGE);
        }
    }

    private TrackExport.VideoInfo exportVideoInfo() {
        int width = (int) Math.round(imp.getWidth() * scaleFactorX);
        int height = (int) Math.round(imp.getHeight() * scaleFactorY);
        return new TrackExport.VideoInfo(currentVideoPath, width, height, totalSlices);
    }

    private void exportTrackMateXml() {
        exportTracks("Export tracks for Fiji (TrackMate)", "_trackmate.xml", "TrackMate XML", "xml",
            (file, data, ids) -> TrackExport.writeTrackMate(file, ids, data.tracks, data.hidden, exportVideoInfo(),
                scaleFactorX, scaleFactorY, calibration, anchorTrackObjectRadius() * scaleFactorX));
    }

    private void exportNpz() {
        exportTracks("Export tracks as NumPy arrays", "_tracks.npz", "NumPy arrays (.npz)", "npz",
            (file, data, ids) -> TrackExport.writeNpz(file, ids, data.tracks, data.hidden, totalSlices,
                scaleFactorX, scaleFactorY, calibration, new File(currentVideoPath).getName()));
    }

    /** Saves what the video view shows (frame, tracks, overlays) as a PNG. */
    private void saveViewAsImage() {
        if (imp == null || imageLabel == null || imageLabel.getWidth() <= 0) {
            setStatus("Open a video first");
            return;
        }
        File file = chooseExportFile("Save view as image", "_frame" + currentSlice + ".png", "PNG image", "png");
        if (file == null) {
            return;
        }
        BufferedImage image = new BufferedImage(imageLabel.getWidth(), imageLabel.getHeight(), BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        imageLabel.paint(g);
        g.dispose();
        try {
            javax.imageio.ImageIO.write(image, "png", file);
            setStatus("Saved " + file.getName());
        } catch (IOException ex) {
            JOptionPane.showMessageDialog(frame, "Could not save " + file + ":\n" + ex.getMessage(),
                "Save view as image", JOptionPane.ERROR_MESSAGE);
        }
    }

    /**
     * Export tracks to JSON format.
     * 
     * All coordinates are always scaled to ORIGINAL resolution before saving.
     * This makes all export files interchangeable regardless of compression state.
     * On import, coordinates are automatically scaled to the current working resolution.
     * 
     * Edge cases handled:
     * - Empty tracks (skipped)
     * - Null values for maps/lists (treated as empty/default)
     * - Negative time values (treated as 0)
     * - Invalid occlusion segments (validated and skipped if invalid)
     */
    private void exportToJson(File outputFile, ExportContent content) throws Exception {
        JSONObject exportRoot = new JSONObject();
        
        // Snapshot current time once for consistent calculations across the export
        final long exportTimeMs = System.currentTimeMillis();
        
        // Max reasonable time: 30 days in milliseconds (prevents overflow issues)
        final long MAX_REASONABLE_TIME_MS = 30L * 24 * 60 * 60 * 1000;
        
        // Add metadata
        JSONObject metadata = new JSONObject();
        metadata.put("format_type", content == ExportContent.RICH ? "rich" : "trajectories_only");
        
        // Store source filename for import validation (only check that remains)
        if (imp != null && imp.getTitle() != null) {
            metadata.put("source_filename", imp.getTitle());
        }
        metadata.put("total_frames", Math.max(0, totalSlices));  // Ensure non-negative
        metadata.put("calibration", calibration.toJson());
        
        if (content == ExportContent.RICH) {
            // Add timing metadata for rich export
            // Persist session start time so it can be restored on import
            if (sessionStartTime > 0) {
                metadata.put("session_start_time", sessionStartTime);
                long totalSessionTimeMs = exportTimeMs - sessionStartTime;
                if (totalSessionTimeMs < 0) totalSessionTimeMs = 0;  // Handle clock skew edge case
                if (totalSessionTimeMs > MAX_REASONABLE_TIME_MS) totalSessionTimeMs = MAX_REASONABLE_TIME_MS;  // Cap to prevent overflow
                metadata.put("total_session_time_ms", totalSessionTimeMs);
                metadata.put("total_session_time_formatted", formatTime(totalSessionTimeMs));
            }
            
            long allTracksTimeMs = 0;
            int completedCount = 0;
            int validTrackCount = 0;
            for (Map.Entry<String, Map<Integer, Point>> entry : trackAnnotations.entrySet()) {
                String trackId = entry.getKey();
                Map<Integer, Point> frameMap = entry.getValue();
                
                // Skip empty tracks in the count
                if (frameMap == null || frameMap.isEmpty()) continue;
                validTrackCount++;
                
                long trackTimeMs = trackTotalTime.getOrDefault(trackId, 0L);
                if (trackTimeMs < 0) trackTimeMs = 0;  // Ensure non-negative
                
                Long startTime = trackStartTime.get(trackId);
                if (startTime != null && startTime > 0) {
                    long elapsed = exportTimeMs - startTime;
                    if (elapsed > 0) trackTimeMs += elapsed;
                }
                // Cap individual track time to prevent overflow when summing
                if (trackTimeMs > MAX_REASONABLE_TIME_MS) trackTimeMs = MAX_REASONABLE_TIME_MS;
                
                // Overflow-safe addition for allTracksTimeMs
                if (allTracksTimeMs <= Long.MAX_VALUE - trackTimeMs) {
                    allTracksTimeMs += trackTimeMs;
                } else {
                    allTracksTimeMs = Long.MAX_VALUE;  // Saturate on overflow
                }
                
                if (trackCompleted.getOrDefault(trackId, false)) {
                    completedCount++;
                }
            }
            metadata.put("total_tracks_time_ms", allTracksTimeMs);
            metadata.put("total_tracks_time_formatted", formatTime(allTracksTimeMs));
            metadata.put("total_tracks", validTrackCount);
            metadata.put("completed_tracks", completedCount);
        }
        
        exportRoot.put("metadata", metadata);
        
        // Build tracks array - scale all coordinates to original resolution
        JSONArray tracksArray = new JSONArray();
        
        for (Map.Entry<String, Map<Integer, Point>> trackEntry : trackAnnotations.entrySet()) {
            String trackId = trackEntry.getKey();
            Map<Integer, Point> frameMap = trackEntry.getValue();
            
            // Skip null or empty tracks
            if (trackId == null || trackId.isEmpty() || frameMap == null || frameMap.isEmpty()) continue;
            
            JSONObject trackObj = new JSONObject();
            trackObj.put("track_id", trackId);
            if (trackLabels.containsKey(trackId)) {
                trackObj.put("label", trackLabels.get(trackId));
            }
            if (trackNotes.containsKey(trackId)) {
                trackObj.put("note", trackNotes.get(trackId));
            }
            
            // Build annotations array - scale to original resolution
            JSONArray framesArray = new JSONArray();
            for (Map.Entry<Integer, Point> frameEntry : frameMap.entrySet()) {
                Integer frameNum = frameEntry.getKey();
                Point point = frameEntry.getValue();
                
                // Skip null entries
                if (frameNum == null || point == null) continue;
                
                // Scale to original resolution (ensure non-negative)
                int x = Math.max(0, (int) Math.round(point.x * scaleFactorX));
                int y = Math.max(0, (int) Math.round(point.y * scaleFactorY));
                
                JSONObject frameObj = new JSONObject();
                frameObj.put("frame", Math.max(0, frameNum));  // Ensure non-negative frame
                frameObj.put("x", x);
                frameObj.put("y", y);
                
                framesArray.put(frameObj);
            }
            
            // Skip track if no valid annotations
            if (framesArray.length() == 0) continue;
            
            trackObj.put("annotations", framesArray);
            
            // Rich content: add color, anchors, timing, trim info
            if (content == ExportContent.RICH) {
                Color c = getTrackColor(trackId);
                if (c == null) c = generateRandomColor();  // Fallback if null
                
                JSONObject colorObj = new JSONObject();
                colorObj.put("r", c.getRed());
                colorObj.put("g", c.getGreen());
                colorObj.put("b", c.getBlue());
                colorObj.put("a", c.getAlpha());
                trackObj.put("color", colorObj);
                
                // Export anchors - scaled to original resolution, with null checks
                List<Anchor> anchors = trackAnchors.get(trackId);
                if (anchors != null && !anchors.isEmpty()) {
                    JSONArray anchorsArray = new JSONArray();
                    for (Anchor anchor : anchors) {
                        if (anchor == null) continue;  // Skip null anchors
                        JSONObject anchorObj = new JSONObject();
                        anchorObj.put("frame", Math.max(0, anchor.frame));  // Ensure non-negative
                        anchorObj.put("x", Math.max(0, (int) Math.round(anchor.x * scaleFactorX)));
                        anchorObj.put("y", Math.max(0, (int) Math.round(anchor.y * scaleFactorY)));
                        anchorsArray.put(anchorObj);
                    }
                    if (anchorsArray.length() > 0) {
                        trackObj.put("anchors", anchorsArray);
                    }
                }
                
                // Export optimization state
                trackObj.put("optimized", trackOptimized.getOrDefault(trackId, false));
                trackObj.put("selected", trackSelected.getOrDefault(trackId, true));
                
                // Export time tracking data with validation
                boolean isCompleted = trackCompleted.getOrDefault(trackId, false);
                trackObj.put("completed", isCompleted);
                long totalTimeMs = trackTotalTime.getOrDefault(trackId, 0L);
                if (totalTimeMs < 0) totalTimeMs = 0;  // Ensure non-negative
                
                Long startTime = trackStartTime.get(trackId);
                if (startTime != null && startTime > 0) {
                    long elapsed = exportTimeMs - startTime;  // Use snapshotted time for consistency
                    if (elapsed > 0) totalTimeMs += elapsed;
                }
                // Cap to prevent unreasonably large values
                if (totalTimeMs > MAX_REASONABLE_TIME_MS) totalTimeMs = MAX_REASONABLE_TIME_MS;
                trackObj.put("time_ms", totalTimeMs);
                trackObj.put("time_formatted", formatTime(totalTimeMs));
                
                // Export trim data - scaled to original resolution with null checks
                int[] trimRange = trackTrimRange.get(trackId);
                if (trimRange != null && trimRange.length >= 2) {
                    JSONObject trimObj = new JSONObject();
                    trimObj.put("trimmed", true);
                    trimObj.put("trim_start_frame", Math.max(0, trimRange[0]));
                    trimObj.put("trim_end_frame", Math.max(0, trimRange[1]));
                    
                    Map<Integer, Point> untrimmedAnnotations = trackUntrimmedAnnotations.get(trackId);
                    if (untrimmedAnnotations != null && !untrimmedAnnotations.isEmpty()) {
                        JSONArray untrimmedArray = new JSONArray();
                        for (Map.Entry<Integer, Point> frameEntry : untrimmedAnnotations.entrySet()) {
                            Integer frameNum = frameEntry.getKey();
                            Point point = frameEntry.getValue();
                            if (frameNum == null || point == null) continue;
                            
                            JSONObject frameObj = new JSONObject();
                            frameObj.put("frame", Math.max(0, frameNum));
                            frameObj.put("x", Math.max(0, (int) Math.round(point.x * scaleFactorX)));
                            frameObj.put("y", Math.max(0, (int) Math.round(point.y * scaleFactorY)));
                            untrimmedArray.put(frameObj);
                        }
                        if (untrimmedArray.length() > 0) {
                            trimObj.put("original_annotations", untrimmedArray);
                            
                            int origMinFrame = Integer.MAX_VALUE;
                            int origMaxFrame = Integer.MIN_VALUE;
                            for (Integer frameNum : untrimmedAnnotations.keySet()) {
                                if (frameNum == null) continue;
                                origMinFrame = Math.min(origMinFrame, frameNum);
                                origMaxFrame = Math.max(origMaxFrame, frameNum);
                            }
                            if (origMinFrame != Integer.MAX_VALUE) {
                                trimObj.put("original_start_frame", origMinFrame);
                                trimObj.put("original_end_frame", origMaxFrame);
                            }
                        }
                    }
                    
                    // Export untrimmed anchors - scaled to original resolution with null checks
                    List<Anchor> untrimmedAnchors = trackUntrimmedAnchors.get(trackId);
                    if (untrimmedAnchors != null && !untrimmedAnchors.isEmpty()) {
                        JSONArray untrimmedAnchorsArray = new JSONArray();
                        for (Anchor anchor : untrimmedAnchors) {
                            if (anchor == null) continue;
                            JSONObject anchorObj = new JSONObject();
                            anchorObj.put("frame", Math.max(0, anchor.frame));
                            anchorObj.put("x", Math.max(0, (int) Math.round(anchor.x * scaleFactorX)));
                            anchorObj.put("y", Math.max(0, (int) Math.round(anchor.y * scaleFactorY)));
                            untrimmedAnchorsArray.put(anchorObj);
                        }
                        if (untrimmedAnchorsArray.length() > 0) {
                            trimObj.put("original_anchors", untrimmedAnchorsArray);
                        }
                    }
                    trackObj.put("trim_info", trimObj);
                } else {
                    JSONObject trimObj = new JSONObject();
                    trimObj.put("trimmed", false);
                    trackObj.put("trim_info", trimObj);
                }
                
                // Export occlusion segments (frames where object is NOT visible) with validation
                List<int[]> occlusionSegments = trackOcclusionSegments.get(trackId);
                if (occlusionSegments != null && !occlusionSegments.isEmpty()) {
                    JSONArray segmentsArray = new JSONArray();
                    for (int[] seg : occlusionSegments) {
                        // Validate segment structure and values
                        if (seg == null || seg.length < 2) continue;
                        int segStart = Math.max(0, seg[0]);
                        int segEnd = Math.max(0, seg[1]);
                        if (segEnd < segStart) continue;  // Skip invalid segments
                        
                        JSONObject segObj = new JSONObject();
                        segObj.put("start", segStart);
                        segObj.put("end", segEnd);
                        int type = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
                        segObj.put("type", occlusionTypeToJson(type));
                        segmentsArray.put(segObj);
                    }
                    if (segmentsArray.length() > 0) {
                        trackObj.put("occlusion_segments", segmentsArray);
                    }
                }
            }
            
            tracksArray.put(trackObj);
        }
        
        exportRoot.put("tracks", tracksArray);
        
        try (FileWriter fw = new FileWriter(outputFile, StandardCharsets.UTF_8)) {
            fw.write(exportRoot.toString(2));
        }
    }
    
    /**
     * Export tracks to CSV format.
     * 
     * All coordinates are always scaled to ORIGINAL resolution before saving.
     * This makes all export files interchangeable regardless of compression state.
     */
    private void exportToCsv(File outputFile, ExportContent content) throws Exception {
        try (PrintWriter pw = new PrintWriter(new BufferedWriter(new FileWriter(outputFile, StandardCharsets.UTF_8)))) {
            // Write metadata comment header (just source filename for validation)
            writeCsvMetadataHeader(pw, content);
            
            // Write header and data based on content type
            if (content == ExportContent.RICH) {
                writeRichCsvHeader(pw);
                writeRichCsvData(pw);
            } else {
                writeTrajectoriesCsvHeader(pw);
                writeTrajectoriesCsvData(pw);
            }
        }
    }
    
    /**
     * Writes a metadata comment header to CSV files.
     * Format: # RIPPLE_META: key1=value1; key2=value2; ...
     * For rich format, also writes track-level summary comments with time, trim, and occlusion data.
     */
    private void writeCsvMetadataHeader(PrintWriter pw, ExportContent content) {
        StringBuilder meta = new StringBuilder("# RIPPLE_META: ");
        meta.append("format_type=").append(content == ExportContent.RICH ? "rich" : "trajectories_only").append("; ");
        
        // Store source filename for validation (only check that remains)
        if (imp != null && imp.getTitle() != null) {
            meta.append("source_filename=").append(imp.getTitle().replace(";", "_")).append("; ");
        }
        
        meta.append("total_frames=").append(totalSlices).append("; ");
        meta.append("pixel_size=").append(calibration.pixelSize).append("; ");
        meta.append("space_unit=").append(calibration.spaceUnit).append("; ");
        meta.append("frame_interval=").append(calibration.frameInterval).append("; ");
        meta.append("time_unit=").append(calibration.timeUnit);
        pw.println(meta.toString());
        
        // For rich format, write track-level summary comments with data that shouldn't be repeated per-row
        if (content == ExportContent.RICH) {
            writeCsvTrackSummaries(pw);
        }
    }
    
    /**
     * Writes track-level summary comments for rich CSV format.
     * Format: # TRACK_SUMMARY: track_id=X; time_ms=Y; completed=Z; trim_start=A; trim_end=B; occlusion_segments=[[s1,e1],[s2,e2]]; ...
     * This avoids repeating track-level data on every row.
     */
    private void writeCsvTrackSummaries(PrintWriter pw) {
        // Snapshot current time once for consistent calculations
        final long exportTimeMs = System.currentTimeMillis();
        // Max reasonable time: 30 days in milliseconds
        final long MAX_REASONABLE_TIME_MS = 30L * 24 * 60 * 60 * 1000;
        
        for (Map.Entry<String, Map<Integer, Point>> trackEntry : trackAnnotations.entrySet()) {
            String trackId = trackEntry.getKey();
            Map<Integer, Point> frameMap = trackEntry.getValue();
            
            if (frameMap == null || frameMap.isEmpty()) continue;
            
            StringBuilder summary = new StringBuilder("# TRACK_SUMMARY: ");
            summary.append("track_id=").append(escapeCsvMetaValue(trackId)).append("; ");
            
            // Time tracking - compute current total including any active timer
            long timeMs = trackTotalTime.getOrDefault(trackId, 0L);
            if (timeMs < 0) timeMs = 0;  // Ensure non-negative
            Long startTime = trackStartTime.get(trackId);
            if (startTime != null && startTime > 0) {
                long elapsed = exportTimeMs - startTime;
                if (elapsed > 0) timeMs += elapsed;  // Only add positive elapsed time (handles clock skew)
            }
            // Cap to prevent unreasonably large values (consistent with JSON export)
            if (timeMs > MAX_REASONABLE_TIME_MS) timeMs = MAX_REASONABLE_TIME_MS;
            summary.append("time_ms=").append(timeMs).append("; ");
            summary.append("completed=").append(trackCompleted.getOrDefault(trackId, false)).append("; ");
            summary.append("optimized=").append(trackOptimized.getOrDefault(trackId, false)).append("; ");
            summary.append("selected=").append(trackSelected.getOrDefault(trackId, true)).append("; ");
            if (trackLabels.containsKey(trackId)) {
                summary.append("label=").append(java.net.URLEncoder.encode(trackLabels.get(trackId), StandardCharsets.UTF_8)).append("; ");
            }
            if (trackNotes.containsKey(trackId)) {
                summary.append("note=").append(java.net.URLEncoder.encode(trackNotes.get(trackId), StandardCharsets.UTF_8)).append("; ");
            }
            
            // Trim data
            int[] trimRange = trackTrimRange.get(trackId);
            if (trimRange != null && trimRange.length >= 2) {
                summary.append("trimmed=true; ");
                summary.append("trim_start_frame=").append(trimRange[0]).append("; ");
                summary.append("trim_end_frame=").append(trimRange[1]).append("; ");
                
                // Export original frame range from untrimmed data
                Map<Integer, Point> untrimmedAnnotations = trackUntrimmedAnnotations.get(trackId);
                if (untrimmedAnnotations != null && !untrimmedAnnotations.isEmpty()) {
                    int origMinFrame = Integer.MAX_VALUE;
                    int origMaxFrame = Integer.MIN_VALUE;
                    for (int frameNum : untrimmedAnnotations.keySet()) {
                        origMinFrame = Math.min(origMinFrame, frameNum);
                        origMaxFrame = Math.max(origMaxFrame, frameNum);
                    }
                    if (origMinFrame != Integer.MAX_VALUE) {
                        summary.append("original_start_frame=").append(origMinFrame).append("; ");
                        summary.append("original_end_frame=").append(origMaxFrame).append("; ");
                    }
                }
            } else {
                summary.append("trimmed=false; ");
            }
            
            // Occlusion segments - export as compact array notation with type
            List<int[]> occlusionSegments = trackOcclusionSegments.get(trackId);
            if (occlusionSegments != null && !occlusionSegments.isEmpty()) {
                StringBuilder segBuilder = new StringBuilder("[");
                for (int i = 0; i < occlusionSegments.size(); i++) {
                    int[] seg = occlusionSegments.get(i);
                    if (seg != null && seg.length >= 2) {
                        if (i > 0) segBuilder.append(",");
                        int type = seg.length >= 3 ? seg[2] : OCCLUSION_OUT_OF_PLANE;
                        segBuilder.append("[").append(seg[0]).append(",").append(seg[1]).append(",").append(type).append("]");
                    }
                }
                segBuilder.append("]");
                summary.append("occlusion_segments=").append(segBuilder.toString());
            } else {
                summary.append("occlusion_segments=[]");
            }
            
            pw.println(summary.toString());
        }
    }
    
    /**
     * Escape a value for use in CSV metadata comments.
     * Replaces semicolons and equals signs which are used as delimiters.
     */
    private String escapeCsvMetaValue(String value) {
        if (value == null) return "";
        return value.replace(";", "_").replace("=", "_");
    }
    
    private void writeRichCsvHeader(PrintWriter pw) {
        pw.println("track_id,frame,x,y,is_anchor,color_r,color_g,color_b,color_a,optimized,selected,completed,time_ms,occluded");
    }
    
    /**
     * Write rich CSV data with coordinates scaled to original resolution.
     * 
     * Edge cases handled:
     * - Null/empty tracks (skipped)
     * - Null points (skipped)
     * - Null colors (fallback to random)
     * - Negative time values (treated as 0)
     * - Invalid occlusion segments (validated)
     */
    private void writeRichCsvData(PrintWriter pw) {
        for (Map.Entry<String, Map<Integer, Point>> trackEntry : trackAnnotations.entrySet()) {
            String trackId = trackEntry.getKey();
            Map<Integer, Point> frameMap = trackEntry.getValue();
            
            // Skip null or empty entries
            if (trackId == null || trackId.isEmpty() || frameMap == null || frameMap.isEmpty()) continue;
            
            Color c = getTrackColor(trackId);
            if (c == null) c = generateRandomColor();  // Fallback for null color
            
            List<Anchor> anchors = trackAnchors.getOrDefault(trackId, new ArrayList<>());
            Set<Integer> anchorFrames = new HashSet<>();
            for (Anchor a : anchors) {
                if (a != null) anchorFrames.add(a.frame);
            }
            
            boolean optimized = trackOptimized.getOrDefault(trackId, false);
            boolean selected = trackSelected.getOrDefault(trackId, true);
            boolean completed = trackCompleted.getOrDefault(trackId, false);
            long timeMs = trackTotalTime.getOrDefault(trackId, 0L);
            if (timeMs < 0) timeMs = 0;  // Ensure non-negative
            
            Long startTime = trackStartTime.get(trackId);
            if (startTime != null && startTime > 0) {
                long elapsed = System.currentTimeMillis() - startTime;
                if (elapsed > 0) timeMs += elapsed;
            }
            
            // Get occlusion segments for this track (with null validation)
            List<int[]> occlusionSegments = trackOcclusionSegments.getOrDefault(trackId, new ArrayList<>());
            
            for (Map.Entry<Integer, Point> frameEntry : frameMap.entrySet()) {
                Integer frameNum = frameEntry.getKey();
                Point point = frameEntry.getValue();
                
                // Skip null entries
                if (frameNum == null || point == null) continue;
                
                // Scale to original resolution (ensure non-negative)
                int x = Math.max(0, (int) Math.round(point.x * scaleFactorX));
                int y = Math.max(0, (int) Math.round(point.y * scaleFactorY));
                int validFrameNum = Math.max(0, frameNum);
                
                // Check if this frame is in an occlusion segment (with validation)
                boolean occluded = false;
                for (int[] segment : occlusionSegments) {
                    if (segment != null && segment.length >= 2 && 
                        validFrameNum >= segment[0] && validFrameNum <= segment[1]) {
                        occluded = true;
                        break;
                    }
                }
                
                StringBuilder line = new StringBuilder();
                line.append(escapeCsv(trackId)).append(",");
                line.append(validFrameNum).append(",");
                line.append(x).append(",").append(y);
                line.append(",").append(anchorFrames.contains(frameNum));
                line.append(",").append(c.getRed());
                line.append(",").append(c.getGreen());
                line.append(",").append(c.getBlue());
                line.append(",").append(c.getAlpha());
                line.append(",").append(optimized);
                line.append(",").append(selected);
                line.append(",").append(completed);
                line.append(",").append(timeMs);
                line.append(",").append(occluded);
                
                pw.println(line.toString());
            }
        }
    }
    
    private void writeTrajectoriesCsvHeader(PrintWriter pw) {
        pw.println("track_id,frame,x,y");
    }
    
    /**
     * Write trajectory CSV data with coordinates scaled to original resolution.
     * 
     * Edge cases handled:
     * - Null/empty tracks (skipped)
     * - Null points (skipped)
     * - Negative coordinates (clamped to 0)
     */
    private void writeTrajectoriesCsvData(PrintWriter pw) {
        for (Map.Entry<String, Map<Integer, Point>> trackEntry : trackAnnotations.entrySet()) {
            String trackId = trackEntry.getKey();
            Map<Integer, Point> frameMap = trackEntry.getValue();
            
            // Skip null or empty entries
            if (trackId == null || trackId.isEmpty() || frameMap == null || frameMap.isEmpty()) continue;
            
            for (Map.Entry<Integer, Point> frameEntry : frameMap.entrySet()) {
                Integer frameNum = frameEntry.getKey();
                Point point = frameEntry.getValue();
                
                // Skip null entries
                if (frameNum == null || point == null) continue;
                
                // Scale to original resolution (ensure non-negative)
                int x = Math.max(0, (int) Math.round(point.x * scaleFactorX));
                int y = Math.max(0, (int) Math.round(point.y * scaleFactorY));
                int validFrameNum = Math.max(0, frameNum);
                
                StringBuilder line = new StringBuilder();
                line.append(escapeCsv(trackId)).append(",");
                line.append(validFrameNum).append(",");
                line.append(x).append(",").append(y);
                
                pw.println(line.toString());
            }
        }
    }
    
    private String escapeCsv(String value) {
        if (value == null) return "";
        // If value contains comma, quote, or newline, wrap in quotes and escape internal quotes
        if (value.contains(",") || value.contains("\"") || value.contains("\n") || value.contains("\r")) {
            return "\"" + value.replace("\"", "\"\"") + "\"";
        }
        return value;
    }

    /**
     * Import annotations from a file.
     * 
     * Simplified workflow:
     * 1. Check filename match (warns if annotation file was for a different video)
     * 2. Coordinates are automatically scaled from original resolution to current working resolution
     *    (all exported files contain coordinates in original resolution)
     * 
     * No resolution validation is needed because all coordinates are in original resolution
     * and are automatically scaled to match the current video's working resolution.
     */
    private void importAnnotations() {
        if (imp == null) {
            JOptionPane.showMessageDialog(frame, "Please open an image first.");
            return;
        }
        
        JFileChooser chooser = createStyledFileChooser();
        // Use last import annotations directory if available
        if (lastImportAnnotationsDirectory != null && lastImportAnnotationsDirectory.exists()) {
            chooser.setCurrentDirectory(lastImportAnnotationsDirectory);
        }
        chooser.setFileFilter(new FileNameExtensionFilter("Annotation Files (*.json, *.csv)", "json", "csv"));

        while (true) {
            if (chooser.showOpenDialog(frame) != JFileChooser.APPROVE_OPTION) return;
            
            File selectedFile = chooser.getSelectedFile();
            // Remember this directory for next import annotations operation
            if (selectedFile.getParentFile() != null && selectedFile.getParentFile().exists()) {
                lastImportAnnotationsDirectory = selectedFile.getParentFile();
                persistChooserDirectories();
            }
            String filename = selectedFile.getName().toLowerCase();
            if (selectedFile.getName().endsWith(Constants.BATCH_MANIFEST_SUFFIX)) {
                resumeBatchesFromManifest(selectedFile);
                return;
            }
            
            try {
                // Read file content for format detection and filename validation
                String content = new String(Files.readAllBytes(selectedFile.toPath()), StandardCharsets.UTF_8);
                content = content.trim();
                
                if (content.isEmpty()) {
                    JOptionPane.showMessageDialog(frame, "The file is empty.", "Import Error", JOptionPane.ERROR_MESSAGE);
                    continue; // Let user pick another file
                }
                
                // Check for filename mismatch
                String sourceFilename = extractSourceFilename(content, filename);
                if (sourceFilename != null && imp != null && imp.getTitle() != null) {
                    String currentFilename = imp.getTitle();
                    if (!filenamesMatch(sourceFilename, currentFilename)) {
                        int choice = JOptionPane.showOptionDialog(frame,
                            "Warning: Filename mismatch detected!\n\n" +
                            "The annotation file was created for:\n  \"" + sourceFilename + "\"\n\n" +
                            "But the currently open volume is:\n  \"" + currentFilename + "\"\n\n" +
                            "Do you still want to import these annotations?",
                            "Filename Mismatch",
                            JOptionPane.YES_NO_CANCEL_OPTION,
                            JOptionPane.WARNING_MESSAGE,
                            null,
                            new String[]{"Import Anyway", "Choose Different File", "Cancel"},
                            "Choose Different File");
                        
                        if (choice == 1) {
                            // User wants to choose a different file
                            continue;
                        } else if (choice != 0) {
                            // User cancelled or closed dialog
                            return;
                        }
                        // choice == 0: Import anyway, continue with import
                    }
                }
                
                // Clean up uninitialized tracks (tracks with no annotation points)
                // These are tracks that were created but never had points propagated
                List<String> uninitializedTracks = new ArrayList<>();
                for (Map.Entry<String, Map<Integer, Point>> entry : trackAnnotations.entrySet()) {
                    if (entry.getValue() == null || entry.getValue().isEmpty()) {
                        uninitializedTracks.add(entry.getKey());
                    }
                }
                for (String trackId : uninitializedTracks) {
                    trackAnnotations.remove(trackId);
                    trackColors.remove(trackId);
                    trackAnchors.remove(trackId);
                    trackOptimized.remove(trackId);
                    trackSelected.remove(trackId);
                    trackTotalTime.remove(trackId);
                    trackStartTime.remove(trackId);
                    trackCompleted.remove(trackId);
                    trackOcclusionSegments.remove(trackId);
                    trackLabels.remove(trackId);
                    trackNotes.remove(trackId);
                    trackUntrimmedAnnotations.remove(trackId);
                    trackUntrimmedAnchors.remove(trackId);
                    trackTrimRange.remove(trackId);
                }
                if (!uninitializedTracks.isEmpty()) {
                    System.out.println("Cleaned up " + uninitializedTracks.size() + " uninitialized track(s) before import");
                }
                
                // Check if there are existing tracks and ask user what to do
                boolean keepExistingTracks = false;
                int existingMaxTrackNum = 0;
                if (!trackAnnotations.isEmpty()) {
                    // Calculate highest existing track number for potential renumbering
                    for (String trackId : trackAnnotations.keySet()) {
                        try {
                            String numStr = trackId.replaceAll("[^0-9]", "");
                            if (!numStr.isEmpty()) {
                                existingMaxTrackNum = Math.max(existingMaxTrackNum, Integer.parseInt(numStr));
                            }
                        } catch (NumberFormatException ignored) {}
                    }
                    
                    int choice = JOptionPane.showOptionDialog(frame,
                        "You have " + trackAnnotations.size() + " existing track(s).\n\n" +
                        "What would you like to do with them?",
                        "Existing Tracks",
                        JOptionPane.YES_NO_CANCEL_OPTION,
                        JOptionPane.QUESTION_MESSAGE,
                        null,
                        new String[]{"Keep Existing", "Discard Existing", "Cancel"},
                        "Keep Existing");
                    
                    if (choice == 2 || choice == JOptionPane.CLOSED_OPTION) {
                        // User cancelled
                        return;
                    }
                    keepExistingTracks = (choice == 0);
                }
                
                // Perform the actual import (resolution validation happens inside these functions)
                if (filename.endsWith(".csv")) {
                    importFromCsvContent(content, keepExistingTracks, existingMaxTrackNum);
                } else {
                    char firstChar = content.charAt(0);
                    if (firstChar == '{' || firstChar == '[') {
                        importFromJson(content, keepExistingTracks, existingMaxTrackNum);
                    } else {
                        // Assume CSV
                        importFromCsvContent(content, keepExistingTracks, existingMaxTrackNum);
                    }
                }
                
                // In multi-seed mode, mark all imported tracks as optimized
                // (since they represent complete trajectories ready for use)
                if (isMultiSeedMode()) {
                    for (String trackId : trackAnnotations.keySet()) {
                        trackOptimized.put(trackId, true);
                    }
                }
                
                // Ensure first track is selected after import
                ensureFirstTrackSelected();
                
                loadSliceImage();
                refreshAnnotationList();
                if (batchCoordinator.isEnabled()) {
                    splitImportedTracksIntoClips();
                }
                JOptionPane.showMessageDialog(frame, "Annotations imported successfully.");
                markAnnotationsDirty();
            events.emit(AnnotationEvents.Type.ANNOTATIONS_IMPORTED, "tracks", trackAnnotations.size());
                return; // Success, exit the loop
                
            } catch (Exception ex) {
                ex.printStackTrace();
                JOptionPane.showMessageDialog(frame, "Failed to import annotations: " + ex.getMessage(), "Error", JOptionPane.ERROR_MESSAGE);
                // Let user try again with a different file
            }
        }
    }
    
    /**
     * Extracts the source filename from annotation file content.
     * Works for both JSON and CSV formats.
     */
    private String extractSourceFilename(String content, String annotationFilename) {
        try {
            if (content.startsWith("{")) {
                // JSON format with metadata
                JSONObject root = new JSONObject(content);
                if (root.has("metadata")) {
                    JSONObject metadata = root.getJSONObject("metadata");
                    if (metadata.has("source_filename")) {
                        return metadata.getString("source_filename");
                    }
                }
            } else if (content.startsWith("# RIPPLE_META:")) {
                // CSV with metadata header - parse inline
                String metaLine = content.split("\\r?\\n", 2)[0];
                metaLine = metaLine.substring("# RIPPLE_META:".length()).trim();
                for (String pair : metaLine.split(";")) {
                    pair = pair.trim();
                    if (pair.startsWith("source_filename=")) {
                        return pair.substring("source_filename=".length()).trim();
                    }
                }
            }
            // For CSV or JSON without metadata, try to infer from annotation filename
            // e.g., "video_annotations.json" -> "video"
            // This is a fallback heuristic
            String baseName = annotationFilename;
            if (baseName.toLowerCase().endsWith(".json") || baseName.toLowerCase().endsWith(".csv")) {
                baseName = baseName.substring(0, baseName.lastIndexOf('.'));
            }
            // Remove common suffixes
            String[] suffixesToRemove = {"_annotations", "_rich", "_trajectories", "_compressed", "_original_res", "_dual_res"};
            for (String suffix : suffixesToRemove) {
                if (baseName.toLowerCase().endsWith(suffix.toLowerCase())) {
                    baseName = baseName.substring(0, baseName.length() - suffix.length());
                }
            }
            // If the base name is not empty and different from original, return it as a hint
            if (!baseName.isEmpty() && !baseName.equals(annotationFilename)) {
                return baseName + " (inferred)";
            }
        } catch (Exception e) {
            // Ignore parsing errors
        }
        return null;
    }
    
    /**
     * Checks if two filenames match, ignoring extensions, paths, and common variations.
     */
    private boolean filenamesMatch(String filename1, String filename2) {
        if (filename1 == null || filename2 == null) return true; // Can't compare, assume match
        
        // Remove "(inferred)" suffix if present
        filename1 = filename1.replace(" (inferred)", "").trim();
        filename2 = filename2.replace(" (inferred)", "").trim();
        
        // Extract just the filename from paths (handle both / and \ separators)
        if (filename1.contains("/")) {
            filename1 = filename1.substring(filename1.lastIndexOf('/') + 1);
        }
        if (filename1.contains("\\")) {
            filename1 = filename1.substring(filename1.lastIndexOf('\\') + 1);
        }
        if (filename2.contains("/")) {
            filename2 = filename2.substring(filename2.lastIndexOf('/') + 1);
        }
        if (filename2.contains("\\")) {
            filename2 = filename2.substring(filename2.lastIndexOf('\\') + 1);
        }
        
        // Strip file extensions
        String base1 = filename1.contains(".") ? filename1.substring(0, filename1.lastIndexOf('.')) : filename1;
        String base2 = filename2.contains(".") ? filename2.substring(0, filename2.lastIndexOf('.')) : filename2;
        
        // Case-insensitive comparison
        return base1.equalsIgnoreCase(base2);
    }
    
    /**
     * Clamps a coordinate value to valid bounds [0, maxValue-1].
     * Used to ensure scaled coordinates don't exceed image dimensions.
     * 
     * @param coord The coordinate value to clamp
     * @param maxValue The exclusive upper bound (image width or height)
     * @return The clamped coordinate value
     */
    private int clampCoordinate(int coord, int maxValue) {
        return Math.max(0, Math.min(coord, maxValue - 1));
    }
    
    private void importFromCsv(File file) throws Exception {
        String content = new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
        importFromCsvContent(content, false, 0);
    }
    
    /**
     * Import tracks from CSV content.
     * 
     * All coordinates in the file are in ORIGINAL resolution.
     * If the current video is compressed (scaleFactorX/Y > 1), coordinates are
     * automatically scaled down to match the current working resolution.
     * No resolution validation needed - just scale and import.
     * 
     * Also parses TRACK_SUMMARY comments for time, trim, and occlusion data.
     * 
     * @param content The CSV content to import
     * @param keepExistingTracks If true, existing tracks are preserved and new tracks are renumbered
     * @param existingMaxTrackNum The highest track number among existing tracks (for renumbering)
     */
    private void importFromCsvContent(String content, boolean keepExistingTracks, int existingMaxTrackNum) throws Exception {
        // Clear existing data only if not keeping existing tracks
        if (!keepExistingTracks) {
            clearAllTrackData();
        };
        
        String[] lines = content.split("\\r?\\n");
        
        // First pass: parse TRACK_SUMMARY comments for track-level data
        Map<String, Map<String, String>> trackSummaries = new HashMap<>();
        for (String line : lines) {
            if (line.startsWith("# RIPPLE_META:") && (!keepExistingTracks || !calibration.hasSpace())) {
                Map<String, String> meta = parseCsvMetaLine(line.substring("# RIPPLE_META:".length()).trim());
                if (meta.containsKey("pixel_size")) {
                    try {
                        calibration = new Calibration(Double.parseDouble(meta.get("pixel_size")), meta.get("space_unit"),
                            Double.parseDouble(meta.getOrDefault("frame_interval", "1")), meta.get("time_unit"));
                    } catch (NumberFormatException ignored) {
                        // Keep the current scale.
                    }
                }
            }
            if (line.startsWith("# TRACK_SUMMARY:")) {
                Map<String, String> summary = parseCsvMetaLine(line.substring("# TRACK_SUMMARY:".length()).trim());
                String trackId = summary.get("track_id");
                if (trackId != null && !trackId.isEmpty()) {
                    trackSummaries.put(trackId, summary);
                }
            }
        }
        
        // Find the header line (skip all comment lines)
        int headerLine = 0;
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i].trim();
            if (!line.isEmpty() && !line.startsWith("#")) {
                headerLine = i;
                break;
            }
        }
        
        if (headerLine >= lines.length - 1) {
            throw new Exception("CSV file must have at least a header and one data row");
        }
        
        // Parse header to determine column indices
        String[] header = parseCsvLine(lines[headerLine]);
        Map<String, Integer> colIndex = new HashMap<>();
        for (int i = 0; i < header.length; i++) {
            colIndex.put(header[i].trim().toLowerCase(), i);
        }
        
        // Required columns
        Integer trackIdCol = colIndex.get("track_id");
        Integer frameCol = colIndex.get("frame");
        Integer xCol = colIndex.get("x");
        Integer yCol = colIndex.get("y");
        
        if (trackIdCol == null || frameCol == null || xCol == null || yCol == null) {
            throw new Exception("CSV must have columns: track_id, frame, x, y");
        }
        
        // Optional columns for rich format
        Integer isAnchorCol = colIndex.get("is_anchor");
        Integer colorRCol = colIndex.get("color_r");
        Integer colorGCol = colIndex.get("color_g");
        Integer colorBCol = colIndex.get("color_b");
        Integer colorACol = colIndex.get("color_a");
        Integer optimizedCol = colIndex.get("optimized");
        Integer selectedCol = colIndex.get("selected");
        Integer completedCol = colIndex.get("completed");
        Integer timeMsCol = colIndex.get("time_ms");
        Integer occludedCol = colIndex.get("occluded");
        
        boolean isRichFormat = colorRCol != null;
        boolean hasTrackSummaries = !trackSummaries.isEmpty();
        
        // Get working dimensions for coordinate clamping
        int workingWidth = (imp != null) ? imp.getWidth() : Integer.MAX_VALUE;
        int workingHeight = (imp != null) ? imp.getHeight() : Integer.MAX_VALUE;
        
        int maxTrackNum = keepExistingTracks ? existingMaxTrackNum : 0;
        Map<String, Boolean> trackPropertiesSet = new HashMap<>();
        
        // For reconstructing occlusion segments from per-row occluded flags (fallback)
        Map<String, List<Integer>> trackOccludedFrames = new HashMap<>();
        
        // Track ID mapping for renumbering imported tracks when keeping existing tracks
        Map<String, String> trackIdMap = new HashMap<>();
        int nextNewTrackNum = existingMaxTrackNum + 1;
        
        // Process data rows - start after header
        int dataStartLine = headerLine + 1;
        for (int lineNum = dataStartLine; lineNum < lines.length; lineNum++) {
            String line = lines[lineNum].trim();
            if (line.isEmpty() || line.startsWith("#")) continue; // Skip empty lines and comments
            
            String[] values = parseCsvLine(line);
            if (values.length < 4) {
                System.err.println("Skipping malformed line " + (lineNum + 1) + ": " + line);
                continue;
            }
            
            try {
                String originalTrackId = values[trackIdCol].trim();
                if (originalTrackId.isEmpty()) continue;
                
                // Map track ID for renumbering when keeping existing tracks
                String trackId;
                if (keepExistingTracks) {
                    if (!trackIdMap.containsKey(originalTrackId)) {
                        // Assign a new track ID that doesn't conflict with existing tracks
                        // Use "Track" + number (no underscore) to match the app's naming convention
                        trackId = "Track" + nextNewTrackNum;
                        trackIdMap.put(originalTrackId, trackId);
                        nextNewTrackNum++;
                    } else {
                        trackId = trackIdMap.get(originalTrackId);
                    }
                } else {
                    trackId = originalTrackId;
                }
                
                // Validate frame number
                int frameNum;
                try {
                    frameNum = Integer.parseInt(values[frameCol].trim());
                    if (frameNum < 0) {
                        System.err.println("Warning: Negative frame number " + frameNum + " at line " + (lineNum + 1) + ", treating as 0");
                        frameNum = 0;
                    }
                } catch (NumberFormatException e) {
                    System.err.println("Skipping line " + (lineNum + 1) + ": invalid frame number");
                    continue;
                }
                
                // Parse and validate coordinates
                int rawX, rawY;
                try {
                    rawX = Integer.parseInt(values[xCol].trim());
                    rawY = Integer.parseInt(values[yCol].trim());
                } catch (NumberFormatException e) {
                    System.err.println("Skipping line " + (lineNum + 1) + ": invalid coordinates");
                    continue;
                }
                
                // Scale from original resolution to current (divide by scale factor) and clamp
                int x = clampCoordinate((int) Math.round(rawX / scaleFactorX), workingWidth);
                int y = clampCoordinate((int) Math.round(rawY / scaleFactorY), workingHeight);
                
                // Initialize track if needed
                if (!trackAnnotations.containsKey(trackId)) {
                    trackAnnotations.put(trackId, new HashMap<>());
                    trackAnchors.put(trackId, new ArrayList<>());
                    trackPropertiesSet.put(trackId, false);
                    trackOccludedFrames.put(trackId, new ArrayList<>());
                    
                    try {
                        String numStr = trackId.replaceAll("[^0-9]", "");
                        if (!numStr.isEmpty()) {
                            maxTrackNum = Math.max(maxTrackNum, Integer.parseInt(numStr));
                        }
                    } catch (NumberFormatException ignored) {}
                }
                
                // Add annotation point
                trackAnnotations.get(trackId).put(frameNum, new Point(x, y));
                
                // Track occluded frames for fallback segment reconstruction
                if (occludedCol != null && values.length > occludedCol) {
                    boolean occluded = Boolean.parseBoolean(values[occludedCol].trim());
                    if (occluded) {
                        trackOccludedFrames.get(trackId).add(frameNum);
                    }
                }
                
                // Process rich format data from row (only once per track, as fallback)
                if (isRichFormat && !trackPropertiesSet.get(trackId)) {
                    // Color
                    if (colorRCol != null && colorACol != null && values.length > colorACol) {
                        try {
                            int r = clampColorValue(Integer.parseInt(values[colorRCol].trim()));
                            int g = clampColorValue(Integer.parseInt(values[colorGCol].trim()));
                            int b = clampColorValue(Integer.parseInt(values[colorBCol].trim()));
                            int a = clampColorValue(Integer.parseInt(values[colorACol].trim()));
                            trackColors.put(trackId, new Color(r, g, b, a));
                        } catch (NumberFormatException e) {
                            trackColors.put(trackId, generateRandomColor());
                        }
                    }
                    
                    // If we have TRACK_SUMMARY data, use it; otherwise fall back to row data
                    // Note: trackSummaries uses original track IDs from the file
                    if (hasTrackSummaries && trackSummaries.containsKey(originalTrackId)) {
                        Map<String, String> summary = trackSummaries.get(originalTrackId);
                        applyTrackSummaryData(trackId, summary);
                    } else {
                        // Fallback: use row-level data
                        if (optimizedCol != null && values.length > optimizedCol) {
                            trackOptimized.put(trackId, Boolean.parseBoolean(values[optimizedCol].trim()));
                        }
                        if (selectedCol != null && values.length > selectedCol) {
                            trackSelected.put(trackId, Boolean.parseBoolean(values[selectedCol].trim()));
                        }
                        if (completedCol != null && values.length > completedCol) {
                            trackCompleted.put(trackId, Boolean.parseBoolean(values[completedCol].trim()));
                        }
                        if (timeMsCol != null && values.length > timeMsCol) {
                            try {
                                trackTotalTime.put(trackId, Long.parseLong(values[timeMsCol].trim()));
                            } catch (NumberFormatException e) {
                                trackTotalTime.put(trackId, 0L);
                            }
                        }
                    }
                    trackStartTime.put(trackId, 0L);
                    
                    trackPropertiesSet.put(trackId, true);
                }
                
                // Handle anchors (x,y already scaled above)
                if (isAnchorCol != null && values.length > isAnchorCol) {
                    boolean isAnchor = Boolean.parseBoolean(values[isAnchorCol].trim());
                    if (isAnchor) {
                        List<Anchor> anchors = trackAnchors.get(trackId);
                        // Check if anchor already exists for this frame
                        boolean exists = false;
                        for (Anchor a : anchors) {
                            if (a.frame == frameNum) {
                                exists = true;
                                break;
                            }
                        }
                        if (!exists) {
                            anchors.add(new Anchor(frameNum, x, y));
                        }
                    }
                }
                
                // Assign default values if not set
                if (!trackColors.containsKey(trackId)) {
                    trackColors.put(trackId, generateRandomColor());
                }
                if (!trackOptimized.containsKey(trackId)) {
                    trackOptimized.put(trackId, false);
                }
                if (!trackSelected.containsKey(trackId)) {
                    trackSelected.put(trackId, true);
                }
                if (!trackCompleted.containsKey(trackId)) {
                    trackCompleted.put(trackId, false);
                }
                if (!trackTotalTime.containsKey(trackId)) {
                    trackTotalTime.put(trackId, 0L);
                }
                if (!trackStartTime.containsKey(trackId)) {
                    trackStartTime.put(trackId, 0L);
                }
                
            } catch (NumberFormatException e) {
                System.err.println("Skipping line " + (lineNum + 1) + " due to number format error: " + e.getMessage());
            }
        }
        
        // If no TRACK_SUMMARY data, reconstruct occlusion segments from per-row flags
        for (Map.Entry<String, List<Integer>> entry : trackOccludedFrames.entrySet()) {
            String trackId = entry.getKey();
            List<Integer> occludedFrames = entry.getValue();
            
            // Only process if we don't already have occlusion segments from TRACK_SUMMARY
            if (!trackOcclusionSegments.containsKey(trackId) && !occludedFrames.isEmpty()) {
                List<int[]> segments = reconstructOcclusionSegments(occludedFrames);
                if (!segments.isEmpty()) {
                    trackOcclusionSegments.put(trackId, segments);
                }
            }
        }
        
        trackCounter = maxTrackNum + 1;
    }
    
    /**
     * Clamps a color component value to valid range [0, 255].
     */
    private int clampColorValue(int value) {
        return Math.max(0, Math.min(255, value));
    }
    
    /**
     * Parse a metadata line in key=value; format.
     */
    private Map<String, String> parseCsvMetaLine(String line) {
        Map<String, String> result = new HashMap<>();
        String[] parts = line.split(";");
        for (String part : parts) {
            part = part.trim();
            int eqIdx = part.indexOf('=');
            if (eqIdx > 0) {
                String key = part.substring(0, eqIdx).trim();
                String value = part.substring(eqIdx + 1).trim();
                result.put(key, value);
            }
        }
        return result;
    }
    
    /**
     * Apply track-level data from TRACK_SUMMARY comment.
     */
    private void applyTrackSummaryData(String trackId, Map<String, String> summary) {
        String label = summary.get("label");
        if (label != null && !label.isEmpty()) {
            trackLabels.put(trackId, java.net.URLDecoder.decode(label, StandardCharsets.UTF_8));
        }
        String note = summary.get("note");
        if (note != null && !note.isEmpty()) {
            trackNotes.put(trackId, java.net.URLDecoder.decode(note, StandardCharsets.UTF_8));
        }
        // Time
        String timeMs = summary.get("time_ms");
        if (timeMs != null) {
            try {
                trackTotalTime.put(trackId, Long.parseLong(timeMs));
            } catch (NumberFormatException e) {
                trackTotalTime.put(trackId, 0L);
            }
        }
        
        // Completed
        String completed = summary.get("completed");
        if (completed != null) {
            trackCompleted.put(trackId, Boolean.parseBoolean(completed));
        }
        
        // Optimized
        String optimized = summary.get("optimized");
        if (optimized != null) {
            trackOptimized.put(trackId, Boolean.parseBoolean(optimized));
        }
        
        // Selected
        String selected = summary.get("selected");
        if (selected != null) {
            trackSelected.put(trackId, Boolean.parseBoolean(selected));
        }
        
        // Trim data
        String trimmed = summary.get("trimmed");
        if ("true".equalsIgnoreCase(trimmed)) {
            String trimStart = summary.get("trim_start_frame");
            String trimEnd = summary.get("trim_end_frame");
            if (trimStart != null && trimEnd != null) {
                try {
                    int start = Integer.parseInt(trimStart);
                    int end = Integer.parseInt(trimEnd);
                    trackTrimRange.put(trackId, new int[]{start, end});
                } catch (NumberFormatException ignored) {}
            }
        }
        
        // Occlusion segments
        String occlusionStr = summary.get("occlusion_segments");
        if (occlusionStr != null && !occlusionStr.equals("[]")) {
            List<int[]> segments = parseOcclusionSegmentsArray(occlusionStr);
            if (!segments.isEmpty()) {
                trackOcclusionSegments.put(trackId, segments);
            }
        }
    }
    
    /**
     * Parse occlusion segments from array notation like [[1,5,0],[10,15,1]] or legacy [[1,5],[10,15]].
     */
    private List<int[]> parseOcclusionSegmentsArray(String arrayStr) {
        List<int[]> segments = new ArrayList<>();
        // Remove outer brackets and split on "],["
        arrayStr = arrayStr.trim();
        if (arrayStr.startsWith("[")) arrayStr = arrayStr.substring(1);
        if (arrayStr.endsWith("]")) arrayStr = arrayStr.substring(0, arrayStr.length() - 1);
        
        if (arrayStr.isEmpty()) return segments;
        
        // Pattern to match [start,end] or [start,end,type] pairs
        java.util.regex.Pattern pattern = java.util.regex.Pattern.compile("\\[(\\d+),(\\d+)(?:,(\\d+))?\\]");
        java.util.regex.Matcher matcher = pattern.matcher(arrayStr);
        
        while (matcher.find()) {
            try {
                int start = Integer.parseInt(matcher.group(1));
                int end = Integer.parseInt(matcher.group(2));
                int type = matcher.group(3) != null ? Integer.parseInt(matcher.group(3)) : OCCLUSION_OUT_OF_PLANE;
                if (start <= end) {  // Validate segment
                    segments.add(new int[]{start, end, type});
                }
            } catch (NumberFormatException ignored) {}
        }
        
        return segments;
    }
    
    /**
     * Reconstruct occlusion segments from a list of individual occluded frame numbers.
     * Consecutive frames are merged into segments. Legacy data defaults to out-of-plane type.
     */
    private List<int[]> reconstructOcclusionSegments(List<Integer> occludedFrames) {
        List<int[]> segments = new ArrayList<>();
        if (occludedFrames.isEmpty()) return segments;
        
        // Sort frame numbers
        Collections.sort(occludedFrames);
        
        int segStart = occludedFrames.get(0);
        int segEnd = segStart;
        
        for (int i = 1; i < occludedFrames.size(); i++) {
            int frame = occludedFrames.get(i);
            if (frame == segEnd + 1) {
                // Consecutive, extend segment
                segEnd = frame;
            } else {
                // Gap found, save current segment and start new one
                segments.add(new int[]{segStart, segEnd, OCCLUSION_OUT_OF_PLANE});
                segStart = frame;
                segEnd = frame;
            }
        }
        
        // Add final segment
        segments.add(new int[]{segStart, segEnd, OCCLUSION_OUT_OF_PLANE});
        
        return segments;
    }
    
    private String[] parseCsvLine(String line) {
        List<String> values = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        boolean inQuotes = false;
        
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            
            if (inQuotes) {
                if (c == '"') {
                    // Check for escaped quote
                    if (i + 1 < line.length() && line.charAt(i + 1) == '"') {
                        current.append('"');
                        i++; // Skip next quote
                    } else {
                        inQuotes = false;
                    }
                } else {
                    current.append(c);
                }
            } else {
                if (c == '"') {
                    inQuotes = true;
                } else if (c == ',') {
                    values.add(current.toString());
                    current = new StringBuilder();
                } else {
                    current.append(c);
                }
            }
        }
        values.add(current.toString());
        
        return values.toArray(new String[0]);
    }
    
    private void clearAllTrackData() {
        // Pause all active track timers before clearing
        for (String trackId : trackStartTime.keySet()) {
            pauseTrackTimer(trackId);
        }
        
        trackAnnotations.clear();
        trackColors.clear();
        trackAnchors.clear();
        trackOptimized.clear();
        trackSelected.clear();
        trackTotalTime.clear();
        trackStartTime.clear();
        trackCompleted.clear();
        trackUntrimmedAnnotations.clear();
        trackUntrimmedAnchors.clear();
        trackTrimRange.clear();
        trackVisibleSegments.clear();
        trackLabels.clear();
        trackNotes.clear();  // Clear occlusion data
        selectedTrackId = null;
    }
    
    /**
     * Import tracks from JSON content.
     * 
     * All coordinates in the file are in ORIGINAL resolution.
     * If the current video is compressed (scaleFactorX/Y > 1), coordinates are
     * automatically scaled down to match the current working resolution.
     * No resolution validation needed - just scale and import.
     * 
     * Edge cases handled:
     * - Empty tracks (skipped with warning)
     * - Missing annotations (skipped with warning)
     * - Invalid color values (clamped to [0,255])
     * - Negative frame numbers (treated as 0 with warning)
     * - Invalid coordinates (clamped to image bounds)
     * - Invalid occlusion segments (skipped)
     * 
     * @param content The JSON content to import
     * @param keepExistingTracks If true, existing tracks are preserved and new tracks are renumbered
     * @param existingMaxTrackNum The highest track number among existing tracks (for renumbering)
     */
    private void importFromJson(String content, boolean keepExistingTracks, int existingMaxTrackNum) throws Exception {
        if (content == null || content.trim().isEmpty()) {
            throw new Exception("Empty JSON content");
        }
        
        JSONArray tracksArray;
        long importedSessionStartTime = 0;  // Will be restored from metadata if available
        
        try {
            if (content.trim().startsWith("{")) {
                // New format with metadata
                JSONObject root = new JSONObject(content);
                if (!root.has("tracks")) {
                    throw new Exception("JSON object missing 'tracks' array");
                }
                tracksArray = root.getJSONArray("tracks");
                
                // Restore session start time from metadata if available
                if (root.has("metadata")) {
                    JSONObject metadata = root.getJSONObject("metadata");
                    if (metadata.optJSONObject("calibration") != null
                            && (!keepExistingTracks || !calibration.hasSpace())) {
                        calibration = Calibration.fromJson(metadata.optJSONObject("calibration"));
                    }
                    if (metadata.has("session_start_time")) {
                        importedSessionStartTime = metadata.optLong("session_start_time", 0L);
                        // Validate: session start time should be in the past and reasonable
                        long now = System.currentTimeMillis();
                        if (importedSessionStartTime > now) {
                            System.err.println("Warning: session_start_time is in the future, ignoring");
                            importedSessionStartTime = 0;
                        } else if (importedSessionStartTime > 0 && (now - importedSessionStartTime) > 365L * 24 * 60 * 60 * 1000) {
                            System.err.println("Warning: session_start_time is more than 1 year old, using current time");
                            importedSessionStartTime = 0;
                        }
                    }
                }
            } else if (content.trim().startsWith("[")) {
                // Old format - just an array
                tracksArray = new JSONArray(content);
            } else {
                throw new Exception("Invalid JSON format: expected object or array");
            }
        } catch (org.json.JSONException e) {
            throw new Exception("Invalid JSON syntax: " + e.getMessage());
        }
        
        if (tracksArray.length() == 0) {
            throw new Exception("No tracks found in JSON file");
        }
        
        // Clear existing data only if not keeping existing tracks
        if (!keepExistingTracks) {
            clearAllTrackData();
        }
        
        // Get working dimensions for coordinate clamping
        int workingWidth = (imp != null) ? imp.getWidth() : Integer.MAX_VALUE;
        int workingHeight = (imp != null) ? imp.getHeight() : Integer.MAX_VALUE;
        
        int maxTrackNum = keepExistingTracks ? existingMaxTrackNum : 0;
        int importedCount = 0;
        int skippedCount = 0;
        
        // Track renumbering counter for when keeping existing tracks
        int nextNewTrackNum = existingMaxTrackNum + 1;
        
        for (int i = 0; i < tracksArray.length(); i++) {
            try {
                JSONObject trackObj = tracksArray.getJSONObject(i);
                String originalTrackId = trackObj.optString("track_id", "");
                
                // Generate track ID if missing or empty
                if (originalTrackId == null || originalTrackId.trim().isEmpty()) {
                    originalTrackId = "Track" + (i + 1);
                    System.err.println("Warning: Track at index " + i + " has no track_id, assigned: " + originalTrackId);
                }
                
                // Renumber track if keeping existing tracks
                // Use "Track" + number (no underscore) to match the app's naming convention
                String trackId;
                if (keepExistingTracks) {
                    trackId = "Track" + nextNewTrackNum;
                    nextNewTrackNum++;
                } else {
                    trackId = originalTrackId;
                }
                
                String importedLabel = trackObj.optString("label", "").trim();
                if (!importedLabel.isEmpty()) {
                    trackLabels.put(trackId, importedLabel);
                }
                String importedNote = trackObj.optString("note", "").trim();
                if (!importedNote.isEmpty()) {
                    trackNotes.put(trackId, importedNote);
                }

                // Import color (rich format only, or use default)
                if (trackObj.has("color")) {
                    try {
                        JSONObject colorObj = trackObj.getJSONObject("color");
                        int r = clampColorValue(colorObj.optInt("r", 255));
                        int g = clampColorValue(colorObj.optInt("g", 255));
                        int b = clampColorValue(colorObj.optInt("b", 0));
                        int a = clampColorValue(colorObj.optInt("a", 255));
                        trackColors.put(trackId, new Color(r, g, b, a));
                    } catch (Exception e) {
                        System.err.println("Warning: Invalid color for track " + trackId + ", using random color");
                        trackColors.put(trackId, generateRandomColor());
                    }
                } else {
                    trackColors.put(trackId, generateRandomColor());
                }
                
                // Initialize anchors list
                trackAnchors.put(trackId, new ArrayList<>());
                
                // Import anchors (rich format only) - scale from original to current resolution
                if (trackObj.has("anchors")) {
                    try {
                        JSONArray anchorsArray = trackObj.getJSONArray("anchors");
                        List<Anchor> anchors = trackAnchors.get(trackId);
                        for (int j = 0; j < anchorsArray.length(); j++) {
                            try {
                                JSONObject anchorObj = anchorsArray.getJSONObject(j);
                                int frame = anchorObj.optInt("frame", 0);
                                if (frame < 0) {
                                    System.err.println("Warning: Negative anchor frame " + frame + " in track " + trackId + ", treating as 0");
                                    frame = 0;
                                }
                                // Scale from original resolution to current (divide by scale factor)
                                int x = clampCoordinate((int) Math.round(anchorObj.optInt("x", 0) / scaleFactorX), workingWidth);
                                int y = clampCoordinate((int) Math.round(anchorObj.optInt("y", 0) / scaleFactorY), workingHeight);
                                anchors.add(new Anchor(frame, x, y));
                            } catch (Exception e) {
                                System.err.println("Warning: Skipping invalid anchor at index " + j + " in track " + trackId);
                            }
                        }
                    } catch (Exception e) {
                        System.err.println("Warning: Could not parse anchors for track " + trackId);
                    }
                }
                
                // Import optimization state
                trackOptimized.put(trackId, trackObj.optBoolean("optimized", false));
                trackSelected.put(trackId, trackObj.optBoolean("selected", true));
                
                // Import time tracking data - validate non-negative and reasonable range
                // Max reasonable time: 30 days in milliseconds (prevents overflow issues)
                final long MAX_REASONABLE_TIME_MS = 30L * 24 * 60 * 60 * 1000;
                long timeMs = trackObj.optLong("time_ms", 0L);
                if (timeMs < 0) {
                    System.err.println("Warning: Negative time_ms for track " + trackId + ", treating as 0");
                    timeMs = 0L;
                } else if (timeMs > MAX_REASONABLE_TIME_MS) {
                    System.err.println("Warning: Unreasonably large time_ms (" + timeMs + ") for track " + trackId + ", capping to 30 days");
                    timeMs = MAX_REASONABLE_TIME_MS;
                }
                trackTotalTime.put(trackId, timeMs);
                trackStartTime.put(trackId, 0L);
                trackCompleted.put(trackId, trackObj.optBoolean("completed", false));
                
                // Import trim data
                if (trackObj.has("trim_info")) {
                    try {
                        JSONObject trimInfo = trackObj.getJSONObject("trim_info");
                        boolean wasTrimmed = trimInfo.optBoolean("trimmed", false);
                        
                        if (wasTrimmed) {
                            int trimStart = trimInfo.optInt("trim_start_frame", 0);
                            int trimEnd = trimInfo.optInt("trim_end_frame", 0);
                            
                            // Validate trim range
                            if (trimStart < 0) trimStart = 0;
                            if (trimEnd < trimStart) {
                                System.err.println("Warning: Invalid trim range for track " + trackId + ", ignoring");
                            } else {
                                trackTrimRange.put(trackId, new int[]{trimStart, trimEnd});
                            }
                            
                            if (trimInfo.has("original_annotations")) {
                                JSONArray origArray = trimInfo.getJSONArray("original_annotations");
                                Map<Integer, Point> untrimmedMap = new HashMap<>();
                                
                                for (int k = 0; k < origArray.length(); k++) {
                                    try {
                                        JSONObject frameObj = origArray.getJSONObject(k);
                                        int origFrame = frameObj.optInt("frame", 0);
                                        if (origFrame < 0) origFrame = 0;
                                        // Scale from original resolution to current
                                        int origX = clampCoordinate((int) Math.round(frameObj.optInt("x", 0) / scaleFactorX), workingWidth);
                                        int origY = clampCoordinate((int) Math.round(frameObj.optInt("y", 0) / scaleFactorY), workingHeight);
                                        untrimmedMap.put(origFrame, new Point(origX, origY));
                                    } catch (Exception e) {
                                        System.err.println("Warning: Skipping invalid original annotation at index " + k + " in track " + trackId);
                                    }
                                }
                                
                                if (!untrimmedMap.isEmpty()) {
                                    trackUntrimmedAnnotations.put(trackId, untrimmedMap);
                                }
                            }
                            
                            // Import untrimmed anchors
                            if (trimInfo.has("original_anchors")) {
                                JSONArray origAnchorsArray = trimInfo.getJSONArray("original_anchors");
                                List<Anchor> untrimmedAnchors = new ArrayList<>();
                                
                                for (int k = 0; k < origAnchorsArray.length(); k++) {
                                    try {
                                        JSONObject anchorObj = origAnchorsArray.getJSONObject(k);
                                        int anchorFrame = anchorObj.optInt("frame", 0);
                                        if (anchorFrame < 0) anchorFrame = 0;
                                        // Scale from original resolution to current
                                        int anchorX = clampCoordinate((int) Math.round(anchorObj.optInt("x", 0) / scaleFactorX), workingWidth);
                                        int anchorY = clampCoordinate((int) Math.round(anchorObj.optInt("y", 0) / scaleFactorY), workingHeight);
                                        untrimmedAnchors.add(new Anchor(anchorFrame, anchorX, anchorY));
                                    } catch (Exception e) {
                                        System.err.println("Warning: Skipping invalid original anchor at index " + k + " in track " + trackId);
                                    }
                                }
                                
                                if (!untrimmedAnchors.isEmpty()) {
                                    trackUntrimmedAnchors.put(trackId, untrimmedAnchors);
                                }
                            }
                        }
                    } catch (Exception e) {
                        System.err.println("Warning: Could not parse trim_info for track " + trackId);
                    }
                }
                
                // Import occlusion segments (frames where object is NOT visible)
                // Also handle legacy "visible_segments" for backward compatibility
                if (trackObj.has("occlusion_segments")) {
                    try {
                        JSONArray segmentsArray = trackObj.getJSONArray("occlusion_segments");
                        List<int[]> segments = new ArrayList<>();
                        for (int j = 0; j < segmentsArray.length(); j++) {
                            try {
                                JSONObject segObj = segmentsArray.getJSONObject(j);
                                int segStart = segObj.optInt("start", 0);
                                int segEnd = segObj.optInt("end", 0);
                                // Read type with backward compatibility (missing/unknown -> out_of_plane)
                                String typeStr = segObj.optString("type", "out_of_plane");
                                int type = occlusionTypeFromJson(typeStr);
                                
                                // Validate segment
                                if (segStart < 0) segStart = 0;
                                if (segEnd >= segStart) {  // Valid segment
                                    segments.add(new int[]{segStart, segEnd, type});
                                } else {
                                    System.err.println("Warning: Invalid occlusion segment [" + segStart + "," + segEnd + "] in track " + trackId + ", skipping");
                                }
                            } catch (Exception e) {
                                System.err.println("Warning: Skipping invalid occlusion segment at index " + j + " in track " + trackId);
                            }
                        }
                        if (!segments.isEmpty()) {
                            trackOcclusionSegments.put(trackId, segments);
                        }
                    } catch (Exception e) {
                        System.err.println("Warning: Could not parse occlusion_segments for track " + trackId);
                    }
                } else if (trackObj.has("visible_segments")) {
                    // Legacy format: visible_segments meant frames where object IS visible
                    // We need to invert this to get occlusion segments
                    // For simplicity, just import as-is and let user re-edit if needed
                    // (This maintains backward compatibility with old exports)
                    System.out.println("Note: Track " + trackId + " has legacy visible_segments format. " +
                        "Occlusion data not imported - please re-mark occlusions if needed.");
                }
                
                // Track number for counter
                try {
                    String numStr = trackId.replaceAll("[^0-9]", "");
                    if (!numStr.isEmpty()) {
                        maxTrackNum = Math.max(maxTrackNum, Integer.parseInt(numStr));
                    }
                } catch (NumberFormatException ignored) {}
                
                // Import annotations - scale from original resolution to current
                if (!trackObj.has("annotations")) {
                    System.err.println("Warning: Track " + trackId + " has no annotations, skipping");
                    skippedCount++;
                    continue;
                }
                
                JSONArray framesArray = trackObj.getJSONArray("annotations");
                if (framesArray.length() == 0) {
                    System.err.println("Warning: Track " + trackId + " has empty annotations array, skipping");
                    skippedCount++;
                    continue;
                }
                
                Map<Integer, Point> frameMap = new HashMap<>();
                
                for (int j = 0; j < framesArray.length(); j++) {
                    try {
                        JSONObject frameObj = framesArray.getJSONObject(j);
                        int frame = frameObj.optInt("frame", 0);
                        
                        // Validate frame number
                        if (frame < 0) {
                            System.err.println("Warning: Negative frame number " + frame + " in track " + trackId + ", treating as 0");
                            frame = 0;
                        }
                        
                        // Scale from original resolution to current (divide by scale factor)
                        int x = clampCoordinate((int) Math.round(frameObj.optInt("x", 0) / scaleFactorX), workingWidth);
                        int y = clampCoordinate((int) Math.round(frameObj.optInt("y", 0) / scaleFactorY), workingHeight);
                        frameMap.put(frame, new Point(x, y));
                    } catch (Exception e) {
                        System.err.println("Warning: Skipping invalid annotation at index " + j + " in track " + trackId);
                    }
                }
                
                if (frameMap.isEmpty()) {
                    System.err.println("Warning: Track " + trackId + " has no valid annotations after parsing, skipping");
                    skippedCount++;
                    continue;
                }
                
                trackAnnotations.put(trackId, frameMap);
                importedCount++;
                
            } catch (Exception e) {
                System.err.println("Warning: Error processing track at index " + i + ": " + e.getMessage());
                skippedCount++;
            }
        }
        
        if (importedCount == 0) {
            throw new Exception("No valid tracks could be imported (all " + skippedCount + " tracks had errors)");
        }
        
        trackCounter = maxTrackNum + 1;
        
        // Restore session start time from import, or start fresh session
        // If we have a valid imported session start time, use it to preserve session duration
        // Otherwise, mark the import time as the start of a new session
        if (importedSessionStartTime > 0) {
            sessionStartTime = importedSessionStartTime;
            System.out.println("Restored session start time from import");
        } else if (sessionStartTime == 0 && importedCount > 0) {
            sessionStartTime = System.currentTimeMillis();
        }
        
        if (skippedCount > 0) {
            System.out.println("Import complete: " + importedCount + " tracks imported, " + skippedCount + " skipped due to errors");
        }
    }

    private void adjustBrightness() {
        if (imp == null) {
            JOptionPane.showMessageDialog(frame, "Please open an image first.");
            return;
        }

        if (viewMin == null || viewMax == null) {
            double[] win = computePercentileWindow(imp.getProcessor(), 0.005, 0.995, 4);
            viewMin = win[0];
            viewMax = win[1];
            loadSliceImage();
        }

        final JDialog dlg = new JDialog(frame, "Brightness / Contrast (display only)", false);
        dlg.setLayout(new BorderLayout());

        ImageProcessor ip = imp.getProcessor();
        double dataMin = ip.getMin();
        double dataMax = ip.getMax();
        if (!(dataMax > dataMin)) {
            dataMin = 0;
            dataMax = 65535;
        }
        final double rangeMin = dataMin;
        final double rangeMax = dataMax;

        JPanel fields = new JPanel(new GridLayout(2, 3, 8, 8));
        
        JSlider minSlider = new JSlider(0, 1000);
        minSlider.setValue((int)(1000 * (viewMin - rangeMin) / (rangeMax - rangeMin)));
        JTextField minField = new JTextField(String.format("%.1f", viewMin), 8);
        
        JSlider maxSlider = new JSlider(0, 1000);
        maxSlider.setValue((int)(1000 * (viewMax - rangeMin) / (rangeMax - rangeMin)));
        JTextField maxField = new JTextField(String.format("%.1f", viewMax), 8);
        
        fields.add(new JLabel("Black (min):"));
        fields.add(minSlider);
        fields.add(minField);
        fields.add(new JLabel("White (max):"));
        fields.add(maxSlider);
        fields.add(maxField);

        JPanel buttons = new JPanel(new FlowLayout(FlowLayout.RIGHT));
        JButton autoBtn  = new JButton("Auto");
        JButton resetBtn = new JButton("Reset");
        JButton closeBtn = new JButton("Close");
        buttons.add(autoBtn);
        buttons.add(resetBtn);
        buttons.add(closeBtn);

        ChangeListener sliderListener = e -> {
            if (e.getSource() == minSlider) {
                double newMin = rangeMin + (rangeMax - rangeMin) * minSlider.getValue() / 1000.0;
                viewMin = newMin;
                minField.setText(String.format("%.1f", newMin));
            } else if (e.getSource() == maxSlider) {
                double newMax = rangeMin + (rangeMax - rangeMin) * maxSlider.getValue() / 1000.0;
                viewMax = newMax;
                maxField.setText(String.format("%.1f", newMax));
            }
            if (viewMax > viewMin) {
                loadSliceImage();
            }
        };

        minSlider.addChangeListener(sliderListener);
        maxSlider.addChangeListener(sliderListener);
        // Log the display range once the annotator stops adjusting it (every path moves a slider).
        Timer displayLog = new Timer(500, ev -> {
            if (viewMin != null && viewMax != null) {
                events.emit(AnnotationEvents.Type.DISPLAY_CHANGED, "min", viewMin, "max", viewMax);
            }
        });
        displayLog.setRepeats(false);
        minSlider.addChangeListener(ev -> displayLog.restart());
        maxSlider.addChangeListener(ev -> displayLog.restart());

        ActionListener fieldListener = e -> {
            try {
                double newMin = Double.parseDouble(minField.getText());
                double newMax = Double.parseDouble(maxField.getText());
                if (newMax > newMin) {
                    viewMin = newMin;
                    viewMax = newMax;
                    minSlider.setValue((int)(1000 * (newMin - rangeMin) / (rangeMax - rangeMin)));
                    maxSlider.setValue((int)(1000 * (newMax - rangeMin) / (rangeMax - rangeMin)));
                    loadSliceImage();
                }
            } catch (NumberFormatException ex) {
            }
        };

        minField.addActionListener(fieldListener);
        maxField.addActionListener(fieldListener);

        autoBtn.addActionListener(e -> {
            double[] win = computePercentileWindow(imp.getProcessor(), 0.005, 0.995, 4);
            viewMin = win[0];
            viewMax = win[1];
            minSlider.setValue((int)(1000 * (viewMin - rangeMin) / (rangeMax - rangeMin)));
            maxSlider.setValue((int)(1000 * (viewMax - rangeMin) / (rangeMax - rangeMin)));
            minField.setText(String.format("%.1f", viewMin));
            maxField.setText(String.format("%.1f", viewMax));
            loadSliceImage();
        });

        resetBtn.addActionListener(e -> {
            ImageProcessor ip2 = imp.getProcessor();
            double min = ip2.getMin();
            double max = ip2.getMax();
            if (!(max > min) || (max - min > 1e7)) {
                double[] win = computePercentileWindow(ip2, 0.005, 0.995, 4);
                min = win[0]; max = win[1];
            }
            viewMin = min; viewMax = max;
            minSlider.setValue((int)(1000 * (viewMin - rangeMin) / (rangeMax - rangeMin)));
            maxSlider.setValue((int)(1000 * (viewMax - rangeMin) / (rangeMax - rangeMin)));
            minField.setText(String.format("%.1f", viewMin));
            maxField.setText(String.format("%.1f", viewMax));
            loadSliceImage();
        });

        closeBtn.addActionListener(e -> dlg.dispose());

        dlg.add(fields, BorderLayout.CENTER);
        dlg.add(buttons, BorderLayout.SOUTH);
        
        // Apply dark theme styling
        styleDialog(dlg);
        
        dlg.pack();
        dlg.setLocationRelativeTo(frame);
        dlg.setVisible(true);
    }

    private static double[] computePercentileWindow(ImageProcessor ip, double low, double high, int step) {
        int w = ip.getWidth(), h = ip.getHeight();
        java.util.ArrayList<Float> vals = new java.util.ArrayList<>();
        for (int y = 0; y < h; y += Math.max(1, step)) {
            for (int x = 0; x < w; x += Math.max(1, step)) {
                vals.add(ip.getf(x, y));
            }
        }
        if (vals.isEmpty()) return new double[]{0, 1};
        Collections.sort(vals);
        int n = vals.size();
        int iLo = Math.max(0, Math.min(n - 1, (int)Math.floor(low  * (n - 1))));
        int iHi = Math.max(0, Math.min(n - 1, (int)Math.floor(high * (n - 1))));
        double vLo = vals.get(iLo);
        double vHi = Math.max(vLo + 1e-6, vals.get(iHi));
        return new double[]{vLo, vHi};
    }
    
    
    
    

    
    
    
    
    
    
    
    
    // =============================================
    // Modern Toolbar UI Components
    // =============================================
    
    /**
     * Creates a compact toolbar button with icon and hover effects.
     */
    private JButton createToolbarButton(String text, String iconType, String tooltip) {
        JButton button = new JButton(text) {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                
                if (getModel().isPressed()) {
                    g2d.setColor(new Color(25, 25, 28));
                } else if (getModel().isRollover()) {
                    g2d.setColor(SURFACE_HOVER);
                } else {
                    g2d.setColor(getBackground());
                }
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 6, 6);
                g2d.dispose();
                
                super.paintComponent(g);
            }
        };
        button.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        button.setForeground(TEXT_PRIMARY);
        button.setBackground(new Color(45, 45, 50));
        button.setBorder(BorderFactory.createEmptyBorder(5, 10, 5, 10));
        button.setFocusPainted(false);
        button.setContentAreaFilled(false);
        button.setOpaque(false);
        button.setCursor(new Cursor(Cursor.HAND_CURSOR));
        button.setToolTipText(tooltip);
        
        // Fixed sizes based on content to prevent layout shifts
        // Account for icon width (18px) when iconType is present
        int iconWidth = (iconType != null) ? 18 : 0;
        int textWidth = text.length() * 9;  // ~9px per character for comfortable fit
        int padding = 24;  // Left + right padding
        int width = Math.max(40, textWidth + iconWidth + padding);
        
        Dimension fixedSize = new Dimension(width, 28);
        button.setMinimumSize(fixedSize);
        button.setPreferredSize(fixedSize);
        button.setMaximumSize(fixedSize);
        
        if (iconType != null) {
            ImageIcon icon = createProgrammaticIcon(iconType, 14, 14);
            if (icon != null) {
                button.setIcon(icon);
                button.setHorizontalTextPosition(SwingConstants.RIGHT);
                button.setIconTextGap(4);
            }
        }
        
        return button;
    }
    
    /**
     * Creates a grouped panel for toolbar sections with a subtle label.
     */
    private JPanel createToolbarGroup(String label) {
        JPanel group = new JPanel() {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                // Subtle rounded background
                g2d.setColor(new Color(40, 40, 45, 120));
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 8, 8);
                g2d.dispose();
            }
        };
        group.setLayout(new BoxLayout(group, BoxLayout.X_AXIS));
        group.setOpaque(false);
        group.setBorder(BorderFactory.createEmptyBorder(2, 6, 2, 6));
        
        // Add tiny label at top (using HTML for multi-line effect isn't needed here)
        // Instead we'll just use the group visually
        return group;
    }
    
    /**
     * Creates a vertical divider for toolbar sections.
     */
    private JPanel createToolbarDivider() {
        JPanel divider = new JPanel() {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                int x = getWidth() / 2;
                // Gradient fade from transparent to visible to transparent
                g2d.setColor(new Color(80, 80, 85, 60));
                g2d.drawLine(x, 4, x, getHeight() - 4);
                g2d.dispose();
            }
            
            @Override
            public Dimension getPreferredSize() {
                return new Dimension(8, 32);
            }
            
            @Override
            public Dimension getMaximumSize() {
                return new Dimension(8, 32);
            }
        };
        divider.setOpaque(false);
        return divider;
    }
    
    /**
     * Creates a compact text field for toolbar use.
     */
    private JTextField createCompactTextField(String text, int columns) {
        JTextField field = new JTextField(text, columns) {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2d.setColor(getBackground());
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 4, 4);
                g2d.dispose();
                super.paintComponent(g);
            }
        };
        field.setFont(new Font("Consolas", Font.PLAIN, 11));
        field.setBackground(new Color(35, 35, 40));
        field.setForeground(ACCENT_BLUE);
        field.setCaretColor(ACCENT_BLUE);
        field.setBorder(BorderFactory.createEmptyBorder(4, 4, 4, 4));
        field.setOpaque(false);
        field.setHorizontalAlignment(JTextField.CENTER);
        
        // Set fixed size based on columns to prevent expansion in BoxLayout
        int width = columns * 8 + 12;  // ~8px per character + padding
        Dimension fixedSize = new Dimension(width, 24);
        field.setPreferredSize(fixedSize);
        field.setMaximumSize(fixedSize);
        field.setMinimumSize(fixedSize);
        
        return field;
    }
    
    // Modern UI Helper Methods
    private JButton createStyledButton(String text) {
        return createStyledButton(text, null);
    }
    
    private JButton createStyledButton(String text, String iconType) {
        JButton button = new JButton(text);
        button.setFont(new Font("Segoe UI", Font.PLAIN, 12));
        button.setFocusPainted(false);
        button.setBorderPainted(true);
        button.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(7, 14, 7, 14)
        ));
        button.setBackground(PANEL_DARK);
        button.setForeground(TEXT_PRIMARY);
        button.setCursor(new Cursor(Cursor.HAND_CURSOR));
        button.setContentAreaFilled(false);
        button.setOpaque(true);
        
        // Create programmatic icon if type specified
        if (iconType != null) {
            ImageIcon icon = createProgrammaticIcon(iconType, 16, 16);
            if (icon != null) {
                button.setIcon(icon);
                // Adjust text position for icon
                button.setHorizontalTextPosition(SwingConstants.RIGHT);
                button.setIconTextGap(6);
            }
        }
        
        // Hover effect
        button.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                button.setBackground(SURFACE_HOVER);
            }
            
            @Override
            public void mouseExited(MouseEvent e) {
                button.setBackground(PANEL_DARK);
            }
        });
        
        return button;
    }
    
    // Accent button (blue primary button) for important actions
    private JButton createAccentButton(String text, String iconType) {
        JButton button = new JButton(text);
        button.setFont(new Font("Segoe UI Semibold", Font.BOLD, 13));
        button.setFocusPainted(false);
        button.setBorderPainted(true);
        button.setBorder(BorderFactory.createEmptyBorder(10, 20, 10, 20));
        button.setBackground(ACCENT_BLUE);
        button.setForeground(Color.WHITE);
        button.setCursor(new Cursor(Cursor.HAND_CURSOR));
        button.setContentAreaFilled(false);
        button.setOpaque(true);
        
        // Create icon if specified
        if (iconType != null) {
            ImageIcon icon = createProgrammaticIconLight(iconType, 16, 16);
            if (icon != null) {
                button.setIcon(icon);
                button.setHorizontalTextPosition(SwingConstants.RIGHT);
                button.setIconTextGap(8);
            }
        }
        
        // Hover effect
        button.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                button.setBackground(ACCENT_BLUE_HOVER);
            }
            
            @Override
            public void mouseExited(MouseEvent e) {
                button.setBackground(ACCENT_BLUE);
            }
        });
        
        return button;
    }
    
    // Delete button styling (red accent)
    private void styleDeleteButton(JButton button) {
        button.setForeground(TEXT_PRIMARY);
        button.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                button.setBackground(new Color(70, 35, 35));
                button.setForeground(ACCENT_RED);
            }
            
            @Override
            public void mouseExited(MouseEvent e) {
                button.setBackground(PANEL_DARK);
                button.setForeground(TEXT_PRIMARY);
            }
        });
    }
    
    /**
     * Apply modern dark-themed styling to a scroll pane.
     * Creates thin, rounded scrollbars that match the app's aesthetic.
     */
    private void styleScrollPane(JScrollPane scrollPane) {
        scrollPane.setBorder(null);
        scrollPane.getViewport().setBackground(SECONDARY_DARK);
        
        // Style vertical scrollbar
        JScrollBar verticalBar = scrollPane.getVerticalScrollBar();
        verticalBar.setUI(new ModernScrollBarUI());
        verticalBar.setUnitIncrement(16);
        verticalBar.setPreferredSize(new Dimension(10, 0));
        
        // Style horizontal scrollbar
        JScrollBar horizontalBar = scrollPane.getHorizontalScrollBar();
        horizontalBar.setUI(new ModernScrollBarUI());
        horizontalBar.setUnitIncrement(16);
        horizontalBar.setPreferredSize(new Dimension(0, 10));
    }
    
    /**
     * Modern scroll bar UI with thin, rounded thumb and minimal track.
     */
    private class ModernScrollBarUI extends javax.swing.plaf.basic.BasicScrollBarUI {
        private final int THUMB_SIZE = 8;
        private final int TRACK_PADDING = 2;
        private final Color THUMB_COLOR = new Color(90, 90, 100);
        private final Color THUMB_HOVER_COLOR = new Color(120, 120, 135);
        private final Color TRACK_COLOR = new Color(35, 35, 40);
        private boolean isThumbHovered = false;
        
        @Override
        protected void configureScrollBarColors() {
            this.thumbColor = THUMB_COLOR;
            this.trackColor = TRACK_COLOR;
        }
        
        @Override
        protected JButton createDecreaseButton(int orientation) {
            return createInvisibleButton();
        }
        
        @Override
        protected JButton createIncreaseButton(int orientation) {
            return createInvisibleButton();
        }
        
        private JButton createInvisibleButton() {
            JButton button = new JButton();
            button.setPreferredSize(new Dimension(0, 0));
            button.setMinimumSize(new Dimension(0, 0));
            button.setMaximumSize(new Dimension(0, 0));
            return button;
        }
        
        @Override
        protected void installListeners() {
            super.installListeners();
            // Add hover detection for thumb
            scrollbar.addMouseMotionListener(new MouseMotionAdapter() {
                @Override
                public void mouseMoved(MouseEvent e) {
                    boolean wasHovered = isThumbHovered;
                    isThumbHovered = getThumbBounds().contains(e.getPoint());
                    if (wasHovered != isThumbHovered) {
                        scrollbar.repaint();
                    }
                }
            });
            scrollbar.addMouseListener(new MouseAdapter() {
                @Override
                public void mouseExited(MouseEvent e) {
                    if (isThumbHovered) {
                        isThumbHovered = false;
                        scrollbar.repaint();
                    }
                }
            });
        }
        
        @Override
        protected void paintTrack(Graphics g, JComponent c, Rectangle trackBounds) {
            Graphics2D g2 = (Graphics2D) g.create();
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g2.setColor(TRACK_COLOR);
            g2.fillRect(trackBounds.x, trackBounds.y, trackBounds.width, trackBounds.height);
            g2.dispose();
        }
        
        @Override
        protected void paintThumb(Graphics g, JComponent c, Rectangle thumbBounds) {
            if (thumbBounds.isEmpty() || !scrollbar.isEnabled()) {
                return;
            }
            
            Graphics2D g2 = (Graphics2D) g.create();
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            
            // Calculate thumb dimensions with padding
            int x, y, width, height;
            if (scrollbar.getOrientation() == JScrollBar.VERTICAL) {
                x = thumbBounds.x + TRACK_PADDING;
                y = thumbBounds.y;
                width = THUMB_SIZE;
                height = thumbBounds.height;
            } else {
                x = thumbBounds.x;
                y = thumbBounds.y + TRACK_PADDING;
                width = thumbBounds.width;
                height = THUMB_SIZE;
            }
            
            // Draw rounded thumb
            g2.setColor(isThumbHovered || isDragging ? THUMB_HOVER_COLOR : THUMB_COLOR);
            g2.fillRoundRect(x, y, width, height, THUMB_SIZE, THUMB_SIZE);
            
            g2.dispose();
        }
        
        @Override
        protected Dimension getMinimumThumbSize() {
            if (scrollbar.getOrientation() == JScrollBar.VERTICAL) {
                return new Dimension(THUMB_SIZE, 30);
            }
            return new Dimension(30, THUMB_SIZE);
        }
    }
    
    /**
     * Modern split pane divider UI with thin, styled appearance.
     */
    private class ModernSplitPaneDividerUI extends javax.swing.plaf.basic.BasicSplitPaneUI {
        @Override
        public javax.swing.plaf.basic.BasicSplitPaneDivider createDefaultDivider() {
            return new ModernSplitPaneDivider(this);
        }
    }
    
    private class ModernSplitPaneDivider extends javax.swing.plaf.basic.BasicSplitPaneDivider {
        private final Color DIVIDER_COLOR = new Color(50, 50, 55);
        private final Color DIVIDER_HOVER_COLOR = new Color(70, 70, 80);
        private final Color GRIP_COLOR = new Color(90, 90, 100);
        private final Color GRIP_HOVER_COLOR = ACCENT_BLUE;
        private boolean isHovered = false;
        
        public ModernSplitPaneDivider(javax.swing.plaf.basic.BasicSplitPaneUI ui) {
            super(ui);
            setBackground(DIVIDER_COLOR);
            
            addMouseListener(new MouseAdapter() {
                @Override
                public void mouseEntered(MouseEvent e) {
                    isHovered = true;
                    setCursor(Cursor.getPredefinedCursor(
                        splitPane.getOrientation() == JSplitPane.HORIZONTAL_SPLIT 
                            ? Cursor.E_RESIZE_CURSOR : Cursor.N_RESIZE_CURSOR));
                    repaint();
                }
                @Override
                public void mouseExited(MouseEvent e) {
                    isHovered = false;
                    repaint();
                }
            });
        }
        
        @Override
        public void paint(Graphics g) {
            Graphics2D g2 = (Graphics2D) g.create();
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            
            // Background
            g2.setColor(isHovered ? DIVIDER_HOVER_COLOR : DIVIDER_COLOR);
            g2.fillRect(0, 0, getWidth(), getHeight());
            
            // Draw grip dots in the center
            g2.setColor(isHovered ? GRIP_HOVER_COLOR : GRIP_COLOR);
            int dotSize = 3;
            int gap = 5;
            
            if (splitPane.getOrientation() == JSplitPane.HORIZONTAL_SPLIT) {
                // Vertical dots for horizontal split
                int cx = getWidth() / 2;
                int cy = getHeight() / 2;
                for (int i = -2; i <= 2; i++) {
                    g2.fillOval(cx - dotSize/2, cy + i * gap - dotSize/2, dotSize, dotSize);
                }
            } else {
                // Horizontal dots for vertical split
                int cx = getWidth() / 2;
                int cy = getHeight() / 2;
                for (int i = -2; i <= 2; i++) {
                    g2.fillOval(cx + i * gap - dotSize/2, cy - dotSize/2, dotSize, dotSize);
                }
            }
            
            g2.dispose();
        }
        
        @Override
        protected JButton createLeftOneTouchButton() {
            return createOneTouchButton(true);
        }
        
        @Override
        protected JButton createRightOneTouchButton() {
            return createOneTouchButton(false);
        }
        
        private JButton createOneTouchButton(boolean isLeft) {
            JButton button = new JButton() {
                @Override
                public void paint(Graphics g) {
                    Graphics2D g2 = (Graphics2D) g.create();
                    g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                    
                    // Draw small arrow
                    g2.setColor(GRIP_COLOR);
                    int[] xPoints, yPoints;
                    int s = 6; // arrow size
                    int cx = getWidth() / 2;
                    int cy = getHeight() / 2;
                    
                    if (splitPane.getOrientation() == JSplitPane.HORIZONTAL_SPLIT) {
                        if (isLeft) {
                            xPoints = new int[]{cx + s/2, cx - s/2, cx + s/2};
                            yPoints = new int[]{cy - s/2, cy, cy + s/2};
                        } else {
                            xPoints = new int[]{cx - s/2, cx + s/2, cx - s/2};
                            yPoints = new int[]{cy - s/2, cy, cy + s/2};
                        }
                    } else {
                        if (isLeft) {
                            xPoints = new int[]{cx - s/2, cx, cx + s/2};
                            yPoints = new int[]{cy + s/2, cy - s/2, cy + s/2};
                        } else {
                            xPoints = new int[]{cx - s/2, cx, cx + s/2};
                            yPoints = new int[]{cy - s/2, cy + s/2, cy - s/2};
                        }
                    }
                    g2.fillPolygon(xPoints, yPoints, 3);
                    g2.dispose();
                }
            };
            button.setMinimumSize(new Dimension(8, 8));
            button.setPreferredSize(new Dimension(8, 8));
            button.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
            button.setFocusPainted(false);
            button.setBorderPainted(false);
            button.setContentAreaFilled(false);
            return button;
        }
    }
    
    /**
     * Apply modern styling to a split pane with custom divider.
     */
    private void styleSplitPane(JSplitPane splitPane) {
        splitPane.setUI(new ModernSplitPaneDividerUI());
        splitPane.setBorder(null);
        splitPane.setDividerSize(8);
    }
    
    // Styled text field for dark theme
    private JTextField createStyledTextField(String text, int columns) {
        JTextField field = new JTextField(text, columns);
        field.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        field.setBackground(SECONDARY_DARK);
        field.setForeground(TEXT_PRIMARY);
        field.setCaretColor(TEXT_PRIMARY);
        field.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(5, 8, 5, 8)
        ));
        return field;
    }
    
    // Styled checkbox for dark theme
    private JCheckBox createStyledCheckbox(String text) {
        JCheckBox checkbox = new JCheckBox(text);
        checkbox.setFont(new Font("Segoe UI", Font.BOLD, 11));
        checkbox.setForeground(TEXT_PRIMARY);
        checkbox.setBackground(PANEL_DARK);
        checkbox.setOpaque(false);
        checkbox.setFocusPainted(false);
        return checkbox;
    }
    
    /**
     * Creates programmatic icons using Java's Graphics2D API (light icon for dark background)
     * No external dependencies or files required
     */
    private ImageIcon createProgrammaticIcon(String iconType, int width, int height) {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2d = image.createGraphics();
        
        // Enable antialiasing for smooth icons
        g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2d.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        
        // Icon color - light for dark theme
        g2d.setColor(TEXT_SECONDARY);
        
        switch (iconType.toLowerCase()) {
            case "delete":
                // Trash can icon
                g2d.setStroke(new BasicStroke(1.5f));
                // Lid
                g2d.drawLine(4, 5, 12, 5);
                g2d.drawLine(3, 6, 13, 6);
                // Body
                g2d.drawRect(5, 7, 6, 6);
                // Handle
                g2d.drawLine(7, 9, 9, 9);
                break;
                
            case "play":
                // Play triangle
                int[] xPoints = {5, 12, 5};
                int[] yPoints = {4, 8, 12};
                g2d.fillPolygon(xPoints, yPoints, 3);
                break;
                
            case "open":
                // Folder icon
                g2d.setStroke(new BasicStroke(1.5f));
                // Folder body
                g2d.drawRect(3, 6, 10, 7);
                // Folder tab
                g2d.drawLine(3, 6, 6, 6);
                g2d.drawLine(6, 3, 6, 6);
                g2d.drawLine(6, 3, 10, 3);
                g2d.drawLine(10, 3, 10, 6);
                break;
                
            case "brightness":
                // Sun/brightness icon
                g2d.setStroke(new BasicStroke(1.5f));
                // Center circle
                g2d.drawOval(6, 6, 4, 4);
                // Rays
                g2d.drawLine(8, 2, 8, 4);
                g2d.drawLine(8, 12, 8, 14);
                g2d.drawLine(2, 8, 4, 8);
                g2d.drawLine(12, 8, 14, 8);
                g2d.drawLine(5, 5, 6, 6);
                g2d.drawLine(10, 10, 11, 11);
                g2d.drawLine(5, 11, 6, 10);
                g2d.drawLine(10, 5, 11, 6);
                break;
                
            case "import":
                // Down arrow into box
                g2d.setStroke(new BasicStroke(1.5f));
                // Box
                g2d.drawRect(5, 9, 6, 4);
                // Arrow
                g2d.drawLine(8, 2, 8, 8);
                g2d.drawLine(6, 6, 8, 8);
                g2d.drawLine(8, 8, 10, 6);
                break;
                
            case "export":
                // Up arrow out of box
                g2d.setStroke(new BasicStroke(1.5f));
                // Box
                g2d.drawRect(5, 3, 6, 4);
                // Arrow
                g2d.drawLine(8, 14, 8, 8);
                g2d.drawLine(6, 10, 8, 8);
                g2d.drawLine(8, 8, 10, 10);
                break;
                
            case "update":
                // Circular refresh arrows
                g2d.setStroke(new BasicStroke(1.5f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                g2d.drawArc(3, 3, 8, 8, 40, 200);
                g2d.drawLine(11, 3, 13, 5);
                g2d.drawLine(11, 3, 9, 5);
                break;

            case "help":
                // Question mark
                g2d.setStroke(new BasicStroke(1.5f));
                // Question mark shape
                g2d.drawOval(6, 3, 4, 4);
                g2d.drawLine(8, 7, 8, 9);
                g2d.fillOval(7, 10, 2, 2);
                break;
                
            case "flow":
                // Flow/wave icon - simplified to avoid clipping
                g2d.setStroke(new BasicStroke(1.5f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                // Draw wavy lines
                int[] x1 = {3, 5, 7, 9, 11};
                int[] y1 = {8, 5, 8, 5, 8};
                for (int i = 0; i < x1.length - 1; i++) {
                    g2d.drawLine(x1[i], y1[i], x1[i + 1], y1[i + 1]);
                }
                // Second wave
                int[] x2 = {3, 5, 7, 9, 11};
                int[] y2 = {10, 7, 10, 7, 10};
                for (int i = 0; i < x2.length - 1; i++) {
                    g2d.drawLine(x2[i], y2[i], x2[i + 1], y2[i + 1]);
                }
                break;
                
            default:
                return null;
        }
        
        g2d.dispose();
        return new ImageIcon(image);
    }
    
    /**
     * Creates an anchor icon programmatically using Graphics2D
     * @param size The size of the icon
     * @param color The color to use for the anchor
     * @return An Icon representing an anchor/pin
     */
    private Icon createAnchorIcon(int size, Color color) {
        return new Icon() {
            @Override
            public void paintIcon(Component c, Graphics g, int x, int y) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                
                // Use the track's color for the anchor
                g2d.setColor(color);
                g2d.setStroke(new BasicStroke(1.5f));
                
                // Draw a pin/anchor shape
                // Circle at the top
                int circleSize = size / 3;
                g2d.fillOval(x + size/2 - circleSize/2, y, circleSize, circleSize);
                
                // Pin body (vertical line)
                g2d.setStroke(new BasicStroke(2f));
                g2d.drawLine(x + size/2, y + circleSize, x + size/2, y + size);
                
                // Pin point (small triangle at bottom)
                int[] xPoints = {x + size/2 - 2, x + size/2 + 2, x + size/2};
                int[] yPoints = {y + size - 2, y + size - 2, y + size};
                g2d.fillPolygon(xPoints, yPoints, 3);
                
                g2d.dispose();
            }
            
            @Override
            public int getIconWidth() {
                return size;
            }
            
            @Override
            public int getIconHeight() {
                return size;
            }
        };
    }
    
    /**
     * Creates the cursor controls overlay panel (positioned top-left of video).
     * Contains cursor size slider, circle, opaque, and persistent checkboxes.
     * Semi-transparent background that fades when mouse is not hovering.
     */
    private JPanel createCursorOverlayPanel() {
        JPanel panel = new JPanel() {
            private float alpha = 0.6f;
            
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2d.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, alpha));
                g2d.setColor(new Color(30, 30, 35));
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 8, 8);
                g2d.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, alpha * 0.8f));
                g2d.setColor(BORDER_DARK);
                g2d.setStroke(new BasicStroke(1));
                g2d.drawRoundRect(0, 0, getWidth() - 1, getHeight() - 1, 8, 8);
                g2d.dispose();
            }
            
            public void setAlpha(float a) {
                this.alpha = a;
                repaint();
            }
            
            public float getAlpha() {
                return alpha;
            }
        };
        panel.setOpaque(false);
        panel.setLayout(new FlowLayout(FlowLayout.LEFT, 4, 4));
        panel.setBorder(BorderFactory.createEmptyBorder(2, 6, 2, 6));
        
        // Cursor size label
        JLabel cursorLabel = new JLabel("Cursor");
        cursorLabel.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        cursorLabel.setForeground(TEXT_SECONDARY);
        panel.add(cursorLabel);
        
        // Cursor size slider (1-25 maps to 3x3 to 51x51)
        int initialSliderValue = (hoverCursorSize - 1) / 2;
        cursorSizeSlider = new JSlider(1, 25, initialSliderValue);
        cursorSizeSlider.setPreferredSize(new Dimension(70, 18));
        cursorSizeSlider.setMaximumSize(new Dimension(70, 18));
        cursorSizeSlider.setOpaque(false);
        cursorSizeSlider.setToolTipText("Cursor size (3x3 to 51x51)");
        panel.add(cursorSizeSlider);
        
        // Cursor size value label
        cursorSizeValueLabel = new JLabel(hoverCursorSize + "");
        cursorSizeValueLabel.setFont(new Font("Consolas", Font.PLAIN, 10));
        cursorSizeValueLabel.setForeground(ACCENT_BLUE);
        cursorSizeValueLabel.setPreferredSize(new Dimension(22, 16));
        panel.add(cursorSizeValueLabel);
        
        // Add small separator
        JLabel sep1 = new JLabel("|");
        sep1.setForeground(BORDER_DARK);
        panel.add(sep1);
        
        // Circle checkbox (compact)
        circleCheckbox = new JCheckBox("○");
        circleCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        circleCheckbox.setForeground(TEXT_SECONDARY);
        circleCheckbox.setOpaque(false);
        circleCheckbox.setSelected(cursorCircleMode);
        circleCheckbox.setToolTipText("Circle shape");
        circleCheckbox.setMargin(new Insets(0, 0, 0, 0));
        panel.add(circleCheckbox);
        
        // Opaque checkbox (compact)
        opaqueCheckbox = new JCheckBox("●");
        opaqueCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        opaqueCheckbox.setForeground(TEXT_SECONDARY);
        opaqueCheckbox.setOpaque(false);
        opaqueCheckbox.setSelected(cursorOpaqueMode);
        opaqueCheckbox.setToolTipText("Filled/Opaque");
        opaqueCheckbox.setMargin(new Insets(0, 0, 0, 0));
        panel.add(opaqueCheckbox);
        
        // Persistent checkbox (compact)
        persistentCheckbox = new JCheckBox("All");
        persistentCheckbox.setFont(new Font("Segoe UI", Font.PLAIN, 11));
        persistentCheckbox.setForeground(TEXT_SECONDARY);
        persistentCheckbox.setOpaque(false);
        persistentCheckbox.setSelected(cursorPersistentMode);
        persistentCheckbox.setToolTipText("Apply to all tracks");
        persistentCheckbox.setMargin(new Insets(0, 0, 0, 0));
        panel.add(persistentCheckbox);
        
        // Wire up the slider
        cursorSizeSlider.addChangeListener(e -> {
            hoverCursorSize = cursorSizeSlider.getValue() * 2 + 1;
            cursorSizeValueLabel.setText(hoverCursorSize + "");
            imageLabel.repaint();
        });
        
        // Wire up checkboxes
        circleCheckbox.addActionListener(e -> {
            cursorCircleMode = circleCheckbox.isSelected();
            imageLabel.repaint();
        });
        
        opaqueCheckbox.addActionListener(e -> {
            cursorOpaqueMode = opaqueCheckbox.isSelected();
            imageLabel.repaint();
        });
        
        persistentCheckbox.addActionListener(e -> {
            cursorPersistentMode = persistentCheckbox.isSelected();
            imageLabel.repaint();
        });
        
        // Fade effect on hover
        panel.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                try {
                    java.lang.reflect.Method setAlpha = panel.getClass().getMethod("setAlpha", float.class);
                    setAlpha.invoke(panel, 0.95f);
                } catch (Exception ex) { /* ignore */ }
            }
            
            @Override
            public void mouseExited(MouseEvent e) {
                try {
                    java.lang.reflect.Method setAlpha = panel.getClass().getMethod("setAlpha", float.class);
                    setAlpha.invoke(panel, 0.6f);
                } catch (Exception ex) { /* ignore */ }
            }
        });
        
        return panel;
    }
    
    /**
     * Creates the zoom controls overlay panel (positioned bottom-right of video).
     * Contains pixel value display and zoom controls (level, -, +, Fit, 1:1).
     * Semi-transparent background that fades when mouse is not hovering.
     */
    private JPanel createZoomOverlayPanel() {
        JPanel panel = new JPanel() {
            private float alpha = 0.6f;
            
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g.create();
                g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2d.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, alpha));
                g2d.setColor(new Color(30, 30, 35));
                g2d.fillRoundRect(0, 0, getWidth(), getHeight(), 8, 8);
                g2d.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, alpha * 0.8f));
                g2d.setColor(BORDER_DARK);
                g2d.setStroke(new BasicStroke(1));
                g2d.drawRoundRect(0, 0, getWidth() - 1, getHeight() - 1, 8, 8);
                g2d.dispose();
            }
            
            public void setAlpha(float a) {
                this.alpha = a;
                repaint();
            }
            
            public float getAlpha() {
                return alpha;
            }
        };
        panel.setOpaque(false);
        panel.setLayout(new FlowLayout(FlowLayout.RIGHT, 4, 4));
        panel.setBorder(BorderFactory.createEmptyBorder(2, 6, 2, 6));
        
        // Pixel value display
        pixelValueLabel = new JLabel("Pixel: N/A");
        pixelValueLabel.setFont(new Font("Consolas", Font.PLAIN, 10));
        pixelValueLabel.setForeground(ACCENT_BLUE);
        pixelValueLabel.setPreferredSize(new Dimension(120, 16));
        panel.add(pixelValueLabel);
        
        // Small separator
        JLabel sep = new JLabel("|");
        sep.setForeground(BORDER_DARK);
        panel.add(sep);
        
        // Zoom out button
        zoomOutButton = createCompactButton("-", "Zoom out (Ctrl+scroll down)");
        zoomOutButton.addActionListener(e -> {
            if (currentImage == null) return;
            Point center = new Point(imageLabel.getWidth() / 2, imageLabel.getHeight() / 2);
            zoomCenteredAt(center, 0.8);
            updateZoomLabel();
        });
        panel.add(zoomOutButton);
        
        // Zoom level label
        zoomLabel = new JLabel("100%");
        zoomLabel.setFont(new Font("Consolas", Font.BOLD, 10));
        zoomLabel.setForeground(ACCENT_BLUE);
        zoomLabel.setPreferredSize(new Dimension(40, 16));
        zoomLabel.setHorizontalAlignment(SwingConstants.CENTER);
        zoomLabel.setToolTipText("Current zoom level");
        panel.add(zoomLabel);
        
        // Zoom in button
        zoomInButton = createCompactButton("+", "Zoom in (Ctrl+scroll up)");
        zoomInButton.addActionListener(e -> {
            if (currentImage == null) return;
            Point center = new Point(imageLabel.getWidth() / 2, imageLabel.getHeight() / 2);
            zoomCenteredAt(center, 1.25);
            updateZoomLabel();
        });
        panel.add(zoomInButton);
        
        // Fit button
        zoomFitButton = createCompactButton("Fit", "Fit image to window");
        zoomFitButton.addActionListener(e -> {
            if (currentImage == null) return;
            fitImageToWindow();
            updateZoomLabel();
        });
        panel.add(zoomFitButton);
        
        // 1:1 button
        zoomResetButton = createCompactButton("1:1", "Reset to 100% zoom");
        zoomResetButton.addActionListener(e -> {
            if (currentImage == null) return;
            resetZoomToActual();
            updateZoomLabel();
        });
        panel.add(zoomResetButton);
        
        // Fade effect on hover
        panel.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                try {
                    java.lang.reflect.Method setAlpha = panel.getClass().getMethod("setAlpha", float.class);
                    setAlpha.invoke(panel, 0.95f);
                } catch (Exception ex) { /* ignore */ }
            }
            
            @Override
            public void mouseExited(MouseEvent e) {
                try {
                    java.lang.reflect.Method setAlpha = panel.getClass().getMethod("setAlpha", float.class);
                    setAlpha.invoke(panel, 0.6f);
                } catch (Exception ex) { /* ignore */ }
            }
        });
        
        return panel;
    }
    
    /**
     * Creates a compact button for overlay panels.
     */
    private JButton createCompactButton(String text, String tooltip) {
        JButton button = new JButton(text);
        button.setFont(new Font("Segoe UI", Font.BOLD, 10));
        button.setForeground(TEXT_PRIMARY);
        button.setBackground(SECONDARY_DARK);
        button.setBorder(BorderFactory.createEmptyBorder(2, 6, 2, 6));
        button.setFocusPainted(false);
        button.setCursor(new Cursor(Cursor.HAND_CURSOR));
        button.setToolTipText(tooltip);
        button.setOpaque(true);
        
        button.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                button.setBackground(SURFACE_HOVER);
            }
            
            @Override
            public void mouseExited(MouseEvent e) {
                button.setBackground(SECONDARY_DARK);
            }
        });
        
        return button;
    }
    
    private JLabel createStyledLabel(String text) {
        JLabel label = new JLabel(text);
        label.setFont(new Font("Segoe UI", Font.BOLD, 12));
        label.setForeground(TEXT_SECONDARY);
        return label;
    }
    
    private JSeparator createSeparator() {
        JSeparator separator = new JSeparator(SwingConstants.VERTICAL);
        separator.setPreferredSize(new Dimension(1, 24));
        separator.setForeground(BORDER_DARK);
        separator.setBackground(BORDER_DARK);
        return separator;
    }
    
    // Configuration dialog helper methods
    private JLabel createConfigLabel(String text) {
        JLabel label = new JLabel(text);
        label.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        label.setForeground(TEXT_PRIMARY);
        return label;
    }
    
    private JTextField createConfigTextField(String text, int columns) {
        JTextField field = new JTextField(text, columns);
        field.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        field.setBackground(PANEL_DARK);
        field.setForeground(TEXT_PRIMARY);
        field.setCaretColor(TEXT_PRIMARY);
        field.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(6, 10, 6, 10)
        ));
        return field;
    }
    
    /**
     * Creates a panel containing a text field with a browse button for file/directory selection.
     * @param textField The text field to populate with the selected path
     * @param parent Parent dialog for the file chooser
     * @param directoryMode If true, select directories; if false, select files
     * @param fileFilter Array of {description, ext1, ext2, ...} for file filter, or null for no filter
     * @param dialogTitle Title for the file chooser dialog
     * @return A JPanel containing the text field and browse button
     */
    private JPanel createPathFieldWithBrowse(JTextField textField, JDialog parent, boolean directoryMode, 
                                              String[] fileFilter, String dialogTitle) {
        JPanel panel = new JPanel(new BorderLayout(4, 0));
        panel.setBackground(PANEL_DARK);
        panel.add(textField, BorderLayout.CENTER);
        
        JButton browseBtn = new JButton("...");
        browseBtn.setFont(new Font("Segoe UI", Font.BOLD, 12));
        browseBtn.setBackground(SECONDARY_DARK);
        browseBtn.setForeground(TEXT_PRIMARY);
        browseBtn.setFocusPainted(false);
        browseBtn.setBorder(BorderFactory.createCompoundBorder(
            BorderFactory.createLineBorder(BORDER_DARK, 1),
            BorderFactory.createEmptyBorder(4, 8, 4, 8)
        ));
        browseBtn.setCursor(new Cursor(Cursor.HAND_CURSOR));
        browseBtn.setToolTipText("Browse...");
        
        // Hover effect
        browseBtn.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseEntered(MouseEvent e) {
                browseBtn.setBackground(SURFACE_HOVER);
            }
            @Override
            public void mouseExited(MouseEvent e) {
                browseBtn.setBackground(SECONDARY_DARK);
            }
        });
        
        browseBtn.addActionListener(e -> {
            // Start from repo directory by default
            JFileChooser chooser = new JFileChooser(defaultChooserDirectory());
            chooser.setDialogTitle(dialogTitle);
            
            // Set initial directory from current text field value (overrides default if valid)
            String currentPath = textField.getText().trim();
            if (!currentPath.isEmpty() && !currentPath.startsWith("{")) {
                File currentFile = new File(currentPath);
                if (currentFile.exists()) {
                    if (currentFile.isDirectory()) {
                        chooser.setCurrentDirectory(currentFile);
                    } else {
                        chooser.setCurrentDirectory(currentFile.getParentFile());
                        chooser.setSelectedFile(currentFile);
                    }
                } else if (currentFile.getParentFile() != null && currentFile.getParentFile().exists()) {
                    chooser.setCurrentDirectory(currentFile.getParentFile());
                }
            }
            
            if (directoryMode) {
                chooser.setFileSelectionMode(JFileChooser.DIRECTORIES_ONLY);
            } else {
                chooser.setFileSelectionMode(JFileChooser.FILES_ONLY);
                if (fileFilter != null && fileFilter.length >= 2) {
                    String description = fileFilter[0];
                    String[] extensions = new String[fileFilter.length - 1];
                    System.arraycopy(fileFilter, 1, extensions, 0, extensions.length);
                    chooser.setFileFilter(new javax.swing.filechooser.FileNameExtensionFilter(description, extensions));
                }
            }
            
            int result = chooser.showOpenDialog(parent);
            if (result == JFileChooser.APPROVE_OPTION) {
                File selected = chooser.getSelectedFile();
                textField.setText(selected.getAbsolutePath());
            }
        });
        
        panel.add(browseBtn, BorderLayout.EAST);
        return panel;
    }
    
    private JComboBox<String> createConfigComboBox(String[] items) {
        JComboBox<String> combo = new JComboBox<>(items);
        combo.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        combo.setBackground(PANEL_DARK);
        combo.setForeground(TEXT_PRIMARY);
        combo.setBorder(BorderFactory.createLineBorder(BORDER_DARK, 1));
        
        // Custom renderer to force dark background in dropdown
        combo.setRenderer(new DefaultListCellRenderer() {
            @Override
            public Component getListCellRendererComponent(JList<?> list, Object value,
                    int index, boolean isSelected, boolean cellHasFocus) {
                super.getListCellRendererComponent(list, value, index, isSelected, cellHasFocus);
                if (isSelected) {
                    setBackground(ACCENT_BLUE);
                    setForeground(Color.WHITE);
                } else {
                    setBackground(PANEL_DARK);
                    setForeground(TEXT_PRIMARY);
                }
                setBorder(BorderFactory.createEmptyBorder(4, 8, 4, 8));
                return this;
            }
        });
        
        // Force the popup to have dark background - initially
        forceStyleComboPopup(combo);
        
        // Add popup listener to style popup when it becomes visible
        combo.addPopupMenuListener(new PopupMenuListener() {
            @Override
            public void popupMenuWillBecomeVisible(PopupMenuEvent e) {
                SwingUtilities.invokeLater(() -> forceStyleComboPopup(combo));
            }
            @Override
            public void popupMenuWillBecomeInvisible(PopupMenuEvent e) {}
            @Override
            public void popupMenuCanceled(PopupMenuEvent e) {}
        });
        
        return combo;
    }
    
    // Style any JComboBox for dark theme
    private void styleComboBox(JComboBox<?> combo) {
        combo.setBackground(PANEL_DARK);
        combo.setForeground(TEXT_PRIMARY);
        combo.setRenderer(new DefaultListCellRenderer() {
            @Override
            public Component getListCellRendererComponent(JList<?> list, Object value,
                    int index, boolean isSelected, boolean cellHasFocus) {
                super.getListCellRendererComponent(list, value, index, isSelected, cellHasFocus);
                if (isSelected) {
                    setBackground(ACCENT_BLUE);
                    setForeground(Color.WHITE);
                } else {
                    setBackground(PANEL_DARK);
                    setForeground(TEXT_PRIMARY);
                }
                return this;
            }
        });
        
        // Force popup styling - initially
        forceStyleComboPopup(combo);
        
        // Add popup listener to style popup when it becomes visible
        combo.addPopupMenuListener(new PopupMenuListener() {
            @Override
            public void popupMenuWillBecomeVisible(PopupMenuEvent e) {
                // Re-style when popup is about to show
                SwingUtilities.invokeLater(() -> forceStyleComboPopup(combo));
            }
            @Override
            public void popupMenuWillBecomeInvisible(PopupMenuEvent e) {}
            @Override
            public void popupMenuCanceled(PopupMenuEvent e) {}
        });
    }
    
    // Force style combo box popup
    private void forceStyleComboPopup(JComboBox<?> combo) {
        Object child = combo.getAccessibleContext().getAccessibleChild(0);
        if (child instanceof javax.swing.plaf.basic.BasicComboPopup) {
            javax.swing.plaf.basic.BasicComboPopup popup = (javax.swing.plaf.basic.BasicComboPopup) child;
            popup.setBackground(PANEL_DARK);
            popup.setBorder(BorderFactory.createLineBorder(BORDER_DARK, 1));
            JList<?> list = popup.getList();
            if (list != null) {
                list.setBackground(PANEL_DARK);
                list.setForeground(TEXT_PRIMARY);
                list.setSelectionBackground(ACCENT_BLUE);
                list.setSelectionForeground(Color.WHITE);
            }
            // Style the scroll pane in the popup
            for (Component c : popup.getComponents()) {
                c.setBackground(PANEL_DARK);
                if (c instanceof JScrollPane) {
                    JScrollPane sp = (JScrollPane) c;
                    sp.setBackground(PANEL_DARK);
                    sp.getViewport().setBackground(PANEL_DARK);
                    if (sp.getVerticalScrollBar() != null) {
                        sp.getVerticalScrollBar().setBackground(SECONDARY_DARK);
                    }
                }
            }
        }
    }
    
    // Style any JSpinner for dark theme
    private void styleSpinner(JSpinner spinner) {
        spinner.setBackground(PANEL_DARK);
        spinner.setForeground(TEXT_PRIMARY);
        
        // Style the editor (text field)
        JComponent editor = spinner.getEditor();
        if (editor instanceof JSpinner.DefaultEditor) {
            JTextField textField = ((JSpinner.DefaultEditor) editor).getTextField();
            textField.setBackground(PANEL_DARK);
            textField.setForeground(TEXT_PRIMARY);
            textField.setCaretColor(TEXT_PRIMARY);
            textField.setBorder(BorderFactory.createEmptyBorder(2, 5, 2, 5));
        }
        
        // Style the spinner buttons
        for (Component c : spinner.getComponents()) {
            if (c instanceof JButton) {
                JButton button = (JButton) c;
                button.setBackground(SECONDARY_DARK);
                button.setForeground(TEXT_PRIMARY);
                button.setBorder(BorderFactory.createLineBorder(BORDER_DARK, 1));
            }
        }
        
        spinner.setBorder(BorderFactory.createLineBorder(BORDER_DARK, 1));
    }
    
    // Light icons for accent (blue) buttons
    private ImageIcon createProgrammaticIconLight(String iconType, int width, int height) {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2d = image.createGraphics();
        
        g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2d.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        
        g2d.setColor(Color.WHITE);
        
        switch (iconType.toLowerCase()) {
            case "play":
                int[] xPoints = {5, 12, 5};
                int[] yPoints = {4, 8, 12};
                g2d.fillPolygon(xPoints, yPoints, 3);
                break;
            default:
                return createProgrammaticIcon(iconType, width, height);
        }
        
        g2d.dispose();
        return new ImageIcon(image);
    }
    
    // Create custom application icon
    /** The icons/ PNGs used by the desktop shortcut; empty (Java's default icon) if missing. */
    private java.util.List<java.awt.Image> loadAppIcons() {
        java.util.List<java.awt.Image> icons = new ArrayList<>();
        File dir = new File(getApplicationDirectory(), "icons");
        for (String name : new String[]{"ripple-16.png", "ripple-32.png", "ripple.png"}) {
            File file = new File(dir, name);
            if (!file.isFile()) {
                continue;
            }
            try {
                BufferedImage image = javax.imageio.ImageIO.read(file);
                if (image != null) {
                    icons.add(image);
                }
            } catch (IOException ignored) {
                // Skip an unreadable icon file.
            }
        }
        return icons;
    }

    /**
     * Get the application's base directory (repo/installation directory).
     * This is used as the default starting directory for file operations.
     */
    private static File getApplicationDirectory() {
        try {
            // Get the location of the class files
            java.net.URL classUrl = VideoAnnotationTool.class.getProtectionDomain()
                .getCodeSource().getLocation();
            File location = new File(classUrl.toURI());
            
            // If running from JAR, start from the directory containing the JAR
            if (location.isFile() && location.getName().endsWith(".jar")) {
                location = location.getParentFile();
            }
            
            // Search upward for project root (contains pom.xml)
            File current = location;
            while (current != null) {
                File pomFile = new File(current, "pom.xml");
                if (pomFile.exists()) {
                    return current; // Found the project root
                }
                current = current.getParentFile();
            }
            
            return location;
        } catch (Exception e) {
            // Fall through to default
        }
        
        // Fallback to current working directory
        return new File(System.getProperty("user.dir"));
    }
    
    // Create styled file chooser with dark theme, starting from repo directory
    private JFileChooser createStyledFileChooser() {
        JFileChooser chooser = new JFileChooser(defaultChooserDirectory());
        styleFileChooser(chooser);
        return chooser;
    }
    
    // Apply dark theme styling to file chooser components recursively
    private void styleFileChooser(JFileChooser chooser) {
        chooser.setBackground(SECONDARY_DARK);
        chooser.setForeground(TEXT_PRIMARY);
        styleComponentRecursively(chooser);
    }
    
    // Recursively style all components for dark theme - comprehensive version
    private void styleComponentRecursively(Container container) {
        for (Component comp : container.getComponents()) {
            // Force background on ALL components first
            comp.setBackground(SECONDARY_DARK);
            comp.setForeground(TEXT_PRIMARY);
            
            // Then apply specific styling
            if (comp instanceof JPanel) {
                ((JPanel) comp).setOpaque(true);
                comp.setBackground(SECONDARY_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JLabel) {
                comp.setForeground(TEXT_PRIMARY);
                comp.setBackground(SECONDARY_DARK);
            } else if (comp instanceof JTextField) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
                ((JTextField) comp).setCaretColor(TEXT_PRIMARY);
                ((JTextField) comp).setSelectionColor(ACCENT_BLUE);
                ((JTextField) comp).setSelectedTextColor(Color.WHITE);
            } else if (comp instanceof JTextArea) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
                ((JTextArea) comp).setCaretColor(TEXT_PRIMARY);
                ((JTextArea) comp).setSelectionColor(ACCENT_BLUE);
                ((JTextArea) comp).setSelectedTextColor(Color.WHITE);
            } else if (comp instanceof JComboBox) {
                styleComboBox((JComboBox<?>) comp);
            } else if (comp instanceof JButton) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
                ((JButton) comp).setOpaque(true);
                ((JButton) comp).setBorderPainted(true);
            } else if (comp instanceof JToggleButton) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JList) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
                ((JList<?>) comp).setSelectionBackground(ACCENT_BLUE);
                ((JList<?>) comp).setSelectionForeground(Color.WHITE);
            } else if (comp instanceof JScrollPane) {
                comp.setBackground(PANEL_DARK);
                JScrollPane sp = (JScrollPane) comp;
                sp.getViewport().setBackground(PANEL_DARK);
                if (sp.getVerticalScrollBar() != null) {
                    sp.getVerticalScrollBar().setBackground(SECONDARY_DARK);
                }
                if (sp.getHorizontalScrollBar() != null) {
                    sp.getHorizontalScrollBar().setBackground(SECONDARY_DARK);
                }
            } else if (comp instanceof JScrollBar) {
                comp.setBackground(SECONDARY_DARK);
            } else if (comp instanceof JCheckBox) {
                comp.setBackground(SECONDARY_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JRadioButton) {
                comp.setBackground(SECONDARY_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JSlider) {
                comp.setBackground(SECONDARY_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JSpinner) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
                JSpinner spinner = (JSpinner) comp;
                JComponent editor = spinner.getEditor();
                if (editor instanceof JSpinner.DefaultEditor) {
                    JTextField tf = ((JSpinner.DefaultEditor) editor).getTextField();
                    tf.setBackground(PANEL_DARK);
                    tf.setForeground(TEXT_PRIMARY);
                    tf.setCaretColor(TEXT_PRIMARY);
                }
            } else if (comp instanceof JProgressBar) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(ACCENT_BLUE);
            } else if (comp instanceof JTabbedPane) {
                comp.setBackground(SECONDARY_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JTable) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
                ((JTable) comp).setSelectionBackground(ACCENT_BLUE);
                ((JTable) comp).setSelectionForeground(Color.WHITE);
                ((JTable) comp).setGridColor(BORDER_DARK);
            } else if (comp instanceof JTree) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JSplitPane) {
                comp.setBackground(SECONDARY_DARK);
            } else if (comp instanceof JToolBar) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JMenuBar) {
                comp.setBackground(PRIMARY_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JMenu) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JMenuItem) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
            } else if (comp instanceof JPopupMenu) {
                comp.setBackground(PANEL_DARK);
                comp.setForeground(TEXT_PRIMARY);
            }
            
            // Recursively process containers
            if (comp instanceof Container) {
                styleComponentRecursively((Container) comp);
            }
        }
    }
    
    // Style a JDialog for dark theme
    private void styleDialog(JDialog dialog) {
        dialog.getContentPane().setBackground(SECONDARY_DARK);
        if (dialog.getRootPane() != null) {
            dialog.getRootPane().setBackground(SECONDARY_DARK);
        }
        styleComponentRecursively(dialog.getContentPane());
    }
    
    // Style a component for dark theme (can be called on any component)
    private void forceStyleComponent(Component comp) {
        comp.setBackground(SECONDARY_DARK);
        comp.setForeground(TEXT_PRIMARY);
        if (comp instanceof Container) {
            styleComponentRecursively((Container) comp);
        }
    }

    private VideoBatchPanel.Listener batchListener() {
        if (batchUiListener != null) {
            return batchUiListener;
        }
        return new VideoBatchPanel.Listener() {
            @Override
            public void onPreviewClip(int clipIndex) {
                previewClip(clipIndex);
            }

            @Override
            public void onViewEntireVideo() {
                viewEntireVideo();
            }

            @Override
            public void onSwitchToClip(int clipIndex) {
                switchToClip(clipIndex);
            }

            @Override
            public void onBackToWorkingClip() {
                backToWorkingClip();
            }
        };
    }

    private boolean maybeOfferOrResumeBatches() {
        if (imp == null || currentVideoPath == null) {
            return false;
        }
        File manifestFile = VideoBatchManifest.fileFor(batchDirectory(), currentVideoBaseName());
        if (manifestFile.exists()) {
            int choice = JOptionPane.showOptionDialog(
                frame,
                "This video already has a clip session.\nResume the existing clips without reloading all optical flow?",
                "Resume clip session",
                JOptionPane.YES_NO_CANCEL_OPTION,
                JOptionPane.QUESTION_MESSAGE,
                null,
                new String[]{"Resume", "Re-split...", "Ignore"},
                "Resume");
            if (choice == 0) {
                resumeBatchesFromManifest(manifestFile);
                return true;
            }
            if (choice == 1) {
                showSplitClipsDialog(true);
                return batchCoordinator.isEnabled();
            }
            return false;
        }
        long available = queryServerAvailableBytes();
        int width = imp.getWidth();
        int height = imp.getHeight();
        String method = getConfiguredFlowMethod();
        int disDownsample = parsePositiveInt(config.getProperty("dis.downsample.factor", "2"), 2);
        long estimated = VideoBatchPlan.estimateFlowBytes(
            Math.max(0, totalSlices - 1), width, height, method, disDownsample, false);
        boolean float16 = VideoBatchPlan.shouldUseFloat16(estimated, available);
        if (float16) {
            estimated = VideoBatchPlan.estimateFlowBytes(
                Math.max(0, totalSlices - 1), width, height, method, disDownsample, true);
        }
        if (!VideoBatchPlan.shouldPromptSplit(totalSlices, estimated, available)) {
            return false;
        }
        showSplitClipsDialog(false);
        return batchCoordinator.isEnabled();
    }

    private void showSplitClipsDialog(boolean fromMenu) {
        if (imp == null) {
            JOptionPane.showMessageDialog(frame, "Open a video first.", "Split clips", JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        boolean resplit = batchCoordinator.isEnabled() && batchCoordinator.getManifest() != null;
        if (resplit && fromMenu) {
            if (VideoBatchPanel.confirmReSplit(frame) != JOptionPane.YES_OPTION) {
                return;
            }
            if (!saveWorkingClipSilent()) {
                setStatus("Split stopped: could not save the current clip.");
                return;
            }
        }
        long available = queryServerAvailableBytes();
        int width = imp.getWidth();
        int height = imp.getHeight();
        String method = getConfiguredFlowMethod();
        int disDownsample = parsePositiveInt(config.getProperty("dis.downsample.factor", "2"), 2);
        long estimated = VideoBatchPlan.estimateFlowBytes(
            Math.max(0, totalSlices - 1), width, height, method, disDownsample, false);
        boolean float16 = VideoBatchPlan.shouldUseFloat16(estimated, available);
        int suggested = VideoBatchPlan.suggestedClipCount(
            totalSlices, width, height, method, disDownsample, float16, available);
        VideoBatchPanel.SplitResult result = VideoBatchPanel.showSplitDialog(
            frame, totalSlices, width, height, method, disDownsample, float16, available, suggested);
        if (result.cancelled) {
            return;
        }
        if (result.keepSingle) {
            if (resplit) {
                mergeExistingClipsIntoMemory();
                batchCoordinator.disable();
                refreshBatchUi();
                applyNavigationLimits();
            }
            return;
        }
        activateBatches(result.clipCount, resplit);
    }

    private void activateBatches(int clipCount, boolean resplit) {
        Map<String, Map<Integer, Point>> existing = new LinkedHashMap<>();
        Map<String, Color> existingColors = new LinkedHashMap<>(trackColors);
        Map<String, List<Anchor>> existingAnchors = copyAnchorMap(trackAnchors);
        if (resplit) {
            existing.putAll(mergeExistingClipsIntoMemory());
        } else {
            existing.putAll(copyTrackMap(trackAnnotations));
        }
        List<VideoBatchPlan.ClipRange> ranges = VideoBatchPlan.split(totalSlices, clipCount);
        VideoBatchManifest manifest = VideoBatchManifest.create(
            currentVideoBaseName(),
            ranges,
            imp.getWidth(),
            imp.getHeight(),
            clipCount,
            currentVideoBaseName(),
            getConfiguredFlowMethod());
        manifest.trackCounter = Math.max(trackCounter, manifest.trackCounter);
        batchCoordinator.activate(manifest, batchDirectory(), currentVideoBaseName());
        for (VideoBatchPlan.ClipRange range : ranges) {
            VideoBatchStore.ClipSnapshot snap = new VideoBatchStore.ClipSnapshot();
            snap.tracks.putAll(VideoBatchPlan.splitTracksForClip(existing, range));
            snap.colors.putAll(existingColors);
            for (Map.Entry<String, List<Anchor>> entry : existingAnchors.entrySet()) {
                List<Anchor> clipped = clipAnchorsToRange(entry.getValue(), range);
                if (!clipped.isEmpty()) {
                    snap.anchors.put(entry.getKey(), clipped);
                }
            }
            try {
                VideoBatchStore.save(
                    batchCoordinator.annotationFile(range.index),
                    snap,
                    currentVideoBaseName(),
                    range,
                    totalSlices);
                manifest.markSaved(range.index, snap.hasAnnotations());
            } catch (Exception ex) {
                System.err.println("Failed to write clip JSON: " + ex.getMessage());
            }
        }
        trackAnnotations.clear();
        trackAnchors.clear();
        trackColors.clear();
        trackOptimized.clear();
        opticalFlowComputed = false;
        undoStack.clear();
        redoStack.clear();
        updateUndoRedoMenuItems();
        try {
            batchCoordinator.saveManifest();
        } catch (Exception ex) {
            System.err.println("Failed to save clip manifest: " + ex.getMessage());
        }
        previewClip(0);
        setStatus("Video split into " + ranges.size() + " clips. Preview a clip, then Switch to load its optical flow.");
    }

    private void refreshBatchUi() {
        VideoBatchPanel.refreshStrip(batchStrip, batchCoordinator, batchListener());
        VideoBatchPanel.refreshBanner(batchBanner, batchCoordinator, batchListener());
        if (fillClipsMenuItem != null) {
            fillClipsMenuItem.setEnabled(batchCoordinator.isEnabled());
        }
        if (frame != null) {
            frame.revalidate();
            frame.repaint();
        }
    }

    private void applyNavigationLimits() {
        if (frameSlider == null || totalSlices <= 1) {
            updateFrameStatus();
            return;
        }
        resetSliderZoom();
        currentSlice = clampNavigationSlice(currentSlice);
        frameSlider.setValue(currentSlice);
        updateFrameStatus();
        if (imp != null) {
            loadSliceImage();
        }
        imageLabel.repaint();
    }

    private int clampNavigationSlice(int slice) {
        return batchCoordinator.clampSlice(slice, totalSlices);
    }

    private int navigationMinSlice() {
        VideoBatchPlan.ClipRange range = batchCoordinator.navigationRange();
        return range == null ? 1 : range.startFrame + 1;
    }

    private int navigationMaxSlice() {
        VideoBatchPlan.ClipRange range = batchCoordinator.navigationRange();
        return range == null ? Math.max(1, totalSlices) : Math.min(totalSlices, range.endFrame + 1);
    }

    private void updateFrameStatus() {
        if (pageLabel != null) {
            pageLabel.setText(VideoBatchPanel.frameStatus(currentSlice, totalSlices, batchCoordinator));
        }
        int frame0 = currentSlice - 1;
        if (imp != null && frame0 != lastEventFrame) {
            String via = navigationSource != null ? navigationSource : "other";
            int from = lastEventFrame;
            lastEventFrame = frame0;
            events.emit(AnnotationEvents.Type.FRAME_CHANGED, "from", from, "to", frame0, "via", via);
        }
        navigationSource = null;
    }

    /** Logs a finished propagation or correction: how many frames moved and by how much. */
    private void emitTrackUpdated(String trackId, String operation, Map<Integer, Point> before,
                                  Map<Integer, Point> after, long ms, int anchors) {
        int changed = 0;
        double sum = 0;
        double max = 0;
        if (before != null && after != null) {
            for (Map.Entry<Integer, Point> e : after.entrySet()) {
                Point old = before.get(e.getKey());
                if (old != null && e.getValue() != null) {
                    double d = old.distance(e.getValue());
                    if (d > 0) {
                        changed++;
                        sum += d;
                        max = Math.max(max, d);
                    }
                }
            }
        }
        events.emit(AnnotationEvents.Type.TRACK_UPDATED, "track", trackId, "operation", operation,
            "frames", after == null ? 0 : after.size(), "anchors", anchors, "ms", ms,
            "frames_moved", changed, "mean_shift_px", changed == 0 ? 0.0 : Math.round(sum / changed * 100) / 100.0,
            "max_shift_px", Math.round(max * 100) / 100.0);
    }

    /** Marks how the next frame change is made, for the activity log. */
    private void navigateVia(String source) {
        navigationSource = source;
    }

    /** View state written with every logged event. */
    private JSONObject eventState() {
        JSONObject s = new JSONObject();
        s.put("frame", currentSlice - 1);
        if (selectedTrackId != null) {
            s.put("track", selectedTrackId);
        }
        s.put("zoom", Math.round(zoomFactor * 1000) / 1000.0);
        s.put("pan_x", Math.round(imageOffsetX * 10) / 10.0);
        s.put("pan_y", Math.round(imageOffsetY * 10) / 10.0);
        if (imageLabel != null) {
            s.put("view_w", imageLabel.getWidth());
            s.put("view_h", imageLabel.getHeight());
            if (currentImage != null && imageLabel.getWidth() > 0) {
                // The part of the image on screen, in image pixels: x0, y0, x1, y1.
                Rectangle vis = imageLabel.getVisibleRect();
                double[] a = screenToImageExact(vis.x, vis.y);
                double[] b = screenToImageExact(vis.x + vis.width, vis.y + vis.height);
                int w = currentImage.getWidth();
                int h = currentImage.getHeight();
                s.put("roi", new JSONArray().put(round1(Math.max(0, Math.min(w, a[0]))))
                    .put(round1(Math.max(0, Math.min(h, a[1])))).put(round1(Math.max(0, Math.min(w, b[0]))))
                    .put(round1(Math.max(0, Math.min(h, b[1])))));
            }
        }
        if (viewMin != null && viewMax != null) {
            s.put("display_min", viewMin);
            s.put("display_max", viewMax);
        }
        VideoBatchPlan.ClipRange range = batchCoordinator.isWork() ? batchCoordinator.workingRange() : null;
        if (range != null) {
            s.put("clip", range.index);
        }
        return s;
    }

    private boolean offerPreviewForOutOfClipFrame(int frame1Based) {
        VideoBatchPlan.ClipRange range = batchCoordinator.navigationRange();
        if (range == null) {
            return true;
        }
        int global = frame1Based - 1;
        if (range.contains(global)) {
            return true;
        }
        int clipIndex = VideoBatchPlan.clipIndexForFrame(batchCoordinator.ranges(), global);
        if (clipIndex < 0) {
            return false;
        }
        int choice = JOptionPane.showConfirmDialog(
            frame,
            "Frame " + frame1Based + " is outside this clip.\nPreview the clip that contains it?",
            "Outside current clip",
            JOptionPane.YES_NO_OPTION,
            JOptionPane.QUESTION_MESSAGE);
        if (choice == JOptionPane.YES_OPTION) {
            previewClip(clipIndex);
            currentSlice = clampNavigationSlice(frame1Based);
            return true;
        }
        return false;
    }

    private Map<String, Map<Integer, Point>> annotationMapsForDisplay() {
        if (batchCoordinator.isPreview()) {
            return batchCoordinator.getPreviewBoundaryAnnotations();
        }
        if (batchCoordinator.isEntireVideo()) {
            return batchCoordinator.getStitchedAnnotations();
        }
        return trackAnnotations;
    }

    private boolean allowBatchAnnotation(String action) {
        if (batchCoordinator.allowsAnnotation()) {
            return true;
        }
        JOptionPane.showMessageDialog(
            frame,
            "Switch to a clip before you " + action + ".\nPreview and Entire video are read-only.",
            "Clip preview",
            JOptionPane.INFORMATION_MESSAGE);
        return false;
    }

    private void appendBatchFrameArgs(List<String> args) {
        VideoBatchPlan.ClipRange range = batchCoordinator.isWork() ? batchCoordinator.workingRange() : null;
        if (range == null || args == null) {
            return;
        }
        args.add("--frame-start");
        args.add(String.valueOf(range.startFrame));
        args.add("--frame-end");
        args.add(String.valueOf(range.endFrame));
    }

    private void putBatchFrameRange(JSONObject req) {
        VideoBatchPlan.ClipRange range = batchCoordinator.isWork() ? batchCoordinator.workingRange() : null;
        if (range == null || req == null) {
            return;
        }
        req.put("frame_start", range.startFrame);
        req.put("frame_end", range.endFrame);
    }

    private String currentVideoBaseName() {
        if (currentVideoPath == null) {
            return "video";
        }
        String name = new File(currentVideoPath).getName();
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(0, dot) : name;
    }

    private File batchDirectory() {
        return new File(getOutputDirectory());
    }

    private void previewClip(int clipIndex) {
        if (batchCoordinator.getManifest() == null) {
            return;
        }
        batchCoordinator.enterPreview(clipIndex);
        refreshPreviewBoundaries();
        applyNavigationLimits();
        currentSlice = clampNavigationSlice(batchCoordinator.previewRange().startFrame + 1);
        if (frameSlider != null) {
            frameSlider.setValue(currentSlice);
        }
        loadSliceImage();
        refreshBatchUi();
        updateFrameStatus();
        setStatus("Previewing clip " + (clipIndex + 1) + ". Switch to load optical flow.");
    }

    private void viewEntireVideo() {
        if (!batchCoordinator.isEnabled() && (batchCoordinator.getManifest() == null
            || batchCoordinator.getManifest().batchCount <= 1)) {
            return;
        }
        batchCoordinator.enterEntireVideo();
        refreshStitchedAnnotations();
        applyNavigationLimits();
        refreshBatchUi();
        updateFrameStatus();
        setStatus("Viewing entire video. Annotations are read-only.");
    }

    private void switchToClip(int clipIndex) {
        if (imp == null || currentVideoPath == null) {
            return;
        }
        if (batchSwitchInProgress) {
            return;
        }
        if (batchCoordinator.isWork() && batchCoordinator.workingClipIndex() == clipIndex
            && opticalFlowComputed) {
            refreshBatchUi();
            return;
        }
        events.emit(AnnotationEvents.Type.CLIP_SWITCHED, "clip", clipIndex);
        if (!prepareSwitchToClip(clipIndex)) {
            return;
        }
        runSwitchFlowAndPropagateAsync(clipIndex);
    }

    private void backToWorkingClip() {
        int working = batchCoordinator.workingClipIndex();
        if (working < 0) {
            viewEntireVideo();
            return;
        }
        batchCoordinator.enterWork(working);
        applyNavigationLimits();
        refreshBatchUi();
        updateFrameStatus();
        imageLabel.repaint();
    }

    private boolean prepareSwitchToClip(int clipIndex) {
        if (batchCoordinator.workingRange() != null) {
            if (!saveWorkingClipSilent()) {
                JOptionPane.showMessageDialog(frame,
                    "Could not save the current clip before switching.",
                    "Switch failed",
                    JOptionPane.ERROR_MESSAGE);
                return false;
            }
        }
        VideoBatchStore.ClipSnapshot orig = null;
        try {
            loadClipIntoMemory(clipIndex);
            batchCoordinator.enterWork(clipIndex);
            orig = snapshotFromMemory();
            syncAdjacentClipJson(clipIndex);
        } catch (Exception ex) {
            ex.printStackTrace();
            JOptionPane.showMessageDialog(frame,
                "Failed to load clip annotations:\n" + ex.getMessage(),
                "Switch failed",
                JOptionPane.ERROR_MESSAGE);
            return false;
        }
        pendingSwitchOriginal = orig;
        VideoBatchPlan.ClipRange range = batchCoordinator.workingRange();
        if (range != null) {
            currentSlice = range.startFrame + 1;
        }
        applyNavigationLimits();
        refreshBatchUi();
        opticalFlowComputed = false;
        return true;
    }

    private VideoBatchStore.ClipSnapshot pendingSwitchOriginal;

    private void runSwitchFlowAndPropagateAsync(int clipIndex) {
        batchSwitchInProgress = true;
        final JDialog progressDialog = new JDialog(frame, "Switching clip", true);
        progressDialog.setUndecorated(true);
        progressDialog.setDefaultCloseOperation(JDialog.DO_NOTHING_ON_CLOSE);
        JLabel message = new JLabel("Loading clip " + (clipIndex + 1) + " optical flow...");
        message.setBorder(BorderFactory.createEmptyBorder(24, 28, 24, 28));
        progressDialog.add(message);
        progressDialog.pack();
        progressDialog.setLocationRelativeTo(frame);

        SwingWorker<Boolean, String> worker = new SwingWorker<Boolean, String>() {
            @Override
            protected Boolean doInBackground() throws Exception {
                clearMemoryBeforeSwitch();
                publish("Loading optical flow for clip " + (clipIndex + 1) + "...");
                ensureWorkingClipFlowLoaded();
                publish("Propagating tracks...");
                propagateOnSwitch(clipIndex, pendingSwitchOriginal);
                return true;
            }

            @Override
            protected void process(List<String> chunks) {
                if (!chunks.isEmpty()) {
                    message.setText(chunks.get(chunks.size() - 1));
                    setStatus(chunks.get(chunks.size() - 1));
                }
            }

            @Override
            protected void done() {
                try {
                    Boolean ok = get();
                    opticalFlowComputed = Boolean.TRUE.equals(ok);
                    if (opticalFlowComputed) {
                        markWorkingClipFlowComputed();
                        saveWorkingClipSilent();
                        undoStack.clear();
                        redoStack.clear();
                        updateUndoRedoMenuItems();
                        setStatus("Working on clip " + (clipIndex + 1));
                    }
                } catch (Exception ex) {
                    opticalFlowComputed = false;
                    setStatus("Switch failed: " + ex.getMessage());
                    JOptionPane.showMessageDialog(frame,
                        "Failed to switch clips:\n" + ex.getMessage(),
                        "Switch failed",
                        JOptionPane.ERROR_MESSAGE);
                } finally {
                    batchSwitchInProgress = false;
                    pendingSwitchOriginal = null;
                    refreshBatchUi();
                    refreshAnnotationList();
                    loadSliceImage();
                    progressDialog.dispose();
                }
            }
        };
        worker.execute();
        progressDialog.setVisible(true);
    }

    private void ensureWorkingClipFlowLoaded() throws Exception {
        String method = getConfiguredFlowMethod();
        java.util.List<File> cached = filterFlowFilesByResolution(findCachedFlowFiles(currentVideoPath, method));
        if (!cached.isEmpty()) {
            if (!loadFlowIntoServer(method)) {
                throw new IOException("Failed to load cached clip optical flow");
            }
            return;
        }
        if (!runComputeFlowProcess(false)) {
            throw new IOException("Failed to compute clip optical flow");
        }
    }

    private boolean saveWorkingClipSilent() {
        if (batchCoordinator.workingRange() == null) {
            return true;
        }
        try {
            VideoBatchStore.ClipSnapshot snap = snapshotFromMemory();
            if (batchCoordinator.getManifest() != null) {
                batchCoordinator.getManifest().trackCounter = Math.max(
                    batchCoordinator.getManifest().trackCounter, trackCounter);
            }
            batchCoordinator.saveWorkingSnapshot(snap, currentVideoBaseName(), totalSlices);
            annotationsDirty = false;
            updateWindowTitle();
            return true;
        } catch (Exception ex) {
            System.err.println("Failed to save working clip: " + ex.getMessage());
            return false;
        }
    }

    private void loadClipIntoMemory(int clipIndex) throws Exception {
        VideoBatchStore.ClipSnapshot snap = VideoBatchStore.load(batchCoordinator.annotationFile(clipIndex));
        applySnapshotToMemory(snap);
        if (batchCoordinator.getManifest() != null) {
            trackCounter = Math.max(trackCounter, batchCoordinator.getManifest().trackCounter);
        }
    }

    private VideoBatchStore.ClipSnapshot snapshotFromMemory() {
        VideoBatchStore.ClipSnapshot snap = new VideoBatchStore.ClipSnapshot();
        VideoBatchPlan.ClipRange range = batchCoordinator.workingRange();
        if (range != null) {
            snap.batchIndex = range.index;
            snap.startFrame = range.startFrame;
            snap.endFrame = range.endFrame;
        }
        snap.totalFrames = totalSlices;
        snap.tracks.putAll(copyTrackMap(trackAnnotations));
        snap.colors.putAll(trackColors);
        snap.anchors.putAll(copyAnchorMap(trackAnchors));
        snap.optimized.putAll(trackOptimized);
        snap.occlusions.putAll(copyOcclusionMap(trackOcclusionSegments));
        snap.trimRange.putAll(copyTrimRangeMap(trackTrimRange));
        snap.untrimmedAnnotations.putAll(copyTrackMap(trackUntrimmedAnnotations));
        snap.untrimmedAnchors.putAll(copyAnchorMap(trackUntrimmedAnchors));
        snap.completed.putAll(trackCompleted);
        snap.timeMs.putAll(trackTotalTime);
        snap.labels.putAll(trackLabels);
        snap.notes.putAll(trackNotes);
        return snap;
    }

    private void applySnapshotToMemory(VideoBatchStore.ClipSnapshot snap) {
        trackAnnotations.clear();
        trackColors.clear();
        trackAnchors.clear();
        trackOptimized.clear();
        trackOcclusionSegments.clear();
        trackTrimRange.clear();
        trackUntrimmedAnnotations.clear();
        trackUntrimmedAnchors.clear();
        trackCompleted.clear();
        trackTotalTime.clear();
        if (snap == null) {
            return;
        }
        trackAnnotations.putAll(copyTrackMap(snap.tracks));
        trackColors.putAll(snap.colors);
        trackAnchors.putAll(copyAnchorMap(snap.anchors));
        trackOptimized.putAll(snap.optimized);
        trackOcclusionSegments.putAll(copyOcclusionMap(snap.occlusions));
        trackTrimRange.putAll(copyTrimRangeMap(snap.trimRange));
        trackUntrimmedAnnotations.putAll(copyTrackMap(snap.untrimmedAnnotations));
        trackUntrimmedAnchors.putAll(copyAnchorMap(snap.untrimmedAnchors));
        trackCompleted.putAll(snap.completed);
        trackTotalTime.putAll(snap.timeMs);
        snap.labels.forEach(trackLabels::putIfAbsent);
        snap.notes.forEach(trackNotes::putIfAbsent);
        for (String trackId : trackAnnotations.keySet()) {
            trackAnchors.computeIfAbsent(trackId, k -> new ArrayList<>());
            trackOptimized.putIfAbsent(trackId, false);
            trackCompleted.putIfAbsent(trackId, false);
            trackTotalTime.putIfAbsent(trackId, 0L);
            trackSelected.putIfAbsent(trackId, false);
            if (!trackColors.containsKey(trackId)) {
                trackColors.put(trackId, generateRandomColor());
            }
        }
    }

    private void syncAdjacentClipJson(int clipIndex) throws Exception {
        VideoBatchStore.ClipSnapshot current = snapshotFromMemory();
        for (int neighbor : batchCoordinator.neighborIndexes(clipIndex)) {
            VideoBatchStore.ClipSnapshot neighborSnap = VideoBatchStore.load(batchCoordinator.annotationFile(neighbor));
            int overlap = batchCoordinator.overlapFrame(neighbor, clipIndex);
            VideoBatchStore.syncOverlapSnapshots(neighborSnap, current, overlap);
        }
        applySnapshotToMemory(current);
        for (int neighbor : batchCoordinator.neighborIndexes(clipIndex)) {
            VideoBatchStore.ClipSnapshot neighborSnap = VideoBatchStore.load(batchCoordinator.annotationFile(neighbor));
            int overlap = batchCoordinator.overlapFrame(clipIndex, neighbor);
            VideoBatchStore.syncOverlapSnapshots(current, neighborSnap, overlap);
            VideoBatchStore.save(
                batchCoordinator.annotationFile(neighbor),
                neighborSnap,
                currentVideoBaseName(),
                batchCoordinator.getManifest().rangeAt(neighbor),
                totalSlices);
            if (batchCoordinator.getManifest() != null) {
                batchCoordinator.getManifest().markSaved(neighbor, neighborSnap.hasAnnotations());
            }
        }
        VideoBatchStore.save(
            batchCoordinator.annotationFile(clipIndex),
            current,
            currentVideoBaseName(),
            batchCoordinator.workingRange(),
            totalSlices);
        if (batchCoordinator.getManifest() != null) {
            batchCoordinator.getManifest().markSaved(clipIndex, current.hasAnnotations());
            batchCoordinator.saveManifest();
        }
    }

    private void propagateOnSwitch(int clipIndex, VideoBatchStore.ClipSnapshot original) throws Exception {
        VideoBatchPlan.ClipRange clip = batchCoordinator.workingRange();
        if (clip == null) {
            return;
        }
        Set<String> trackIds = new LinkedHashSet<>(trackAnnotations.keySet());
        if (original != null) {
            trackIds.addAll(original.tracks.keySet());
        }
        for (int neighbor : batchCoordinator.neighborIndexes(clipIndex)) {
            VideoBatchStore.ClipSnapshot neighborSnap = VideoBatchStore.load(batchCoordinator.annotationFile(neighbor));
            trackIds.addAll(neighborSnap.tracks.keySet());
        }
        for (String trackId : trackIds) {
            if (batchFillCancelled.get()) {
                return;
            }
            Map<Integer, Point> currentPoints = trackAnnotations.getOrDefault(trackId, new LinkedHashMap<>());
            Map<Integer, Point> originalPoints = original == null
                ? Collections.emptyMap()
                : original.tracks.getOrDefault(trackId, Collections.emptyMap());
            boolean interior = VideoBatchPlan.hasInteriorAnnotations(originalPoints, clip);
            boolean overlapChanged = false;
            Point seed = null;
            int seedFrame = -1;
            for (int neighbor : batchCoordinator.neighborIndexes(clipIndex)) {
                int overlap = batchCoordinator.overlapFrame(neighbor, clipIndex);
                if (overlap < 0) {
                    continue;
                }
                Point after = currentPoints.get(overlap);
                Point before = originalPoints.get(overlap);
                if (VideoBatchPlan.pointsDiffer(before, after)) {
                    overlapChanged = true;
                }
                if (after != null) {
                    seed = after;
                    seedFrame = overlap;
                    upsertOverlapAnchor(trackId, overlap, after);
                }
            }
            VideoBatchPlan.SwitchAction action = VideoBatchPlan.decideSwitchAction(interior, overlapChanged);
            if (action == VideoBatchPlan.SwitchAction.SKIP) {
                continue;
            }
            if (action == VideoBatchPlan.SwitchAction.SEED_PROPAGATE) {
                if (seed == null) {
                    continue;
                }
                Map<Integer, Point> points = runTrackSeedNow(trackId, seed.x, seed.y, seedFrame);
                clipPointsToRange(points, clip);
                if (!points.isEmpty()) {
                    trackAnnotations.put(trackId, points);
                    trackOptimized.put(trackId, true);
                }
            } else if (action == VideoBatchPlan.SwitchAction.REOPTIMIZE_WITH_ANCHORS) {
                List<Anchor> anchors = trackAnchors.get(trackId);
                if (anchors == null || anchors.isEmpty()) {
                    continue;
                }
                Map<Integer, Point> points = runTrackAnchorsNow(trackId, anchors);
                clipPointsToRange(points, clip);
                if (!points.isEmpty()) {
                    trackAnnotations.put(trackId, points);
                    trackOptimized.put(trackId, true);
                }
            }
        }
    }

    private void upsertOverlapAnchor(String trackId, int frame, Point point) {
        List<Anchor> anchors = trackAnchors.computeIfAbsent(trackId, k -> new ArrayList<>());
        anchors.removeIf(anchor -> anchor != null && anchor.frame == frame);
        anchors.add(new Anchor(frame, point.x, point.y));
        anchors.sort((a, b) -> Integer.compare(a.frame, b.frame));
    }

    private void clipPointsToRange(Map<Integer, Point> points, VideoBatchPlan.ClipRange clip) {
        if (points == null || clip == null) {
            return;
        }
        points.entrySet().removeIf(entry -> entry.getKey() == null || !clip.contains(entry.getKey()));
    }

    private Map<Integer, Point> runTrackSeedNow(String trackId, int seedX, int seedY, int seedFrame) throws Exception {
        String outputDir = getOutputDirectory();
        String videoBaseName = currentVideoBaseName();
        JSONObject req = new JSONObject();
        req.put("command", "propagate_track");
        putCorrectionStyleParams(req);
        req.put("video_path", workingVideoPath);
        putBatchFrameRange(req);
        req.put("output_path", outputDir);
        req.put("video_name", videoBaseName);
        req.put("seed_x", seedX);
        req.put("seed_y", seedY);
        req.put("seed_frame", seedFrame);
        req.put("use_blob_detection", Boolean.parseBoolean(config.getProperty("dis.use.blob.detection", "false")));
        req.put("blob_search_radius", Integer.parseInt(config.getProperty("dis.blob.search.radius", "15")));
        req.put("blob_radius", Double.parseDouble(config.getProperty("dis.blob.radius", "5.0")));
        JSONObject resp = sendTrackingServerRequest(req);
        ensureOkResponse(resp);
        recordAnchorTrackSuggestionLater(trackId, TrackingParameters.suggestedFrame(resp));
        File jsonFile = new File(outputDir, videoBaseName + "_annotations.json");
        return parseAnnotationsJson(jsonFile);
    }

    private Map<Integer, Point> runTrackAnchorsNow(String trackId, List<Anchor> anchors) throws Exception {
        String outputDir = getOutputDirectory();
        String videoBaseName = currentVideoBaseName();
        File anchorsFile = new File(outputDir, "anchors_clip_temp.json");
        JSONArray anchorsArray = new JSONArray();
        for (Anchor anchor : anchors) {
            if (anchor == null) {
                continue;
            }
            JSONObject obj = new JSONObject();
            obj.put("frame", anchor.frame);
            obj.put("x", anchor.x);
            obj.put("y", anchor.y);
            anchorsArray.put(obj);
        }
        try (FileWriter writer = new FileWriter(anchorsFile, StandardCharsets.UTF_8)) {
            writer.write(anchorsArray.toString(2));
        }
        String correctionMethod = config.getProperty("correction.method", "full_blend");
        List<String> args = new ArrayList<>();
        args.add("track_anchors");
        args.add("--tiff");
        args.add(workingVideoPath);
        appendBatchFrameArgs(args);
        args.add("--output-dir");
        args.add(outputDir);
        args.add("--video-name");
        args.add(videoBaseName);
        args.add("--anchors");
        args.add(anchorsFile.getAbsolutePath());
        args.add("--correction-method");
        args.add(correctionMethod);
        args.add("--object-radius");
        args.add(String.valueOf(anchorTrackObjectRadius()));
        args.add("--crop-detection");
        args.add(String.valueOf(anchorTrackCropDetection()));
        args.add("--blob-search-radius");
        args.add(config.getProperty("dis.blob.search.radius", "15"));
        args.add("--blob-radius");
        args.add(config.getProperty("dis.blob.radius", "5.0"));
        JSONObject response;
        try {
            response = runServerCommand(args);
        } finally {
            anchorsFile.delete();
        }
        recordAnchorTrackSuggestionLater(trackId, TrackingParameters.suggestedFrame(response));
        File jsonFile = new File(outputDir, videoBaseName + "_annotations.json");
        Map<Integer, Point> points = parseAnnotationsJson(jsonFile);
        return points;
    }

    private void fillRemainingClips() {
        if (!batchCoordinator.isEnabled() || batchCoordinator.getManifest() == null) {
            JOptionPane.showMessageDialog(frame, "Split the video into clips first.", "Fill clips",
                JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        int confirm = JOptionPane.showConfirmDialog(
            frame,
            "Walk every clip in order, loading one optical-flow array at a time.\n" +
                "New tracks seed-propagate; existing interior corrections are kept.\n\nContinue?",
            "Fill remaining clips",
            JOptionPane.YES_NO_OPTION);
        if (confirm != JOptionPane.YES_OPTION) {
            return;
        }
        batchFillCancelled.set(false);
        int count = batchCoordinator.getManifest().batchCount;
        final JDialog progressDialog = new JDialog(frame, "Fill clips", true);
        progressDialog.setUndecorated(true);
        JLabel message = new JLabel("Filling clips...");
        JButton cancel = new JButton("Cancel");
        cancel.addActionListener(e -> batchFillCancelled.set(true));
        JPanel panel = new JPanel(new BorderLayout(8, 8));
        panel.setBorder(BorderFactory.createEmptyBorder(20, 24, 20, 24));
        panel.add(message, BorderLayout.CENTER);
        panel.add(cancel, BorderLayout.SOUTH);
        progressDialog.add(panel);
        progressDialog.pack();
        progressDialog.setLocationRelativeTo(frame);

        SwingWorker<Void, String> worker = new SwingWorker<Void, String>() {
            @Override
            protected Void doInBackground() throws Exception {
                for (int i = 0; i < count; i++) {
                    if (batchFillCancelled.get()) {
                        break;
                    }
                    publish("Switching to clip " + (i + 1) + " of " + count + "...");
                    final int clipIndex = i;
                    AtomicBoolean prepared = new AtomicBoolean(false);
                    SwingUtilities.invokeAndWait(() -> prepared.set(prepareSwitchToClip(clipIndex)));
                    if (!prepared.get()) {
                        throw new IOException("Could not prepare clip " + (i + 1));
                    }
                    clearMemoryBeforeSwitch();
                    ensureWorkingClipFlowLoaded();
                    propagateOnSwitch(clipIndex, pendingSwitchOriginal);
                    SwingUtilities.invokeAndWait(() -> {
                        opticalFlowComputed = true;
                        saveWorkingClipSilent();
                        undoStack.clear();
                        redoStack.clear();
                        updateUndoRedoMenuItems();
                    });
                }
                return null;
            }

            @Override
            protected void process(List<String> chunks) {
                if (!chunks.isEmpty()) {
                    message.setText(chunks.get(chunks.size() - 1));
                    setStatus(chunks.get(chunks.size() - 1));
                }
            }

            @Override
            protected void done() {
                try {
                    get();
                    setStatus(batchFillCancelled.get() ? "Fill remaining clips cancelled" : "Filled remaining clips");
                } catch (Exception ex) {
                    JOptionPane.showMessageDialog(frame, "Fill failed:\n" + ex.getMessage(),
                        "Fill clips", JOptionPane.ERROR_MESSAGE);
                } finally {
                    pendingSwitchOriginal = null;
                    refreshBatchUi();
                    refreshAnnotationList();
                    loadSliceImage();
                    progressDialog.dispose();
                }
            }
        };
        worker.execute();
        progressDialog.setVisible(true);
    }

    private void exportMergedBatchAnnotations() {
        if (!saveWorkingClipSilent()) {
            setStatus("Export stopped: could not save the current clip.");
            return;
        }
        Map<String, Map<Integer, Point>> backupTracks = copyTrackMap(trackAnnotations);
        Map<String, Color> backupColors = new LinkedHashMap<>(trackColors);
        Map<String, List<Anchor>> backupAnchors = copyAnchorMap(trackAnchors);
        Map<String, Boolean> backupOptimized = new LinkedHashMap<>(trackOptimized);
        try {
            refreshStitchedAnnotations();
            trackAnnotations.clear();
            trackAnnotations.putAll(copyTrackMap(batchCoordinator.getStitchedAnnotations()));
            trackColors.clear();
            trackColors.putAll(batchCoordinator.getStitchedColors());
            mergeAnchorsFromAllClips();
            if (trackAnnotations.isEmpty()) {
                JOptionPane.showMessageDialog(frame, "No tracks to export.", "Export", JOptionPane.INFORMATION_MESSAGE);
                return;
            }
            ExportOptionsResult exportOptions = showExportOptionsDialog();
            if (exportOptions == null) {
                return;
            }
            if (exportOptions.content == ExportContent.BOTH) {
                File savedDir = exportToFormat(exportOptions.format, ExportContent.RICH, "_rich", null);
                if (savedDir != null) {
                    exportToFormat(exportOptions.format, ExportContent.TRAJECTORIES_ONLY, "_trajectories", savedDir);
                }
            } else {
                String suffix = exportOptions.content == ExportContent.TRAJECTORIES_ONLY ? "_trajectories" : "";
                exportToFormat(exportOptions.format, exportOptions.content, suffix, null);
            }
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(frame, "Failed to export merged annotations: " + ex.getMessage(),
                "Export", JOptionPane.ERROR_MESSAGE);
        } finally {
            trackAnnotations.clear();
            trackAnnotations.putAll(backupTracks);
            trackColors.clear();
            trackColors.putAll(backupColors);
            trackAnchors.clear();
            trackAnchors.putAll(backupAnchors);
            trackOptimized.clear();
            trackOptimized.putAll(backupOptimized);
        }
    }

    private void splitImportedTracksIntoClips() {
        if (!batchCoordinator.isEnabled() || batchCoordinator.getManifest() == null) {
            return;
        }
        Map<String, Map<Integer, Point>> full = copyTrackMap(trackAnnotations);
        Map<String, Color> colors = new LinkedHashMap<>(trackColors);
        Map<String, List<Anchor>> anchors = copyAnchorMap(trackAnchors);
        for (VideoBatchPlan.ClipRange range : batchCoordinator.ranges()) {
            VideoBatchStore.ClipSnapshot snap = new VideoBatchStore.ClipSnapshot();
            snap.tracks.putAll(VideoBatchPlan.splitTracksForClip(full, range));
            snap.colors.putAll(colors);
            for (Map.Entry<String, List<Anchor>> entry : anchors.entrySet()) {
                List<Anchor> clipped = clipAnchorsToRange(entry.getValue(), range);
                if (!clipped.isEmpty()) {
                    snap.anchors.put(entry.getKey(), clipped);
                }
            }
            try {
                VideoBatchStore.save(
                    batchCoordinator.annotationFile(range.index),
                    snap,
                    currentVideoBaseName(),
                    range,
                    totalSlices);
                batchCoordinator.getManifest().markSaved(range.index, snap.hasAnnotations());
            } catch (Exception ex) {
                System.err.println("Failed to split imported tracks into clip " + range.index + ": " + ex.getMessage());
            }
        }
        if (batchCoordinator.getManifest() != null) {
            batchCoordinator.getManifest().trackCounter = Math.max(
                batchCoordinator.getManifest().trackCounter, trackCounter);
            try {
                batchCoordinator.saveManifest();
            } catch (Exception ignored) {
            }
        }
        if (batchCoordinator.isWork()) {
            try {
                loadClipIntoMemory(batchCoordinator.workingClipIndex());
            } catch (Exception ignored) {
            }
        } else if (batchCoordinator.isPreview()) {
            refreshPreviewBoundaries();
        } else if (batchCoordinator.isEntireVideo()) {
            refreshStitchedAnnotations();
        }
    }

    private void refreshStitchedAnnotations() {
        List<Map<String, Map<Integer, Point>>> clips = new ArrayList<>();
        List<Long> saved = new ArrayList<>();
        Map<String, Color> colors = new LinkedHashMap<>();
        if (batchCoordinator.getManifest() != null) {
            for (VideoBatchManifest.ClipEntry entry : batchCoordinator.getManifest().batches) {
                try {
                    VideoBatchStore.ClipSnapshot snap;
                    if (batchCoordinator.isWork() && entry.index == batchCoordinator.workingClipIndex()) {
                        snap = snapshotFromMemory();
                    } else {
                        snap = VideoBatchStore.load(batchCoordinator.annotationFile(entry.index));
                    }
                    clips.add(snap.tracks);
                    saved.add(entry.lastSavedMs);
                    colors.putAll(snap.colors);
                } catch (Exception ex) {
                    clips.add(Collections.emptyMap());
                    saved.add(0L);
                }
            }
        }
        batchCoordinator.setStitched(VideoBatchPlan.mergeClipTracks(clips, saved), colors);
    }

    private void refreshPreviewBoundaries() {
        VideoBatchPlan.ClipRange clip = batchCoordinator.previewRange();
        if (clip == null) {
            return;
        }
        Map<String, Map<Integer, Point>> tracks = new LinkedHashMap<>();
        Map<String, Color> colors = new LinkedHashMap<>();
        try {
            VideoBatchStore.ClipSnapshot snap = VideoBatchStore.load(batchCoordinator.annotationFile(clip.index));
            tracks.putAll(snap.tracks);
            colors.putAll(snap.colors);
        } catch (Exception ignored) {
        }
        if (batchCoordinator.workingClipIndex() == clip.index) {
            for (Map.Entry<String, Map<Integer, Point>> entry : trackAnnotations.entrySet()) {
                tracks.put(entry.getKey(), copyPoints(entry.getValue()));
            }
            colors.putAll(trackColors);
        } else if (batchCoordinator.workingClipIndex() >= 0) {
            int overlap = batchCoordinator.overlapFrame(batchCoordinator.workingClipIndex(), clip.index);
            if (overlap >= 0) {
                VideoBatchPlan.syncOverlapFrame(trackAnnotations, tracks, overlap);
            }
        }
        batchCoordinator.setPreviewBoundaries(tracks, colors, clip);
    }

    private void resumeBatchesFromManifest(File manifestFile) {
        try {
            VideoBatchManifest manifest = VideoBatchManifest.load(manifestFile);
            if (manifest.totalFrames > 0 && totalSlices > 0 && manifest.totalFrames != totalSlices) {
                int choice = JOptionPane.showConfirmDialog(
                    frame,
                    "The saved clip session has " + manifest.totalFrames +
                        " frames, but this video has " + totalSlices + ".\nResume anyway?",
                    "Frame count mismatch",
                    JOptionPane.YES_NO_OPTION,
                    JOptionPane.WARNING_MESSAGE);
                if (choice != JOptionPane.YES_OPTION) {
                    return;
                }
            }
            File directory = manifestFile.getParentFile() != null ? manifestFile.getParentFile() : batchDirectory();
            batchCoordinator.activate(manifest, directory, currentVideoBaseName());
            trackCounter = Math.max(trackCounter, manifest.trackCounter);
            mergeLabelsFromAllClips();
            opticalFlowComputed = false;
            previewClip(0);
            setStatus("Resumed clip session. Preview a clip, then Switch to load its optical flow.");
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(frame, "Failed to resume clip session:\n" + ex.getMessage(),
                "Resume failed", JOptionPane.ERROR_MESSAGE);
        }
    }

    private Map<String, Map<Integer, Point>> mergeExistingClipsIntoMemory() {
        refreshStitchedAnnotations();
        Map<String, Map<Integer, Point>> merged = copyTrackMap(batchCoordinator.getStitchedAnnotations());
        if (!trackAnnotations.isEmpty()) {
            List<Map<String, Map<Integer, Point>>> parts = new ArrayList<>();
            parts.add(merged);
            parts.add(copyTrackMap(trackAnnotations));
            List<Long> times = new ArrayList<>();
            times.add(0L);
            times.add(System.currentTimeMillis());
            merged = VideoBatchPlan.mergeClipTracks(parts, times);
        }
        trackAnnotations.clear();
        trackAnnotations.putAll(merged);
        trackColors.putAll(batchCoordinator.getStitchedColors());
        return merged;
    }

    private void mergeAnchorsFromAllClips() {
        Map<String, List<Anchor>> merged = new LinkedHashMap<>();
        if (batchCoordinator.getManifest() == null) {
            return;
        }
        for (VideoBatchManifest.ClipEntry entry : batchCoordinator.getManifest().batches) {
            try {
                VideoBatchStore.ClipSnapshot snap = (batchCoordinator.isWork()
                    && entry.index == batchCoordinator.workingClipIndex())
                    ? snapshotFromMemory()
                    : VideoBatchStore.load(batchCoordinator.annotationFile(entry.index));
                for (Map.Entry<String, List<Anchor>> track : snap.anchors.entrySet()) {
                    List<Anchor> dest = merged.computeIfAbsent(track.getKey(), k -> new ArrayList<>());
                    if (track.getValue() == null) {
                        continue;
                    }
                    for (Anchor anchor : track.getValue()) {
                        dest.removeIf(existing -> existing != null && existing.frame == anchor.frame);
                        dest.add(anchor);
                    }
                    dest.sort((a, b) -> Integer.compare(a.frame, b.frame));
                }
            } catch (Exception ignored) {
            }
        }
        trackAnchors.clear();
        trackAnchors.putAll(merged);
    }

    private void deleteTrackFromAllClipFiles(String trackId) {
        if (batchCoordinator.getManifest() == null || trackId == null) {
            return;
        }
        for (VideoBatchManifest.ClipEntry entry : batchCoordinator.getManifest().batches) {
            try {
                File file = batchCoordinator.annotationFile(entry.index);
                VideoBatchStore.ClipSnapshot snap = VideoBatchStore.load(file);
                snap.tracks.remove(trackId);
                snap.anchors.remove(trackId);
                snap.colors.remove(trackId);
                snap.optimized.remove(trackId);
                VideoBatchStore.save(file, snap, currentVideoBaseName(), entry.toRange(), totalSlices);
                batchCoordinator.getManifest().markSaved(entry.index, snap.hasAnnotations());
            } catch (Exception ex) {
                System.err.println("Failed to delete " + trackId + " from clip " + entry.index + ": " + ex.getMessage());
            }
        }
        try {
            batchCoordinator.saveManifest();
        } catch (Exception ignored) {
        }
    }

    private void markWorkingClipFlowComputed() {
        if (batchCoordinator.getManifest() == null || !batchCoordinator.isWork()) {
            return;
        }
        VideoBatchManifest.ClipEntry entry = batchCoordinator.getManifest().entryAt(batchCoordinator.workingClipIndex());
        if (entry != null) {
            entry.flowComputed = true;
        }
        try {
            batchCoordinator.saveManifest();
        } catch (Exception ignored) {
        }
    }

    /** Free RAM as the tracking engine sees it (it runs the optical flow), else as Java sees it. */
    private long queryServerAvailableBytes() {
        try {
            JSONObject resp = requestServer(new JSONObject().put("command", Constants.CMD_MEMORY_STATUS), false, 5_000);
            if (resp.has("available_bytes") && !resp.isNull("available_bytes")) {
                return resp.getLong("available_bytes");
            }
        } catch (Exception ignored) {
        }
        return getAvailableMemoryBytes();
    }

    private int parsePositiveInt(String value, int fallback) {
        try {
            return Math.max(1, Integer.parseInt(value.trim()));
        } catch (Exception ex) {
            return fallback;
        }
    }

    private Map<String, Map<Integer, Point>> copyTrackMap(Map<String, Map<Integer, Point>> source) {
        Map<String, Map<Integer, Point>> copy = new LinkedHashMap<>();
        if (source == null) {
            return copy;
        }
        for (Map.Entry<String, Map<Integer, Point>> entry : source.entrySet()) {
            copy.put(entry.getKey(), copyPoints(entry.getValue()));
        }
        return copy;
    }

    private Map<Integer, Point> copyPoints(Map<Integer, Point> source) {
        Map<Integer, Point> copy = new LinkedHashMap<>();
        if (source == null) {
            return copy;
        }
        for (Map.Entry<Integer, Point> entry : source.entrySet()) {
            if (entry.getKey() != null && entry.getValue() != null) {
                copy.put(entry.getKey(), new Point(entry.getValue()));
            }
        }
        return copy;
    }

    private Map<String, List<Anchor>> copyAnchorMap(Map<String, List<Anchor>> source) {
        Map<String, List<Anchor>> copy = new LinkedHashMap<>();
        if (source == null) {
            return copy;
        }
        for (Map.Entry<String, List<Anchor>> entry : source.entrySet()) {
            List<Anchor> anchors = new ArrayList<>();
            if (entry.getValue() != null) {
                for (Anchor anchor : entry.getValue()) {
                    if (anchor != null) {
                        anchors.add(new Anchor(anchor.frame, anchor.x, anchor.y));
                    }
                }
            }
            copy.put(entry.getKey(), anchors);
        }
        return copy;
    }

    private List<Anchor> clipAnchorsToRange(List<Anchor> anchors, VideoBatchPlan.ClipRange range) {
        List<Anchor> clipped = new ArrayList<>();
        if (anchors == null || range == null) {
            return clipped;
        }
        for (Anchor anchor : anchors) {
            if (anchor != null && range.contains(anchor.frame)) {
                clipped.add(new Anchor(anchor.frame, anchor.x, anchor.y));
            }
        }
        return clipped;
    }

    private Map<String, List<int[]>> copyOcclusionMap(Map<String, List<int[]>> source) {
        Map<String, List<int[]>> copy = new LinkedHashMap<>();
        if (source == null) {
            return copy;
        }
        for (Map.Entry<String, List<int[]>> entry : source.entrySet()) {
            List<int[]> segments = new ArrayList<>();
            if (entry.getValue() != null) {
                for (int[] segment : entry.getValue()) {
                    if (segment != null) {
                        segments.add(java.util.Arrays.copyOf(segment, Math.max(segment.length, 3)));
                    }
                }
            }
            copy.put(entry.getKey(), segments);
        }
        return copy;
    }

    private Map<String, int[]> copyTrimRangeMap(Map<String, int[]> source) {
        Map<String, int[]> copy = new LinkedHashMap<>();
        if (source == null) {
            return copy;
        }
        for (Map.Entry<String, int[]> entry : source.entrySet()) {
            int[] range = entry.getValue();
            if (range != null && range.length >= 2) {
                copy.put(entry.getKey(), new int[]{range[0], range[1]});
            }
        }
        return copy;
    }
}
