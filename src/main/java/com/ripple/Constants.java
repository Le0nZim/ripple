package com.ripple;

/**
 * Application-wide constants for RIPPLE.
 */
public class Constants {

    // Official GitHub source used by the in-app Update button
    public static final String GITHUB_REPO_URL = "https://github.com/Le0nZim/ripple.git";
    public static final String GITHUB_DEFAULT_BRANCH = "main";

    public static final String CONFIG_FILE = "config.properties";

    // Temporal navigation parameters
    public static final int FRAME_JUMP_AMOUNT = 10;

    // Viewport zoom control parameters
    public static final double MIN_ZOOM = 0.05;
    public static final double MAX_ZOOM = 100.0;

    // Annotation files and clip batching
    public static final String ANNOTATION_SUFFIX = "_annotations.json";
    public static final String BATCH_MANIFEST_SUFFIX = "_ripple_batches.json";
    public static final String BATCH_ANNOTATION_INFIX = "_batch";
    public static final int BATCH_OVERLAP_FRAMES = 1;
    public static final int BATCH_PROMPT_MIN_FRAMES = 500;
    public static final long BATCH_PROMPT_FLOW_BYTES = 2L * 1024 * 1024 * 1024;
    public static final String CMD_MEMORY_STATUS = "memory_status";

    // Optical flow method identifier (DIS; "dis_fast" is DIS Ultrafast)
    public static final String FLOW_METHOD_DIS = "dis";

    // Correction method identifiers
    /** RIPTIDE (the default): flow chains locked onto the clicked pattern, spliced where they agree. */
    public static final String CORRECTION_METHOD_RIPTIDE = "riptide";
    /** Full-Blend (legacy): flow from each click, cross-faded between clicks. */
    public static final String CORRECTION_METHOD_FULL_BLEND = "full_blend";
    public static final String CORRECTION_METHOD_BLOB_ASSISTED = "blob_assisted";
    /** The style a new installation, a missing setting or a removed style runs with. */
    public static final String DEFAULT_CORRECTION_METHOD = CORRECTION_METHOD_RIPTIDE;

    private Constants() {
        // Utility class: constructor is private to prevent instantiation
    }
}
