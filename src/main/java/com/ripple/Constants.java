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

    // Optical flow method identifiers
    public static final String FLOW_METHOD_RAFT = "raft";
    public static final String FLOW_METHOD_LOCOTRACK = "locotrack";
    public static final String FLOW_METHOD_DIS = "dis";

    // Execution mode identifiers (set by launcher via environment variable)
    public static final String ENV_RIPPLE_MODE = "RIPPLE_MODE";
    public static final String MODE_GPU = "gpu";
    public static final String MODE_CPU = "cpu";

    // GPU-only features (RAFT and LocoTrack require CUDA)
    public static final String[] GPU_ONLY_FLOW_METHODS = {FLOW_METHOD_RAFT, FLOW_METHOD_LOCOTRACK};

    // Correction method identifiers
    public static final String CORRECTION_METHOD_FULL_BLEND = "full_blend";
    public static final String CORRECTION_METHOD_CORRIDOR_DP = "corridor_dp";
    public static final String CORRECTION_METHOD_BLOB_ASSISTED = "blob_assisted";
    /** AnchorTrack: global path solver that also matches the object's appearance (CPU). */
    public static final String CORRECTION_METHOD_ANCHORTRACK = "anchortrack";

    // All correction methods are CPU-based (Corridor-DP uses dynamic programming on CPU with any flow data)
    public static final String[] ALL_CORRECTION_METHODS = {CORRECTION_METHOD_FULL_BLEND, CORRECTION_METHOD_CORRIDOR_DP,
        CORRECTION_METHOD_BLOB_ASSISTED, CORRECTION_METHOD_ANCHORTRACK};

    // GPU-only interpolation kernels (use PyTorch GPU acceleration)
    public static final String KERNEL_GAUSSIAN = "gaussian";
    public static final String KERNEL_IDW = "idw";
    public static final String KERNEL_WENDLAND = "wendland";
    public static final String[] GPU_ONLY_KERNELS = {KERNEL_GAUSSIAN, KERNEL_IDW, KERNEL_WENDLAND};

    // LocoTrack fine-tuning constants (GPU only)
    public static final String CMD_FINETUNE_LOCOTRACK = "finetune_locotrack";
    public static final int DEFAULT_FINETUNE_EPOCHS = 100;
    public static final int DEFAULT_FINETUNE_BATCH_SIZE = 1;
    public static final double DEFAULT_FINETUNE_LR = 1e-4;
    public static final double DEFAULT_TRAIN_TEST_SPLIT = 0.85;  // 85% training, 15% testing
    public static final int MIN_TRACKS_FOR_FINETUNING = 4;  // Need at least 4 tracks for meaningful train/test split

    // Turbo fine-tuning constants (fast LoRA-based adaptation)
    public static final int DEFAULT_TURBO_ITERATIONS = 100;
    public static final double DEFAULT_TURBO_LR = 1e-4;
    public static final int DEFAULT_TURBO_BATCH_SIZE = 4;

    // Default fine-tuning weights directory (canonical location in locotrack_pytorch)
    public static final String DEFAULT_WEIGHTS_DIR = "locotrack_pytorch/weights";

    private Constants() {
        // Utility class: constructor is private to prevent instantiation
    }
}
